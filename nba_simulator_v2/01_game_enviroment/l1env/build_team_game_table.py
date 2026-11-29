"""fact_team_game: one row per team per game, plus PBP reconciliation."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from l1env.config import REGULATION_PERIODS

log = logging.getLogger(__name__)

_TEAM_LEVEL = ["team_pts", "team_poss", "team_pace", "team_fga", "team_tov", "team_fta", "team_oreb", "opp_pts"]


def dedupe_team_rows(box: pd.DataFrame) -> pd.DataFrame:
    """Collapse player rows to team-game rows, refusing inconsistent copies."""
    grp = box.groupby(["game_id", "team_id"])
    bad = {c: int((grp[c].nunique(dropna=False) > 1).sum()) for c in _TEAM_LEVEL}
    if any(bad.values()):
        raise ValueError(f"team-level box fields differ across player rows: {bad}")
    minutes = grp["min"].sum().rename("player_minutes")
    tg = box.drop_duplicates(["game_id", "team_id"]).set_index(["game_id", "team_id"])
    return tg.join(minutes).reset_index()


def build_team_game(box: pd.DataFrame, pbp_games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Team-game table from box scores.

    ``pbp_games`` (game_id, home_team_id) supplies the official home side for
    neutral-site games, where both box ``matchup`` strings use ``@``.
    """
    tg = dedupe_team_rows(box)
    is_home = tg["matchup"].str.contains(" vs. ", regex=False)
    neutral = ~is_home.groupby(tg["game_id"]).transform("any")
    home_away = np.where(is_home, "home", "away").astype(object)
    if pbp_games is not None and neutral.any():
        pbp_home = tg["game_id"].map(pbp_games.set_index("game_id")["home_team_id"]).astype("Int64")
        has_pbp = pbp_home.notna().to_numpy(bool)
        is_pbp_home = pbp_home.eq(tg["team_id"]).fillna(False).to_numpy(bool)
        resolved = np.where(is_pbp_home, "home", "away")
        home_away = np.where(neutral & has_pbp, resolved, home_away)
        home_away = np.where(neutral & ~has_pbp, None, home_away)
    out = pd.DataFrame(
        {
            "game_id": tg["game_id"],
            "game_date": tg["game_date"],
            "season": tg["season_year"],
            "team_id": tg["team_id"].astype("int64"),
            "team_abbreviation": tg["team_abbreviation"],
            "opponent_id": tg["opp_team_id"].astype("int64"),
            "home_away": home_away,
            "neutral_site": neutral.to_numpy(),
            "game_minutes": (tg["player_minutes"] / 5).round(0),
            "team_possessions": tg["team_poss"],
            "opponent_possessions": tg["opp_poss"],
            "team_points": tg["team_pts"],
            "opponent_points": tg["opp_pts"],
            "team_offensive_rating": tg["team_off_rating"],
            "team_defensive_rating": tg["team_def_rating"],
            "team_pace": tg["team_pace"],
            "team_turnover_rate": tg["team_tm_tov_pct"],
            "team_rebound_rate": tg["team_reb_pct"],
            "team_oreb_rate": tg["team_oreb_pct"],
            "team_efg_percentage": tg["team_efg_pct"],
            "team_fga": tg["team_fga"],
            "team_fta": tg["team_fta"],
            "team_oreb": tg["team_oreb"],
            "team_tov": tg["team_tov"],
            "poss_formula": tg["team_fga"] - tg["team_oreb"] + tg["team_tov"] + 0.44 * tg["team_fta"],
            "game_total": tg["game_total"],
            "home_spread": tg["team_spread"],
            "team_spread_aligned": tg["player_team_spread"],
        }
    )
    out["went_overtime"] = out["game_minutes"] > 48
    return out.sort_values(["game_date", "game_id", "home_away"]).reset_index(drop=True)


def pbp_team_aggregates(possessions: pd.DataFrame) -> pd.DataFrame:
    """Team-game totals implied by reconstructed possessions."""
    p = possessions
    reg = p["period"] <= REGULATION_PERIODS
    own = p.groupby(["game_id", "offensive_team_id"]).agg(
        pbp_poss_total=("possession_id", "size"),
        pbp_fga=("fga", "sum"),
        pbp_fta=("fta", "sum"),
        pbp_tov=("tov", "sum"),
        pbp_oreb=("n_oreb", "sum"),
        pbp_points_poss=("points", "sum"),
        pbp_tech_off=("technical_points_off", "sum"),
        pbp_n_periods=("period", "max"),
    )
    own["pbp_poss_regulation"] = p[reg].groupby(["game_id", "offensive_team_id"]).size()
    # Technical FTs taken while defending are stored on the opponent's possession.
    tech_def = p.groupby(["game_id", "defensive_team_id"])["technical_points_def"].sum()
    tech_def.index = tech_def.index.set_names(["game_id", "offensive_team_id"])
    own["pbp_points"] = own["pbp_points_poss"] + own["pbp_tech_off"] + tech_def.reindex(own.index).fillna(0)
    own.index = own.index.set_names(["game_id", "team_id"])
    own = own.reset_index()
    own["team_id"] = own["team_id"].astype("int64")
    own["pbp_poss_regulation"] = own["pbp_poss_regulation"].fillna(0).astype(int)
    return own


def attach_pbp(team_game: pd.DataFrame, possessions: pd.DataFrame, game_quality: pd.DataFrame) -> pd.DataFrame:
    agg = pbp_team_aggregates(possessions)
    out = team_game.merge(agg, on=["game_id", "team_id"], how="left")
    q = game_quality.set_index("game_id")
    is_home = out["home_away"].eq("home")
    final_home = out["game_id"].map(q["pbp_final_home"])
    final_away = out["game_id"].map(q["pbp_final_away"])
    out["pbp_feed_final_points"] = np.where(is_home, final_home, final_away)
    out["has_pbp"] = out["pbp_poss_total"].notna()
    out["d_poss_vs_formula"] = out["pbp_poss_total"] - out["poss_formula"]
    out["d_poss_vs_box_poss"] = out["pbp_poss_total"] - out["team_possessions"]
    out["points_reconcile"] = out["pbp_points"].eq(out["team_points"])
    out["feed_final_matches_box"] = out["pbp_feed_final_points"].eq(out["team_points"])
    return out


def reconciliation_reports(team_game: pd.DataFrame, possessions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Possession and event-count reconciliation at several grains."""
    t = team_game[team_game["has_pbp"]].copy()
    for c in ["fga", "fta", "tov", "oreb"]:
        t[f"d_{c}"] = t[f"pbp_{c}"] - t[f"team_{c}"]
    by_season = t.groupby("season").agg(
        team_games=("game_id", "size"),
        mean_d_poss_vs_formula=("d_poss_vs_formula", "mean"),
        mae_d_poss_vs_formula=("d_poss_vs_formula", lambda s: s.abs().mean()),
        mean_d_poss_vs_box_poss=("d_poss_vs_box_poss", "mean"),
        share_abs_d_box_le_2=("d_poss_vs_box_poss", lambda s: (s.abs() <= 2).mean()),
        points_reconcile_rate=("points_reconcile", "mean"),
        feed_final_match_rate=("feed_final_matches_box", "mean"),
        mean_d_fga=("d_fga", "mean"),
        mean_d_fta=("d_fta", "mean"),
        mean_d_tov=("d_tov", "mean"),
        mean_d_oreb=("d_oreb", "mean"),
    )
    by_team = t.groupby("team_abbreviation").agg(
        team_games=("game_id", "size"),
        mean_d_poss_vs_box_poss=("d_poss_vs_box_poss", "mean"),
        mean_d_poss_vs_formula=("d_poss_vs_formula", "mean"),
        points_reconcile_rate=("points_reconcile", "mean"),
    )
    by_game = t[
        ["game_id", "season", "team_abbreviation", "pbp_poss_total", "team_possessions", "poss_formula",
         "d_poss_vs_box_poss", "d_poss_vs_formula", "pbp_points", "team_points", "points_reconcile",
         "feed_final_matches_box", "d_fga", "d_fta", "d_tov", "d_oreb"]
    ]
    p = possessions
    by_category = (
        p.groupby("outcome")
        .agg(
            possessions=("possession_id", "size"),
            share=("possession_id", lambda s: len(s) / len(p)),
            mean_duration=("duration_s", "mean"),
            valid_rate=("duration_valid_flag", "mean"),
            points_per_poss=("points", "mean"),
        )
        .sort_values("possessions", ascending=False)
    )
    invalid = p["invalid_reason"].replace("", "valid").value_counts().rename("possessions").to_frame()
    return {
        "by_season": by_season.reset_index(),
        "by_team": by_team.reset_index(),
        "by_game": by_game,
        "by_outcome": by_category.reset_index(),
        "by_validity": invalid.reset_index(names="invalid_reason"),
    }
