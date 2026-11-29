"""Leakage-free pregame features.

Every rolling statistic for a team's game *k* uses only that team's games
before *k* (``shift(1)`` after ordering by date). League-level aggregates use
only dates strictly before the game date, so same-day games cannot inform
each other. Market fields (``game_total``, home spread) are pregame lines;
see the data-quality report for the evidence and the caveat that the exact
snapshot time (open vs close) is not recorded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from l1env.config import REGULATION_PERIODS, FeatureConfig

# team-game column -> feature prefix
ROLLING_SOURCES = {"team_pace": "pace", "off_dur": "off_dur", "def_dur": "def_dur"}


def _season_order(seasons: pd.Series) -> dict[str, str | None]:
    ordered = sorted(seasons.dropna().unique())
    return {s: (ordered[i - 1] if i > 0 else None) for i, s in enumerate(ordered)}


def _rolling_block(tg: pd.DataFrame, col: str, prefix: str, cfg: FeatureConfig) -> pd.DataFrame:
    by_team = tg.groupby("team_id", sort=False)[col]
    out = pd.DataFrame(index=tg.index)
    out[f"{prefix}_ewm"] = by_team.transform(
        lambda s: s.ewm(halflife=cfg.ewm_halflife_games, ignore_na=True).mean().shift(1)
    )
    by_ts = tg.groupby(["team_id", "season"], sort=False)[col]
    out[f"{prefix}_std"] = by_ts.transform(lambda s: s.expanding().mean().shift(1))
    n_prior = by_ts.transform(lambda s: s.notna().cumsum().shift(1).fillna(0))

    season_mean = tg.groupby(["team_id", "season"])[col].mean()
    league_season_mean = tg.groupby("season")[col].mean()
    prev = tg["season"].map(_season_order(tg["season"]))
    keys = pd.MultiIndex.from_arrays([tg["team_id"], prev])
    prior = pd.Series(season_mean.reindex(keys).to_numpy(), index=tg.index)
    prior = prior.fillna(prev.map(league_season_mean))
    out[f"{prefix}_prior"] = prior

    k = cfg.prior_season_weight_games
    std = out[f"{prefix}_std"]
    blend = (n_prior * std.fillna(0) + k * prior) / (n_prior + k)
    out[f"{prefix}_blend"] = blend.where(prior.notna(), std)
    return out


def team_rolling_features(tg: pd.DataFrame, cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Per team-game pregame features keyed by (game_id, team_id)."""
    cfg = cfg or FeatureConfig()
    tg = tg.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
    out = tg[["game_id", "team_id", "game_date", "season"]].copy()
    out["n_games_season"] = tg.groupby(["team_id", "season"]).cumcount()
    for col, prefix in ROLLING_SOURCES.items():
        if col in tg.columns:
            out = out.join(_rolling_block(tg, col, prefix, cfg))
    gap = tg.groupby("team_id")["game_date"].diff().dt.days
    out["rest_days"] = gap.fillna(cfg.rest_cap_days).clip(upper=cfg.rest_cap_days).astype(int)
    out["b2b"] = out["rest_days"].eq(1)
    return out


def league_daily_pace(tg: pd.DataFrame, halflife_days: float) -> pd.Series:
    """League pace known before each game date (EWMA over earlier dates)."""
    daily = tg.groupby("game_date")["team_pace"].mean().sort_index()
    smooth = daily.ewm(halflife=pd.Timedelta(days=halflife_days), times=daily.index).mean()
    return smooth.shift(1)


def team_duration_by_game(possessions: pd.DataFrame, cutoff_s: float) -> pd.DataFrame:
    """Mean valid regulation possession duration on offense and on defense."""
    p = possessions[
        possessions["duration_valid_flag"]
        & (possessions["period"] <= REGULATION_PERIODS)
        & (possessions["start_clock"] >= cutoff_s)
    ]
    off = p.groupby(["game_id", "offensive_team_id"])["duration_s"].mean().rename("off_dur")
    off.index = off.index.set_names(["game_id", "team_id"])
    dfn = p.groupby(["game_id", "defensive_team_id"])["duration_s"].mean().rename("def_dur")
    dfn.index = dfn.index.set_names(["game_id", "team_id"])
    out = pd.concat([off, dfn], axis=1).reset_index()
    out["team_id"] = out["team_id"].astype("int64")
    return out


def build_features_pregame(
    team_game: pd.DataFrame,
    possessions: pd.DataFrame,
    cfg: FeatureConfig | None = None,
    duration_cutoff_s: float = 36.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (team_features, features_pregame).

    ``features_pregame`` has one row per game with home_/away_ prefixed
    pregame features and, separately prefixed ``target_``, the realized
    regulation possession counts used only as labels.
    """
    tg = attach_team_durations(team_game, possessions, duration_cutoff_s)
    return features_from_team_game(tg, cfg)


def attach_team_durations(team_game: pd.DataFrame, possessions: pd.DataFrame, cutoff_s: float) -> pd.DataFrame:
    dur = team_duration_by_game(possessions, cutoff_s)
    return team_game.merge(dur, on=["game_id", "team_id"], how="left")


def features_from_team_game(tg: pd.DataFrame, cfg: FeatureConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``build_features_pregame`` on a team-game table that already has off_dur/def_dur."""
    cfg = cfg or FeatureConfig()
    team_feat = team_rolling_features(tg, cfg)
    team_feat["league_pace"] = team_feat["game_date"].map(league_daily_pace(tg, cfg.league_halflife_days))

    keep = ["game_id", "team_id", "home_away", "neutral_site", "game_total", "home_spread",
            "pbp_poss_regulation", "has_pbp", "went_overtime"]
    rows = team_feat.merge(tg[keep], on=["game_id", "team_id"])
    rows = rows[rows["home_away"].isin(["home", "away"])]
    feat_cols = [c for c in team_feat.columns if c not in ("game_id", "team_id", "game_date", "season", "league_pace")]
    home = rows[rows["home_away"] == "home"].set_index("game_id")
    away = rows[rows["home_away"] == "away"].set_index("game_id")
    games = home.index.intersection(away.index)
    home, away = home.loc[games], away.loc[games]

    out = pd.DataFrame(
        {
            "game_id": games,
            "game_date": home["game_date"].to_numpy(),
            "season": home["season"].to_numpy(),
            "home_team_id": home["team_id"].to_numpy(),
            "away_team_id": away["team_id"].to_numpy(),
            "neutral_site": home["neutral_site"].to_numpy(),
            "league_pace": home["league_pace"].to_numpy(),
            "game_total": home["game_total"].to_numpy(),
            "home_spread": home["home_spread"].to_numpy(),
        }
    )
    for c in feat_cols:
        out[f"home_{c}"] = home[c].to_numpy()
        out[f"away_{c}"] = away[c].to_numpy()
    out["rest_diff"] = out["home_rest_days"] - out["away_rest_days"]
    out["has_pbp"] = home["has_pbp"].to_numpy() & away["has_pbp"].to_numpy()
    out["target_home_poss_reg"] = home["pbp_poss_regulation"].to_numpy()
    out["target_away_poss_reg"] = away["pbp_poss_regulation"].to_numpy()
    out["target_went_overtime"] = home["went_overtime"].to_numpy()
    out = out.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return team_feat, out


START_REASONS = ("period_start", "made_fg", "made_ft", "def_rebound", "turnover_live", "turnover_dead",
                 "jump_ball", "foul_change", "inferred")


def possession_feature_table(
    possessions: pd.DataFrame, team_feat: pd.DataFrame, features_pregame: pd.DataFrame
) -> pd.DataFrame:
    """fact_possessions joined with features known at possession start."""
    p = possessions.copy()
    p = p.join(ingame_regime_features(p))
    tf = team_feat.set_index(["game_id", "team_id"])
    off = tf.reindex(pd.MultiIndex.from_arrays([p["game_id"], p["offensive_team_id"].astype("int64")]))
    dfn = tf.reindex(pd.MultiIndex.from_arrays([p["game_id"], p["defensive_team_id"].astype("int64")]))
    p["off_pace_ewm"] = off["pace_ewm"].to_numpy()
    p["def_pace_ewm"] = dfn["pace_ewm"].to_numpy()
    p["off_off_dur_ewm"] = off["off_dur_ewm"].to_numpy()
    p["def_def_dur_ewm"] = dfn["def_dur_ewm"].to_numpy()
    game = features_pregame.set_index("game_id")
    p["league_pace"] = p["game_id"].map(game["league_pace"])
    p["game_total"] = p["game_id"].map(game["game_total"])
    p["exp_game_pace_simple"] = p["off_pace_ewm"] + p["def_pace_ewm"] - p["league_pace"]
    p["offense_is_home"] = p["offense_side"].eq("home").astype(int)
    unknown = ~p["start_reason"].isin(START_REASONS)
    if unknown.any():
        raise ValueError(f"unexpected start reasons: {sorted(p.loc[unknown, 'start_reason'].unique())}")
    p["start_reason_code"] = p["start_reason"].map({r: i for i, r in enumerate(START_REASONS)}).astype(int)
    return p


def ingame_regime_features(possessions: pd.DataFrame) -> pd.DataFrame:
    """Per-possession game-so-far pace regime, using only earlier possessions."""
    p = possessions.sort_values(["game_id", "possession_id"])
    valid_dur = p["duration_s"].where(p["duration_valid_flag"])
    g = valid_dur.groupby(p["game_id"])
    prior_sum = g.transform(lambda s: s.fillna(0).cumsum().shift(1).fillna(0))
    prior_n = g.transform(lambda s: s.notna().cumsum().shift(1).fillna(0))
    out = pd.DataFrame(index=p.index)
    out["n_poss_so_far"] = p.groupby("game_id").cumcount()
    out["game_mean_dur_so_far"] = np.where(prior_n > 0, prior_sum / prior_n.where(prior_n > 0, 1), np.nan)
    key = [p["game_id"], p["offensive_team_id"]]
    go = valid_dur.groupby(key)
    o_sum = go.transform(lambda s: s.fillna(0).cumsum().shift(1).fillna(0))
    o_n = go.transform(lambda s: s.notna().cumsum().shift(1).fillna(0))
    out["off_mean_dur_so_far"] = np.where(o_n > 0, o_sum / o_n.where(o_n > 0, 1), np.nan)
    out["prev_poss_duration"] = p.groupby("game_id")["duration_s"].shift(1)
    return out.reindex(possessions.index)
