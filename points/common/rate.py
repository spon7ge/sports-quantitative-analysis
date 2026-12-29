"""Prior-only scoring-rate features under new set names.

Volume, efficiency, longer rates, and team context reuse the old
points-model constructions with lagged windows. Group E reads who
appeared tonight, so it is a lineup or injury-report stand-in.
Holdout seasons stay closed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from points.common.availability import (
    LOOKBACK_GAMES,
    MAIN_STARTER_SLOTS,
    prior_only_roster,
)
from points.common.features import RATE_FEATURES, started_from_position

TS_FTA_WEIGHT = 0.44
RATE_WINDOW = 10
LONG_WINDOW = 20

RATE_BASE_FEATURES = RATE_FEATURES
RATE_GROUP_A = (
    "rate_fga_per_min_10",
    "rate_fg3a_per_min_10",
    "rate_fta_per_min_10",
    "rate_usg_wmean_10",
    "rate_touches_per_min_10",
    "rate_fga_share_10",
)
RATE_GROUP_B = (
    "rate_ts_20",
    "rate_three_attempt_10",
    "rate_free_throw_10",
)
RATE_GROUP_C = (
    "rate_ppm_10",
    "rate_ppm_20",
    "rate_ppm_current_team",
    "rate_ppm_vs_opp",
    "rate_fga_per_min_vs_opp",
)
RATE_GROUP_D = (
    "rate_team_pace_10",
    "rate_team_off_10",
    "rate_opp_pace_10",
    "rate_opp_def_10",
    "rate_game_total",
    "rate_implied_team_total",
)
RATE_GROUP_E = (
    "rate_out_starter_usg",
    "rate_out_starter_fga_per_min",
)
RATE_OWN_LAGGED = (
    *RATE_GROUP_A,
    *RATE_GROUP_B,
    *RATE_GROUP_C,
    "rate_team_pace_10",
    "rate_team_off_10",
    "rate_opp_pace_10",
    "rate_opp_def_10",
)
RATE_ALL_FEATURES = (
    *RATE_BASE_FEATURES,
    *RATE_GROUP_A,
    *RATE_GROUP_B,
    *RATE_GROUP_C,
    *RATE_GROUP_D,
    *RATE_GROUP_E,
)


def rate_sets() -> dict[str, tuple[str, ...]]:
    """05 rate list, then that list plus one new group, then all groups."""
    base = RATE_BASE_FEATURES
    return {
        "rate05": base,
        "A": (*base, *RATE_GROUP_A),
        "B": (*base, *RATE_GROUP_B),
        "C": (*base, *RATE_GROUP_C),
        "D": (*base, *RATE_GROUP_D),
        "E": (*base, *RATE_GROUP_E),
        "all": RATE_ALL_FEATURES,
    }


def add_rate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged rate groups and the starter-out stand-in.

    Call this on the full appearance log so volume, opponent, and
    missing-starter usage see every appearance. Rows stay.
    """
    result = frame.copy()
    needed = (
        "player_id",
        "team_id",
        "game_id",
        "game_date",
        "season_year",
        "minutes",
        "pts",
        "fga",
        "start_position",
    )
    missing = [name for name in needed if name not in result.columns]
    if missing:
        raise ValueError("rate features missing columns: " + ", ".join(missing))
    result["game_date"] = pd.to_datetime(result["game_date"])
    result["season_year"] = result["season_year"].astype(str)
    for column in ("player_id", "team_id", "opp_team_id"):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(
                "int64"
            )
    for column in (
        "minutes",
        "pts",
        "fga",
        "fg3_a",
        "fta",
        "usg_pct",
        "tchs",
        "team_fga",
        "team_pace",
        "team_off_rating",
        "team_def_rating",
        "game_total",
        "player_team_spread",
    ):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
        else:
            result[column] = np.nan
    result = _add_player_rates(result)
    result = _add_team_context(result)
    result = _add_out_starter_rates(result)
    return result.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def _safe_div(numer: pd.Series, denom: pd.Series) -> pd.Series:
    denom = denom.replace(0, np.nan)
    return numer / denom


def _group_keys(frame: pd.DataFrame, columns: list[str]) -> pd.Series | list[pd.Series]:
    if len(columns) == 1:
        return frame[columns[0]]
    return [frame[column] for column in columns]


def _drop_group_level(series: pd.Series, n_keys: int = 1) -> pd.Series:
    if isinstance(series.index, pd.MultiIndex) and series.index.nlevels == n_keys + 1:
        return series.reset_index(level=list(range(n_keys)), drop=True)
    if isinstance(series.index, pd.MultiIndex):
        return series.reset_index(level=0, drop=True)
    return series


def _prior_shift(frame: pd.DataFrame, column: str, by: list[str]) -> pd.Series:
    return frame.groupby(by, sort=False)[column].shift(1)


def _prior_sum(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
    window: int,
) -> pd.Series:
    shifted = _prior_shift(frame, column, by)
    rolled = (
        shifted.groupby(_group_keys(frame, by), sort=False)
        .rolling(window, min_periods=1)
        .sum()
    )
    return _drop_group_level(rolled, n_keys=len(by)).reindex(frame.index)


def _prior_expanding_sum(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
) -> pd.Series:
    shifted = _prior_shift(frame, column, by)
    expanded = (
        shifted.groupby(_group_keys(frame, by), sort=False)
        .expanding(min_periods=1)
        .sum()
    )
    return _drop_group_level(expanded, n_keys=len(by)).reindex(frame.index)


def _prior_roll_mean(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
    window: int,
) -> pd.Series:
    shifted = _prior_shift(frame, column, by)
    rolled = (
        shifted.groupby(_group_keys(frame, by), sort=False)
        .rolling(window, min_periods=1)
        .mean()
    )
    return _drop_group_level(rolled, n_keys=len(by)).reindex(frame.index)


def _add_player_rates(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    player = ["player_id"]
    minutes_10 = _prior_sum(result, "minutes", player, RATE_WINDOW)
    minutes_20 = _prior_sum(result, "minutes", player, LONG_WINDOW)
    fga_10 = _prior_sum(result, "fga", player, RATE_WINDOW)
    fga_20 = _prior_sum(result, "fga", player, LONG_WINDOW)
    fta_20 = _prior_sum(result, "fta", player, LONG_WINDOW)
    result["rate_fga_per_min_10"] = _safe_div(fga_10, minutes_10)
    result["rate_fg3a_per_min_10"] = _safe_div(
        _prior_sum(result, "fg3_a", player, RATE_WINDOW),
        minutes_10,
    )
    result["rate_fta_per_min_10"] = _safe_div(
        _prior_sum(result, "fta", player, RATE_WINDOW),
        minutes_10,
    )
    result["_usg_x_min"] = result["usg_pct"] * result["minutes"]
    result["rate_usg_wmean_10"] = _safe_div(
        _prior_sum(result, "_usg_x_min", player, RATE_WINDOW),
        minutes_10,
    )
    result["rate_touches_per_min_10"] = _safe_div(
        _prior_sum(result, "tchs", player, RATE_WINDOW),
        minutes_10,
    )
    result["rate_fga_share_10"] = _safe_div(
        fga_10,
        _prior_sum(result, "team_fga", player, RATE_WINDOW),
    )
    result["rate_ts_20"] = _safe_div(
        _prior_sum(result, "pts", player, LONG_WINDOW),
        2.0 * (fga_20 + TS_FTA_WEIGHT * fta_20),
    )
    result["rate_three_attempt_10"] = _safe_div(
        _prior_sum(result, "fg3_a", player, RATE_WINDOW),
        fga_10,
    )
    result["rate_free_throw_10"] = _safe_div(
        _prior_sum(result, "fta", player, RATE_WINDOW),
        fga_10,
    )
    result["rate_ppm_10"] = _safe_div(
        _prior_sum(result, "pts", player, RATE_WINDOW),
        minutes_10,
    )
    result["rate_ppm_20"] = _safe_div(
        _prior_sum(result, "pts", player, LONG_WINDOW),
        minutes_20,
    )
    result = _add_current_team_rate(result)
    result = _add_opponent_rates(result)
    return result.drop(columns=["_usg_x_min"])


def _add_current_team_rate(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    previous_team = _prior_shift(result, "team_id", ["player_id"])
    same_team = result["team_id"].eq(previous_team)
    result["_new_stint"] = (~same_team.fillna(False)).astype(int)
    result["_stint_id"] = result.groupby("player_id", sort=False)["_new_stint"].cumsum()
    stint = ["player_id", "_stint_id"]
    result["rate_ppm_current_team"] = _safe_div(
        _prior_expanding_sum(result, "pts", stint),
        _prior_expanding_sum(result, "minutes", stint),
    )
    return result.drop(columns=["_new_stint", "_stint_id"])


def _add_opponent_rates(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["rate_ppm_vs_opp"] = np.nan
    result["rate_fga_per_min_vs_opp"] = np.nan
    if "opp_team_id" not in result.columns:
        return result
    known = result["opp_team_id"].notna()
    if not bool(known.any()):
        return result
    missing = pd.Series(
        [f"__missing_rate_{i}" for i in range(len(result))],
        index=result.index,
    )
    result["_opp_for_rate"] = result["opp_team_id"].where(known, missing)
    keys = ["player_id", "_opp_for_rate"]
    minutes = _prior_expanding_sum(result, "minutes", keys)
    result["rate_ppm_vs_opp"] = _safe_div(
        _prior_expanding_sum(result, "pts", keys),
        minutes,
    )
    result["rate_fga_per_min_vs_opp"] = _safe_div(
        _prior_expanding_sum(result, "fga", keys),
        minutes,
    )
    result.loc[~known, ["rate_ppm_vs_opp", "rate_fga_per_min_vs_opp"]] = np.nan
    return result.drop(columns=["_opp_for_rate"])


def _add_team_context(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    teams = (
        result.loc[
            :,
            [
                "season_year",
                "game_id",
                "game_date",
                "team_id",
                "team_pace",
                "team_off_rating",
                "team_def_rating",
            ],
        ]
        .drop_duplicates(["game_id", "team_id"])
        .sort_values(["team_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    teams["rate_team_pace_10"] = _prior_roll_mean(
        teams, "team_pace", ["team_id"], RATE_WINDOW
    )
    teams["rate_team_off_10"] = _prior_roll_mean(
        teams, "team_off_rating", ["team_id"], RATE_WINDOW
    )
    teams["rate_team_def_10"] = _prior_roll_mean(
        teams, "team_def_rating", ["team_id"], RATE_WINDOW
    )
    own = teams.loc[:, ["game_id", "team_id", "rate_team_pace_10", "rate_team_off_10"]]
    opponent = teams.loc[
        :,
        ["game_id", "team_id", "rate_team_pace_10", "rate_team_def_10"],
    ].rename(
        columns={
            "team_id": "opp_team_id",
            "rate_team_pace_10": "rate_opp_pace_10",
            "rate_team_def_10": "rate_opp_def_10",
        }
    )
    result = result.merge(own, on=["game_id", "team_id"], how="left")
    if "opp_team_id" in result.columns:
        result = result.merge(opponent, on=["game_id", "opp_team_id"], how="left")
    else:
        result["rate_opp_pace_10"] = np.nan
        result["rate_opp_def_10"] = np.nan
    spread = result["player_team_spread"]
    result["rate_game_total"] = result["game_total"]
    result["rate_implied_team_total"] = result["game_total"] / 2.0 - spread / 2.0
    return result


def _including_window_rate(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    minutes = (
        ordered.groupby("player_id", sort=False)["minutes"]
        .rolling(RATE_WINDOW, min_periods=1)
        .sum()
    )
    minutes = _drop_group_level(minutes).reindex(ordered.index)
    usg_x_min = (ordered["usg_pct"] * ordered["minutes"]).groupby(
        ordered["player_id"],
        sort=False,
    ).rolling(RATE_WINDOW, min_periods=1).sum()
    usg_x_min = _drop_group_level(usg_x_min).reindex(ordered.index)
    fga = (
        ordered.groupby("player_id", sort=False)["fga"]
        .rolling(RATE_WINDOW, min_periods=1)
        .sum()
    )
    fga = _drop_group_level(fga).reindex(ordered.index)
    ordered["_asof_usg"] = _safe_div(usg_x_min, minutes)
    ordered["_asof_fga_per_min"] = _safe_div(fga, minutes)
    return ordered.loc[
        :,
        ["player_id", "game_date", "game_id", "_asof_usg", "_asof_fga_per_min"],
    ]


def _usual_starter_grid(frame: pd.DataFrame) -> pd.DataFrame:
    started = started_from_position(frame["start_position"])
    played = frame["minutes"].fillna(0).gt(0).astype(int)
    roster = prior_only_roster(frame)
    grid = roster.merge(
        frame.loc[:, ["team_id", "game_id", "player_id"]].assign(
            started=started.to_numpy(),
            played=played.to_numpy(),
            minutes=frame["minutes"].to_numpy(),
        ),
        on=["team_id", "game_id", "player_id"],
        how="left",
    )
    grid["minutes"] = grid["minutes"].fillna(0.0)
    grid["started"] = grid["started"].fillna(0).astype(int)
    grid["played"] = grid["played"].fillna(0).astype(int)
    schedule = (
        frame[["season_year", "team_id", "game_id", "game_date"]]
        .drop_duplicates(["team_id", "game_id"])
        .sort_values(["team_id", "game_date", "game_id"])
    )
    schedule["tg_num"] = schedule.groupby(
        ["season_year", "team_id"],
        sort=False,
    ).cumcount()
    grid = grid.merge(
        schedule.loc[:, ["team_id", "game_id", "tg_num"]],
        on=["team_id", "game_id"],
        how="left",
    )
    grid = grid.sort_values(["season_year", "team_id", "player_id", "tg_num"])
    grouped = grid.groupby(["season_year", "team_id", "player_id"], sort=False)
    grid["starts_lN"] = grouped["started"].transform(
        lambda series: series.shift(1).rolling(LOOKBACK_GAMES, min_periods=1).sum()
    )
    grid["mins_played"] = grid["minutes"].where(grid["played"].eq(1))
    grid["min_avg_lN"] = grouped["mins_played"].transform(
        lambda series: series.shift(1).rolling(LOOKBACK_GAMES, min_periods=1).mean()
    )
    grid = grid.sort_values(
        ["team_id", "game_id", "starts_lN", "min_avg_lN"],
        ascending=[True, True, False, False],
    )
    grid["starter_rank"] = grid.groupby(["team_id", "game_id"]).cumcount() + 1
    grid["is_usual_starter"] = (
        grid["starter_rank"].le(MAIN_STARTER_SLOTS) & grid["starts_lN"].gt(0)
    )
    return grid


def _add_out_starter_rates(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    asof = _including_window_rate(result).drop(columns=["game_id"]).sort_values(
        ["game_date", "player_id"]
    )
    grid = _usual_starter_grid(result)
    left = grid.sort_values(["game_date", "player_id", "game_id"])
    attached = pd.merge_asof(
        left,
        asof,
        on="game_date",
        by="player_id",
        allow_exact_matches=False,
        direction="backward",
    )
    missing = attached.loc[
        attached["is_usual_starter"] & attached["played"].eq(0)
    ].copy()
    if missing.empty:
        totals = pd.DataFrame(
            columns=[
                "team_id",
                "game_id",
                "rate_out_starter_usg",
                "rate_out_starter_fga_per_min",
            ]
        )
    else:
        totals = missing.groupby(["team_id", "game_id"], as_index=False).agg(
            rate_out_starter_usg=("_asof_usg", "sum"),
            rate_out_starter_fga_per_min=("_asof_fga_per_min", "sum"),
        )
    result = result.merge(totals, on=["team_id", "game_id"], how="left")
    result["rate_out_starter_usg"] = result["rate_out_starter_usg"].fillna(0.0)
    result["rate_out_starter_fga_per_min"] = result[
        "rate_out_starter_fga_per_min"
    ].fillna(0.0)
    return result
