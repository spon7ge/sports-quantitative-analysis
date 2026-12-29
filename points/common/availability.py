"""Old minutes-model availability features under new set names.

Player history uses earlier appearances only. Roster membership for a
team-game uses appearances already observed, then stays open until the
player is seen on another team. Group B reads who appeared tonight, so
it is a lineup or injury-report stand-in. Holdout seasons stay closed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from points.common.features import STARTER_TONIGHT_FEATURES, started_from_position

LOOKBACK_GAMES = 10
MAIN_STARTER_SLOTS = 5
STAR_SLOTS = 3
DAYS_SINCE_CAP = 30
APPEARANCE_LOOKBACK_DAYS = 7
P80_MIN_PERIODS = 5

AVAIL_TONIGHT_FEATURES = STARTER_TONIGHT_FEATURES
AVAIL_GROUP_A = ("starter_rank", "min_avg_lN")
AVAIL_GROUP_B = ("starter_min_missing_teammates", "total_stars_active")
AVAIL_GROUP_C = ("min_ewm_hl_10", "min_p80_10", "min_p80_minus_p20_10")
AVAIL_GROUP_D = (
    "player_days_since_appearance",
    "player_appearances_prev_7d",
)
AVAIL_GROUP_E = ("min_mean_vs_opp", "games_vs_opp")
AVAIL_ALL_FEATURES = (
    *AVAIL_TONIGHT_FEATURES,
    *AVAIL_GROUP_A,
    *AVAIL_GROUP_B,
    *AVAIL_GROUP_C,
    *AVAIL_GROUP_D,
    *AVAIL_GROUP_E,
)
OWN_LAGGED_FEATURES = (
    *AVAIL_GROUP_A,
    *AVAIL_GROUP_C,
    *AVAIL_GROUP_D,
    *AVAIL_GROUP_E,
    "starter_min_missing_teammates",
)


def availability_sets() -> dict[str, tuple[str, ...]]:
    """05b set 3, then that set plus one old-minutes group, then all groups."""
    tonight = AVAIL_TONIGHT_FEATURES
    return {
        "tonight": tonight,
        "A": (*tonight, *AVAIL_GROUP_A),
        "B": (*tonight, *AVAIL_GROUP_B),
        "C": (*tonight, *AVAIL_GROUP_C),
        "D": (*tonight, *AVAIL_GROUP_D),
        "E": (*tonight, *AVAIL_GROUP_E),
        "all": AVAIL_ALL_FEATURES,
    }


def add_availability_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged minutes-model columns and prior-only starter availability.

    Call this on the full appearance log so ranks and missing-teammate
    counts see every appearance, including games the modeling universe
    later drops. Rows stay.
    """
    result = frame.copy()
    if "start_position" not in result.columns:
        raise ValueError("start_position is required for availability features")
    result["game_date"] = pd.to_datetime(result["game_date"])
    result["minutes"] = pd.to_numeric(result["minutes"], errors="coerce")
    result = _add_player_history(result)
    result = _add_roster_availability(result)
    return result.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def prior_only_roster(frame: pd.DataFrame) -> pd.DataFrame:
    """Players treated as on a team for each team-game, using prior games only.

    A player joins after the first appearance for that team-season. They
    stay until a later appearance for another team is observed. Tonight's
    appearance also places them on the roster. The old last-game-of-season
    window is not used.
    """
    work = _prepared_appearances(frame)
    schedule = (
        work[["season_year", "team_id", "game_id", "game_date"]]
        .drop_duplicates(["team_id", "game_id"])
        .sort_values(["season_year", "team_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    appearances = work.sort_values(
        ["player_id", "season_year", "game_date", "game_id"]
    )
    by_player = {
        key: group.loc[:, ["game_date", "game_id", "team_id"]].to_numpy()
        for key, group in appearances.groupby(
            ["season_year", "player_id"],
            sort=False,
        )
    }
    season_players = (
        work.groupby(["season_year", "team_id"], sort=False)["player_id"]
        .unique()
        .to_dict()
    )
    rows: list[dict[str, object]] = []
    for game in schedule.itertuples(index=False):
        tonight = set(
            work.loc[
                work["team_id"].eq(game.team_id) & work["game_id"].eq(game.game_id),
                "player_id",
            ]
        )
        candidates = set(season_players.get((game.season_year, game.team_id), []))
        candidates.update(tonight)
        game_key = (pd.Timestamp(game.game_date), str(game.game_id))
        for player_id in candidates:
            history = by_player.get((game.season_year, player_id))
            if player_id in tonight or _still_on_team(
                history,
                team_id=game.team_id,
                game_key=game_key,
            ):
                rows.append(
                    {
                        "season_year": game.season_year,
                        "team_id": game.team_id,
                        "game_id": game.game_id,
                        "game_date": game.game_date,
                        "player_id": player_id,
                    }
                )
    if not rows:
        return pd.DataFrame(
            columns=[
                "season_year",
                "team_id",
                "game_id",
                "game_date",
                "player_id",
            ]
        )
    return pd.DataFrame(rows)


def starter_out_group(frame: pd.DataFrame) -> pd.Series:
    """Label team-games where at least one main starter did not appear."""
    missing = pd.to_numeric(frame["main_starters_out"], errors="coerce")
    group = pd.Series(pd.NA, index=frame.index, dtype="string")
    group = group.mask(missing.eq(0.0), "no_starter_out")
    group = group.mask(missing.gt(0.0), "starter_out")
    return group


def _prepared_appearances(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    work["minutes"] = pd.to_numeric(work["minutes"], errors="coerce")
    work["season_year"] = work["season_year"].astype(str)
    return work


def _still_on_team(
    history: np.ndarray | None,
    *,
    team_id: object,
    game_key: tuple[pd.Timestamp, str],
) -> bool:
    if history is None or len(history) == 0:
        return False
    last_team = None
    for game_date, game_id, appearance_team in history:
        key = (pd.Timestamp(game_date), str(game_id))
        if key >= game_key:
            break
        last_team = appearance_team
    if last_team is None:
        return False
    return str(last_team) == str(team_id)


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


def _prior_ewm(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
    halflife: float,
) -> pd.Series:
    shifted = _prior_shift(frame, column, by)
    return shifted.groupby(_group_keys(frame, by), sort=False).transform(
        lambda series: series.ewm(
            halflife=halflife,
            adjust=False,
            min_periods=1,
        ).mean()
    )


def _prior_quantile(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
    window: int,
    quantile: float,
) -> pd.Series:
    shifted = _prior_shift(frame, column, by)
    rolled = (
        shifted.groupby(_group_keys(frame, by), sort=False)
        .rolling(window, min_periods=P80_MIN_PERIODS)
        .quantile(quantile)
    )
    return _drop_group_level(rolled, n_keys=len(by)).reindex(frame.index)


def _prior_expanding_mean(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
) -> pd.Series:
    shifted = _prior_shift(frame, column, by)
    expanded = (
        shifted.groupby(_group_keys(frame, by), sort=False)
        .expanding(min_periods=1)
        .mean()
    )
    return _drop_group_level(expanded, n_keys=len(by)).reindex(frame.index)


def _lookback_count(
    dates: np.ndarray,
    counted: np.ndarray,
    days: int,
) -> np.ndarray:
    if len(dates) == 0:
        return np.array([], dtype=float)
    start = dates - np.timedelta64(days, "D")
    if len(counted) == 0:
        return np.zeros(len(dates), dtype=float)
    left = np.searchsorted(counted, start, side="left")
    right = np.searchsorted(counted, dates, side="left")
    return (right - left).astype(float)


def _add_player_history(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    player_keys = ["player_id"]
    result["min_ewm_hl_10"] = _prior_ewm(
        result,
        "minutes",
        player_keys,
        halflife=10,
    )
    result["min_p80_10"] = _prior_quantile(
        result,
        "minutes",
        player_keys,
        LOOKBACK_GAMES,
        0.80,
    )
    result["min_p20_10"] = _prior_quantile(
        result,
        "minutes",
        player_keys,
        LOOKBACK_GAMES,
        0.20,
    )
    result["min_p80_minus_p20_10"] = result["min_p80_10"] - result["min_p20_10"]
    result = _add_schedule_history(result)
    result = _add_opponent_history(result)
    return result


def _add_schedule_history(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    days = pd.Series(np.nan, index=result.index)
    appearances = pd.Series(np.nan, index=result.index)
    appeared = result["minutes"].fillna(0).gt(0)
    grouped = result.groupby(["player_id", "season_year"], sort=False)
    for _, group in grouped:
        group_appeared = appeared.loc[group.index]
        prior_appearance = (
            group["game_date"].where(group_appeared).shift(1).ffill()
        )
        gap = (group["game_date"] - prior_appearance).dt.days.clip(
            upper=DAYS_SINCE_CAP
        )
        days.loc[group.index] = gap
        dates = pd.to_datetime(group["game_date"]).to_numpy()
        appearances.loc[group.index] = _lookback_count(
            dates,
            counted=dates[group_appeared.to_numpy()],
            days=APPEARANCE_LOOKBACK_DAYS,
        )
    result["player_days_since_appearance"] = days
    result["player_appearances_prev_7d"] = appearances
    return result


def _add_opponent_history(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["min_mean_vs_opp"] = np.nan
    result["games_vs_opp"] = np.nan
    if "opp_team_id" not in result.columns:
        return result
    known = result["opp_team_id"].notna()
    if not bool(known.any()):
        return result
    missing = pd.Series(
        [f"__missing_{i}" for i in range(len(result))],
        index=result.index,
    )
    result["_opp_for_minutes"] = result["opp_team_id"].where(known, missing)
    keys = ["player_id", "_opp_for_minutes"]
    result["min_mean_vs_opp"] = _prior_expanding_mean(
        result,
        "minutes",
        keys,
    )
    observed = result["minutes"].notna().astype(float)
    shifted = observed.groupby(
        [result[column] for column in keys],
        sort=False,
    ).shift(1).fillna(0)
    result["games_vs_opp"] = shifted.groupby(
        _group_keys(result, keys),
        sort=False,
    ).cumsum()
    result.loc[~known, ["min_mean_vs_opp", "games_vs_opp"]] = np.nan
    return result.drop(columns=["_opp_for_minutes"])


def _add_roster_availability(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    started = started_from_position(result["start_position"])
    played = result["minutes"].fillna(0).gt(0).astype(int)
    roster = prior_only_roster(result)
    grid = roster.merge(
        result.loc[
            :,
            ["team_id", "game_id", "player_id", "minutes"],
        ].assign(started=started.to_numpy(), played=played.to_numpy()),
        on=["team_id", "game_id", "player_id"],
        how="left",
    )
    grid["minutes"] = grid["minutes"].fillna(0.0)
    grid["started"] = grid["started"].fillna(0).astype(int)
    grid["played"] = grid["played"].fillna(0).astype(int)
    schedule = (
        result[["season_year", "team_id", "game_id", "game_date"]]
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
    grid = grid.sort_values(
        ["season_year", "team_id", "player_id", "tg_num"]
    )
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
    grid["is_main_starter"] = (
        grid["starter_rank"].le(MAIN_STARTER_SLOTS) & grid["starts_lN"].gt(0)
    ).astype(int)

    main = grid.loc[grid["is_main_starter"].eq(1)].copy()
    if main.empty:
        team_feats = pd.DataFrame(
            columns=[
                "team_id",
                "game_id",
                "main_starters_playing",
                "main_starters_defined",
                "starter_min_missing",
            ]
        )
    else:
        team_feats = (
            main.assign(
                missing_min=main["min_avg_lN"].where(main["played"].eq(0), 0.0)
            )
            .groupby(["team_id", "game_id"], as_index=False)
            .agg(
                main_starters_playing=("played", "sum"),
                main_starters_defined=("player_id", "size"),
                starter_min_missing=("missing_min", "sum"),
            )
        )

    stars = grid.loc[grid["starter_rank"].le(STAR_SLOTS)].copy()
    if stars.empty:
        star_counts = pd.DataFrame(columns=["team_id", "game_id", "total_stars_active"])
    else:
        star_counts = (
            stars.groupby(["team_id", "game_id"], as_index=False)["played"]
            .sum()
            .rename(columns={"played": "total_stars_active"})
        )

    out = result.merge(team_feats, on=["team_id", "game_id"], how="left")
    out = out.merge(
        grid.loc[
            :,
            [
                "team_id",
                "game_id",
                "player_id",
                "is_main_starter",
                "min_avg_lN",
                "starter_rank",
            ],
        ],
        on=["team_id", "game_id", "player_id"],
        how="left",
    )
    out = out.merge(star_counts, on=["team_id", "game_id"], how="left")
    own_missing = np.where(
        out["is_main_starter"].eq(1) & out["minutes"].fillna(0).eq(0),
        out["min_avg_lN"].fillna(0.0),
        0.0,
    )
    out["starter_min_missing"] = out["starter_min_missing"].fillna(0.0)
    out["starter_min_missing_teammates"] = out["starter_min_missing"] - own_missing
    out["main_starters_playing"] = out["main_starters_playing"].fillna(0)
    out["main_starters_defined"] = out["main_starters_defined"].fillna(0)
    out["main_starters_out"] = (
        out["main_starters_defined"] - out["main_starters_playing"]
    )
    out["total_stars_active"] = out["total_stars_active"].fillna(0).astype(int)
    return out.drop(columns=["starter_min_missing"])
