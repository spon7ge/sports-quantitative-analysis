"""Tonight availability from start_position only.

Usual-starter ranks still use earlier starts and minutes. A missing
starter is a usual starter who is not starting tonight. A star is
active when a top-3 player starts tonight. Tonight's minutes never
enter these fields. Existing 05c/05d builders stay unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from points.common.availability import (
    LOOKBACK_GAMES,
    MAIN_STARTER_SLOTS,
    STAR_SLOTS,
    _add_player_history,
    _still_on_team,
)
from points.common.features import started_from_position
from points.common.rate import (
    RATE_ALL_FEATURES,
    _add_player_rates,
    _add_team_context,
    _including_window_rate,
)

STARTER_ONLY_TONIGHT_FEATURES = (
    "started_tonight",
    "tonight_start_x_new",
    "starter_min_missing_teammates",
    "total_stars_active",
    "rate_out_starter_usg",
    "rate_out_starter_fga_per_min",
)


def prior_or_starting_roster(frame: pd.DataFrame) -> pd.DataFrame:
    """Prior-only roster, plus anyone starting tonight.

    Tonight's appearance does not place a player on the roster.
    """
    work = frame.copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    work["season_year"] = work["season_year"].astype(str)
    started = started_from_position(work["start_position"])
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
        tonight_starters = set(
            work.loc[
                work["team_id"].eq(game.team_id)
                & work["game_id"].eq(game.game_id)
                & started.eq(1.0),
                "player_id",
            ]
        )
        candidates = set(season_players.get((game.season_year, game.team_id), []))
        candidates.update(tonight_starters)
        game_key = (pd.Timestamp(game.game_date), str(game.game_id))
        for player_id in candidates:
            history = by_player.get((game.season_year, player_id))
            if player_id in tonight_starters or _still_on_team(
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
            columns=["season_year", "team_id", "game_id", "game_date", "player_id"]
        )
    return pd.DataFrame(rows)


def _starter_grid(frame: pd.DataFrame) -> pd.DataFrame:
    started = started_from_position(frame["start_position"])
    roster = prior_or_starting_roster(frame)
    minutes = pd.to_numeric(frame["minutes"], errors="coerce")
    grid = roster.merge(
        frame.loc[:, ["team_id", "game_id", "player_id"]].assign(
            started=started.to_numpy(),
            minutes=minutes.to_numpy(),
        ),
        on=["team_id", "game_id", "player_id"],
        how="left",
    )
    grid["minutes"] = grid["minutes"].fillna(0.0)
    grid["started"] = grid["started"].fillna(0).astype(int)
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
    # Prior minutes stay lagged. Tonight's minutes never enter the rank.
    played_prior_minutes = grid["minutes"].where(grid["minutes"].gt(0))
    grid["mins_played"] = played_prior_minutes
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
    )
    return grid


def add_starter_only_availability(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged minutes history and starter-only Group B fields."""
    if "start_position" not in frame.columns:
        raise ValueError("start_position is required for starter-only features")
    result = frame.copy()
    result["game_date"] = pd.to_datetime(result["game_date"])
    result["minutes"] = pd.to_numeric(result["minutes"], errors="coerce")
    result = _add_player_history(result)
    grid = _starter_grid(result)
    main = grid.loc[grid["is_main_starter"]].copy()
    if main.empty:
        team_feats = pd.DataFrame(
            columns=[
                "team_id",
                "game_id",
                "main_starters_starting",
                "main_starters_defined",
                "starter_min_missing",
            ]
        )
    else:
        team_feats = (
            main.assign(
                missing_min=main["min_avg_lN"].where(main["started"].eq(0), 0.0)
            )
            .groupby(["team_id", "game_id"], as_index=False)
            .agg(
                main_starters_starting=("started", "sum"),
                main_starters_defined=("player_id", "size"),
                starter_min_missing=("missing_min", "sum"),
            )
        )
    stars = grid.loc[grid["starter_rank"].le(STAR_SLOTS)].copy()
    if stars.empty:
        star_counts = pd.DataFrame(columns=["team_id", "game_id", "total_stars_active"])
    else:
        star_counts = (
            stars.groupby(["team_id", "game_id"], as_index=False)["started"]
            .sum()
            .rename(columns={"started": "total_stars_active"})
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
    started_tonight = started_from_position(out["start_position"])
    own_missing = np.where(
        out["is_main_starter"].eq(True) & started_tonight.eq(0.0),
        out["min_avg_lN"].fillna(0.0),
        0.0,
    )
    out["starter_min_missing"] = out["starter_min_missing"].fillna(0.0)
    out["starter_min_missing_teammates"] = out["starter_min_missing"] - own_missing
    out["main_starters_starting"] = out["main_starters_starting"].fillna(0)
    out["main_starters_defined"] = out["main_starters_defined"].fillna(0)
    out["main_starters_out"] = (
        out["main_starters_defined"] - out["main_starters_starting"]
    )
    out["total_stars_active"] = out["total_stars_active"].fillna(0).astype(int)
    return out.drop(columns=["starter_min_missing"])


def add_starter_only_out_rates(frame: pd.DataFrame) -> pd.DataFrame:
    """Group E from usual starters who are not starting tonight."""
    result = frame.copy()
    asof = _including_window_rate(result).drop(columns=["game_id"]).sort_values(
        ["game_date", "player_id"]
    )
    grid = _starter_grid(result)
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
        attached["is_main_starter"] & attached["started"].eq(0)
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
    drop_cols = [
        column
        for column in ("rate_out_starter_usg", "rate_out_starter_fga_per_min")
        if column in result.columns
    ]
    if drop_cols:
        result = result.drop(columns=drop_cols)
    result = result.merge(totals, on=["team_id", "game_id"], how="left")
    result["rate_out_starter_usg"] = result["rate_out_starter_usg"].fillna(0.0)
    result["rate_out_starter_fga_per_min"] = result[
        "rate_out_starter_fga_per_min"
    ].fillna(0.0)
    return result


def add_starter_only_rate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """05d rate groups A-D, with Group E from tonight's starters."""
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
    result = add_starter_only_out_rates(result)
    missing_rate = [name for name in RATE_ALL_FEATURES if name not in result.columns]
    if missing_rate:
        raise ValueError("starter-only rate missing: " + ", ".join(missing_rate))
    return result.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def add_starter_only_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Availability and rate history using tonight's start_position only."""
    history = add_starter_only_availability(frame)
    return add_starter_only_rate_features(history)
