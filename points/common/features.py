"""Lagged scoring signals for the points EDA notebooks.

Every player and opponent feature uses only earlier games. Holdout
seasons stay closed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from points.common.data import (
    CLEAN_PARQUET,
    DEV_SEASONS,
    MIN_PRIOR_GAMES,
    assert_dev_only,
)

RECENT_GAMES = 5
UNIVERSE_MINUTES = 15.0
MIN_SEASON_GAMES = 5
N_BUCKETS = 5
N_BOOTSTRAP = 400
BOOTSTRAP_SEED = 42
TS_FTA_WEIGHT = 0.44
MODEL_FEATURES = (
    "form_ppm",
    "minutes_trend",
    "opp_pts_allowed",
    "opp_pace",
    "season_ppm",
    "season_minutes",
)
MINUTES_FEATURES = (
    "season_minutes",
    "minutes_last5_mean",
    "minutes_last_game",
    "minutes_trend",
    "rest_days",
    "is_home",
    "abs_closing_spread",
)
RATE_FEATURES = (
    "season_ppm",
    "last5_ppm",
    "form_ppm",
    "opp_pts_allowed",
    "opp_pace",
    "is_home",
)
DIRECT_POINTS_FEATURES = tuple(
    dict.fromkeys((*MINUTES_FEATURES, *RATE_FEATURES))
)
STARTER_CONTROL_FEATURES = (
    "season_minutes",
    "minutes_last5_mean",
    "minutes_last_game",
    "rest_days",
    "is_home",
    "abs_closing_spread",
)
STARTER_PAST_FEATURES = (
    *STARTER_CONTROL_FEATURES,
    "started_last_game",
    "start_share_last5",
    "season_start_share",
)
STARTER_TONIGHT_FEATURES = (
    *STARTER_PAST_FEATURES,
    "started_tonight",
    "tonight_start_x_new",
)
FORBIDDEN_FEATURES = frozenset(
    {
        "minutes",
        "pts",
        "pts_per_min",
        "fga",
        "fg3_a",
        "fta",
        "usg_pct",
    }
)


def load_dev_clean(path: Path | None = None) -> pd.DataFrame:
    """Load 01's clean parquet and keep development seasons only."""
    parquet = Path(path) if path is not None else CLEAN_PARQUET
    frame = pd.read_parquet(parquet)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    seasons = frame["season_year"].astype(str)
    dev = frame.loc[seasons.isin(DEV_SEASONS)].copy()
    assert_dev_only(dev)
    return dev.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def _group_rolling(
    shifted: pd.Series,
    keys: list[pd.Series],
    window: int,
    method: str,
) -> pd.Series:
    rolled = getattr(
        shifted.groupby(keys, sort=False).rolling(
            window,
            min_periods=window,
        ),
        method,
    )()
    for _ in keys:
        rolled = rolled.droplevel(0)
    return rolled.reindex(shifted.index)


def _group_expanding(
    shifted: pd.Series,
    keys: list[pd.Series],
    method: str,
    min_periods: int = 1,
) -> pd.Series:
    expanded = getattr(
        shifted.groupby(keys, sort=False).expanding(min_periods=min_periods),
        method,
    )()
    for _ in keys:
        expanded = expanded.droplevel(0)
    return expanded.reindex(shifted.index)


def _keys(frame: pd.DataFrame, columns: list[str]) -> list[pd.Series]:
    return [frame[column] for column in columns]


def _prior_shift(frame: pd.DataFrame, column: str, by: list[str]) -> pd.Series:
    return frame.groupby(by, sort=False)[column].shift(1)


def _safe_div(numer: pd.Series, denom: pd.Series) -> pd.Series:
    denom = denom.replace(0, np.nan)
    return numer / denom


def _true_shooting(pts: pd.Series, fga: pd.Series, fta: pd.Series) -> pd.Series:
    return _safe_div(pts, 2.0 * (fga + TS_FTA_WEIGHT * fta))


def _team_games(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "season_year",
        "game_id",
        "game_date",
        "team_id",
        "opp_pts",
        "team_pace",
    ]
    teams = (
        frame.loc[:, cols]
        .drop_duplicates(["game_id", "team_id"])
        .sort_values(["team_id", "season_year", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    teams["pts_allowed"] = pd.to_numeric(teams["opp_pts"], errors="coerce")
    teams["team_pace"] = pd.to_numeric(teams["team_pace"], errors="coerce")
    by = ["team_id", "season_year"]
    keys = _keys(teams, by)
    allowed_shift = _prior_shift(teams, "pts_allowed", by)
    pace_shift = _prior_shift(teams, "team_pace", by)
    teams["prior_pts_allowed"] = _group_expanding(allowed_shift, keys, "mean")
    teams["prior_pace"] = _group_expanding(pace_shift, keys, "mean")
    teams["opp_prior_games"] = _group_expanding(
        allowed_shift,
        keys,
        "count",
        min_periods=0,
    )
    prev_date = teams.groupby(by, sort=False)["game_date"].shift(1)
    teams["rest_days"] = (teams["game_date"] - prev_date).dt.days
    teams["is_back_to_back"] = teams["rest_days"].eq(1).astype("float")
    teams.loc[teams["rest_days"].isna(), "is_back_to_back"] = np.nan
    return teams


def add_lagged_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add prior-only form, volume, efficiency, opponent, and rest fields."""
    result = frame.copy()
    result["game_date"] = pd.to_datetime(result["game_date"])
    for column in ("minutes", "pts", "fga", "fg3_a", "fta", "usg_pct"):
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result = result.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    player_keys = _keys(result, ["player_id"])
    season_keys = _keys(result, ["player_id", "season_year"])
    result["prior_appearances"] = result.groupby("player_id", sort=False).cumcount()
    result["season_prior_games"] = result.groupby(
        ["player_id", "season_year"],
        sort=False,
    ).cumcount()

    for column in ("minutes", "pts", "fga", "fg3_a", "fta", "usg_pct"):
        shifted = _prior_shift(result, column, ["player_id"])
        result[f"{column}_last5"] = _group_rolling(
            shifted,
            player_keys,
            RECENT_GAMES,
            "sum" if column != "usg_pct" else "mean",
        )
        season_shifted = _prior_shift(
            result,
            column,
            ["player_id", "season_year"],
        )
        result[f"{column}_season"] = _group_expanding(
            season_shifted,
            season_keys,
            "sum",
        )

    result["minutes_last5_mean"] = result["minutes_last5"] / RECENT_GAMES
    result["pts_mean_10"] = _group_rolling(
        _prior_shift(result, "pts", ["player_id"]),
        player_keys,
        MIN_PRIOR_GAMES,
        "mean",
    )
    result["season_pts_mean"] = _group_expanding(
        _prior_shift(result, "pts", ["player_id", "season_year"]),
        season_keys,
        "mean",
    )
    result["prior_minutes_10"] = _group_rolling(
        _prior_shift(result, "minutes", ["player_id"]),
        player_keys,
        MIN_PRIOR_GAMES,
        "mean",
    )
    result["last5_ppm"] = _safe_div(result["pts_last5"], result["minutes_last5"])
    result["season_ppm"] = _safe_div(result["pts_season"], result["minutes_season"])
    result["form_ppm"] = result["last5_ppm"] - result["season_ppm"]
    result["season_minutes"] = _safe_div(
        result["minutes_season"],
        result["season_prior_games"],
    )
    result["minutes_trend"] = result["minutes_last5_mean"] - result["season_minutes"]
    result["fga_per_min_5"] = _safe_div(result["fga_last5"], result["minutes_last5"])
    result["fg3a_per_min_5"] = _safe_div(
        result["fg3_a_last5"],
        result["minutes_last5"],
    )
    result["fta_per_min_5"] = _safe_div(result["fta_last5"], result["minutes_last5"])
    result["usg_5"] = result["usg_pct_last5"]
    result["ts_recent"] = _true_shooting(
        result["pts_last5"],
        result["fga_last5"],
        result["fta_last5"],
    )
    result["ts_season"] = _true_shooting(
        result["pts_season"],
        result["fga_season"],
        result["fta_season"],
    )
    result["ts_delta"] = result["ts_recent"] - result["ts_season"]
    result["prior_ppm"] = result["season_ppm"]
    result["prior_minutes"] = result["season_minutes"]

    teams = _team_games(result)
    rest = teams[
        ["game_id", "team_id", "rest_days", "is_back_to_back"]
    ]
    opponent = teams[
        [
            "game_id",
            "team_id",
            "prior_pts_allowed",
            "prior_pace",
            "opp_prior_games",
        ]
    ].rename(
        columns={
            "team_id": "opp_team_id",
            "prior_pts_allowed": "opp_pts_allowed",
            "prior_pace": "opp_pace",
        }
    )
    drop_after_game = [
        column
        for column in ("opp_pace", "rest_days", "is_back_to_back")
        if column in result.columns
    ]
    if drop_after_game:
        result = result.drop(columns=drop_after_game)
    result = result.merge(rest, on=["game_id", "team_id"], how="left")
    result = result.merge(opponent, on=["game_id", "opp_team_id"], how="left")
    return result.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def add_linear_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add last-game minutes and absolute closing spread. Keep every row.

    Last-game minutes use the player's previous appearance only. Closing
    spread is a pregame field. Missing spreads stay missing so a later
    fold can fill them from training rows.
    """
    result = frame.copy()
    needed = {
        "minutes_last5_mean",
        "last5_ppm",
        "rest_days",
        "season_ppm",
        "season_minutes",
    }
    if not needed.issubset(result.columns):
        result = add_lagged_features(result)
    result["game_date"] = pd.to_datetime(result["game_date"])
    result["minutes"] = pd.to_numeric(result["minutes"], errors="coerce")
    ordered = result.sort_values(["player_id", "game_date", "game_id"])
    last_game = ordered.groupby("player_id", sort=False)["minutes"].shift(1)
    result["minutes_last_game"] = last_game.reindex(result.index)
    if "player_team_spread" in result.columns:
        spread = pd.to_numeric(result["player_team_spread"], errors="coerce")
    else:
        spread = pd.Series(np.nan, index=result.index)
    result["abs_closing_spread"] = spread.abs()
    return result


def started_from_position(start_position: pd.Series) -> pd.Series:
    """A started game has a non-empty start_position after stripping blanks."""
    text = start_position.astype("string").fillna("").str.strip()
    return text.ne("").astype(float)


def add_starter_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged start history and tonight's box-score starter stand-in.

    Past starts use earlier appearances only. Tonight's starter is the
    box-score start_position, not a timestamped lineup feed. Call this
    on the full appearance log so last-5 and season shares see games
    that the modeling universe later drops. Rows stay.
    """
    result = frame.copy()
    if "minutes_last_game" not in result.columns:
        result = add_linear_features(result)
    if "start_position" not in result.columns:
        raise ValueError("start_position is required for starter features")
    result["game_date"] = pd.to_datetime(result["game_date"])
    started = started_from_position(result["start_position"])
    result["started_tonight"] = started
    ordered = result.sort_values(["player_id", "game_date", "game_id"])
    started_ordered = started_from_position(ordered["start_position"])
    player_keys = [ordered["player_id"]]
    season_keys = [ordered["player_id"], ordered["season_year"]]
    last_game = started_ordered.groupby(ordered["player_id"], sort=False).shift(1)
    last5 = _group_rolling(
        last_game,
        player_keys,
        RECENT_GAMES,
        "mean",
    )
    season_share = _group_expanding(
        started_ordered.groupby(
            [ordered["player_id"], ordered["season_year"]],
            sort=False,
        ).shift(1),
        season_keys,
        "mean",
    )
    result["started_last_game"] = last_game.reindex(result.index)
    result["start_share_last5"] = last5.reindex(result.index)
    result["season_start_share"] = season_share.reindex(result.index)
    result["tonight_start_x_new"] = result["started_tonight"] * (
        1.0 - result["start_share_last5"]
    )
    return result


def start_change_group(frame: pd.DataFrame) -> pd.Series:
    """Label new starters and newly benched players from tonight and last game."""
    tonight = pd.to_numeric(frame["started_tonight"], errors="coerce")
    last = pd.to_numeric(frame["started_last_game"], errors="coerce")
    group = pd.Series(pd.NA, index=frame.index, dtype="string")
    known = tonight.notna() & last.notna()
    group = group.mask(known & tonight.eq(1.0) & last.eq(0.0), "new_starter")
    group = group.mask(known & tonight.eq(0.0) & last.eq(1.0), "newly_benched")
    group = group.mask(known & tonight.eq(1.0) & last.eq(1.0), "kept_start")
    group = group.mask(known & tonight.eq(0.0) & last.eq(0.0), "kept_bench")
    return group


def minute_universe_mask(frame: pd.DataFrame) -> pd.Series:
    """Players averaging 15+ minutes over their prior 10 appearances."""
    return (frame["prior_appearances"] >= MIN_PRIOR_GAMES) & (
        frame["prior_minutes_10"] >= UNIVERSE_MINUTES
    )


def apply_minute_universe(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep lagged rows that clear the shared 15-minute universe rule."""
    featured = frame
    if "prior_minutes_10" not in featured.columns:
        featured = add_lagged_features(featured)
    return featured.loc[minute_universe_mask(featured)].copy()


def assert_model_features(features: tuple[str, ...] | list[str]) -> None:
    leaked = FORBIDDEN_FEATURES.intersection(features)
    if leaked:
        raise ValueError(
            "same-game outcomes cannot be model features: "
            + ", ".join(sorted(leaked))
        )
    missing = [name for name in MODEL_FEATURES if name not in features]
    extra = [name for name in features if name not in MODEL_FEATURES]
    if missing or extra:
        raise ValueError(
            "model features must match the locked list: "
            + ", ".join(MODEL_FEATURES)
        )


def analysis_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Development rows in the 15-minute prior universe, with residuals."""
    assert_dev_only(frame)
    featured = add_lagged_features(frame)
    ready = apply_minute_universe(featured)
    ready = ready.loc[
        (ready["season_prior_games"] >= MIN_SEASON_GAMES)
        & (ready["opp_prior_games"] >= MIN_SEASON_GAMES)
    ].copy()
    ready["pts_residual"] = scoring_residual(ready)
    ready["min_residual"] = minutes_residual(ready)
    return ready.reset_index(drop=True)


def scoring_residual(frame: pd.DataFrame) -> pd.Series:
    """Next-game points minus actual minutes times prior points per minute."""
    return frame["pts"] - frame["minutes"] * frame["prior_ppm"]


def minutes_residual(frame: pd.DataFrame) -> pd.Series:
    """Next-game minutes minus the prior season average."""
    return frame["minutes"] - frame["prior_minutes"]


def assign_date_buckets(
    frame: pd.DataFrame,
    signal_col: str,
    n_buckets: int = N_BUCKETS,
) -> pd.Series:
    """Quintile ranks within each game date. Dates with too few rows stay missing."""

    def _cut(series: pd.Series) -> pd.Series:
        valid = series.dropna()
        out = pd.Series(pd.NA, index=series.index, dtype="Float64")
        if valid.size < n_buckets:
            return out
        ranked = valid.rank(method="first")
        buckets = pd.qcut(ranked, n_buckets, labels=False)
        out.loc[valid.index] = buckets.astype("Float64")
        return out

    return frame.groupby("game_date", sort=False)[signal_col].transform(_cut)


def date_cluster_interval(
    frame: pd.DataFrame,
    residual_col: str,
    bucket_col: str,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Mean residual by bucket with a 95% interval resampled by game date."""
    work = frame.loc[
        frame[bucket_col].notna() & frame[residual_col].notna(),
        ["game_date", bucket_col, residual_col],
    ].copy()
    work[bucket_col] = work[bucket_col].astype(int)
    grouped = (
        work.groupby(["game_date", bucket_col], as_index=False)
        .agg(total=(residual_col, "sum"), n=(residual_col, "size"))
    )
    buckets = sorted(grouped[bucket_col].unique())
    dates = grouped["game_date"].drop_duplicates().to_numpy()
    date_index = {date: i for i, date in enumerate(dates)}
    n_dates = len(dates)
    totals = np.zeros((n_dates, len(buckets)))
    counts = np.zeros((n_dates, len(buckets)))
    bucket_index = {bucket: i for i, bucket in enumerate(buckets)}
    for row in grouped.itertuples(index=False):
        i = date_index[row.game_date]
        j = bucket_index[getattr(row, bucket_col)]
        totals[i, j] = row.total
        counts[i, j] = row.n

    observed_n = counts.sum(axis=0)
    observed_mean = np.divide(
        totals.sum(axis=0),
        observed_n,
        out=np.full(len(buckets), np.nan),
        where=observed_n > 0,
    )
    rng = np.random.default_rng(seed)
    boot = np.full((n_boot, len(buckets)), np.nan)
    if n_dates > 0:
        draws = rng.integers(0, n_dates, size=(n_boot, n_dates))
        for b in range(n_boot):
            picked = draws[b]
            boot_n = counts[picked].sum(axis=0)
            boot_total = totals[picked].sum(axis=0)
            boot[b] = np.divide(
                boot_total,
                boot_n,
                out=np.full(len(buckets), np.nan),
                where=boot_n > 0,
            )
    rows = []
    for j, bucket in enumerate(buckets):
        sample = boot[:, j]
        sample = sample[np.isfinite(sample)]
        if sample.size:
            low, high = np.quantile(sample, [0.025, 0.975])
        else:
            low, high = np.nan, np.nan
        rows.append(
            {
                "bucket": int(bucket),
                "n": int(observed_n[j]),
                "n_dates": int((counts[:, j] > 0).sum()),
                "mean": float(observed_mean[j]),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    return pd.DataFrame(rows)


def _bucketed(
    frame: pd.DataFrame,
    signal_col: str,
    n_buckets: int,
    binary: bool,
) -> pd.DataFrame:
    work = frame.loc[frame[signal_col].notna()].copy()
    if binary:
        work["bucket"] = work[signal_col].astype(int)
    else:
        work["bucket"] = assign_date_buckets(work, signal_col, n_buckets=n_buckets)
        work = work.loc[work["bucket"].notna()]
    return work


def signal_bucket_table(
    frame: pd.DataFrame,
    signal_col: str,
    residual_col: str,
    n_buckets: int = N_BUCKETS,
    binary: bool = False,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Bucket means by season, with date-clustered 95% intervals."""
    assert_dev_only(frame)
    pieces = []
    seasons = ["all", *sorted(frame["season_year"].astype(str).unique())]
    for season in seasons:
        slice_ = frame if season == "all" else frame.loc[
            frame["season_year"].astype(str).eq(season)
        ]
        bucketed = _bucketed(slice_, signal_col, n_buckets, binary)
        if bucketed.empty:
            continue
        summary = date_cluster_interval(
            bucketed,
            residual_col=residual_col,
            bucket_col="bucket",
            n_boot=n_boot,
            seed=seed,
        )
        summary.insert(0, "season_year", season)
        summary.insert(1, "signal", signal_col)
        pieces.append(summary)
    if not pieces:
        return pd.DataFrame(
            columns=[
                "season_year",
                "signal",
                "bucket",
                "n",
                "n_dates",
                "mean",
                "ci_low",
                "ci_high",
            ]
        )
    return pd.concat(pieces, ignore_index=True)


def high_minus_low(table: pd.DataFrame) -> pd.DataFrame:
    """Top bucket minus bottom bucket, by season."""
    rows = []
    for (season, signal), group in table.groupby(["season_year", "signal"]):
        ordered = group.sort_values("bucket")
        low = ordered.iloc[0]
        high = ordered.iloc[-1]
        rows.append(
            {
                "season_year": season,
                "signal": signal,
                "low_bucket": int(low["bucket"]),
                "high_bucket": int(high["bucket"]),
                "low_mean": float(low["mean"]),
                "high_mean": float(high["mean"]),
                "gap": float(high["mean"] - low["mean"]),
                "low_n": int(low["n"]),
                "high_n": int(high["n"]),
            }
        )
    return pd.DataFrame(rows)
