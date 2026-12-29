"""Prior-only pbpstats tracking features for the scoring-rate model.

Tracking logs and grouped shot tables are joined on padded game_id and
player_id. Shot rows collapse to one player-game. Requested columns that
are absent from the files stay absent. A tracking_ok flag, if present,
nulls bad values and keeps the row. League averages use earlier dates
only. Holdout seasons stay closed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from points.common.data import DEV_SEASONS
from points.common.rate import RATE_ALL_FEATURES

TRACK_WINDOW = 10
PBPSTATS_DIR = Path("data/pbpstats")
TRACK_GROUP_A: tuple[str, ...] = ()
TRACK_GROUP_B: tuple[str, ...] = ()
TRACK_GROUP_C = (
    "track_touches_tpm_vs_league_10",
    "track_touches_tpm_vs_league_season",
)
TRACK_GROUP_D = (
    "track_rim_share_10",
    "track_rim_share_season",
    "track_three_share_10",
    "track_three_share_season",
)
TRACK_OWN_LAGGED = (*TRACK_GROUP_C, *TRACK_GROUP_D)
TRACK_VALUE_COLUMNS = (
    "track_touches",
    "track_minutes",
    "rim_fga",
    "three_fga",
    "track_fga",
)
REQUESTED_COLUMNS = (
    "shot_quality_avg",
    "assisted",
    "unassisted",
    "tracking_ok",
    "touches",
    "u10_ft_fg2a",
    "fg3a",
)


def tracking_sets() -> dict[str, tuple[str, ...]]:
    """05d all-groups rate list, then each available tracking group, then all."""
    base = RATE_ALL_FEATURES
    return {
        "05d": base,
        "A": (*base, *TRACK_GROUP_A),
        "B": (*base, *TRACK_GROUP_B),
        "C": (*base, *TRACK_GROUP_C),
        "D": (*base, *TRACK_GROUP_D),
        "all": (*base, *TRACK_GROUP_C, *TRACK_GROUP_D),
    }


def inventory_pbpstats(root: Path | None = None) -> pd.DataFrame:
    """List every CSV under the pbpstats folder with row counts and columns."""
    folder = Path(root) if root is not None else PBPSTATS_DIR
    rows = []
    for path in sorted(folder.rglob("*.csv")):
        header = pd.read_csv(path, nrows=0)
        with path.open() as handle:
            n_rows = max(sum(1 for _ in handle) - 1, 0)
        rows.append(
            {
                "file": str(path.relative_to(folder)),
                "rows": n_rows,
                "n_columns": len(header.columns),
                "columns": list(header.columns),
            }
        )
    return pd.DataFrame(rows)


def requested_column_hits(inventory: pd.DataFrame) -> pd.DataFrame:
    """Show which requested tracking names appear in any listed file."""
    hits = []
    for name in REQUESTED_COLUMNS:
        files = [
            row.file
            for row in inventory.itertuples(index=False)
            if any(name == str(column).lower() for column in row.columns)
        ]
        hits.append(
            {
                "requested": name,
                "present": bool(files),
                "files": len(files),
            }
        )
    return pd.DataFrame(hits)


def normalize_game_id(values: pd.Series) -> pd.Series:
    """Pad NBA game ids to the 10-character clean-table form."""
    numeric = pd.to_numeric(values, errors="coerce")
    padded = pd.Series(pd.NA, index=values.index, dtype="string")
    known = numeric.notna()
    padded.loc[known] = (
        numeric.loc[known].astype("int64").astype(str).str.zfill(10)
    )
    return padded


def normalize_player_id(values: pd.Series) -> pd.Series:
    """Coerce player ids to plain int64 when every value is known."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any():
        return numeric.astype("Int64")
    return numeric.astype("int64")


def aggregate_shot_table(shots: pd.DataFrame) -> pd.DataFrame:
    """Collapse grouped shot rows to one row per player-game."""
    needed = ("game_id", "player_id", "u10_ft_fg2a", "o10_ft_fg2a", "fg3a")
    missing = [name for name in needed if name not in shots.columns]
    if missing:
        raise ValueError("shot table missing columns: " + ", ".join(missing))
    work = shots.loc[:, list(needed)].copy()
    work["game_id"] = normalize_game_id(work["game_id"])
    work["player_id"] = normalize_player_id(work["player_id"])
    for column in ("u10_ft_fg2a", "o10_ft_fg2a", "fg3a"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    grouped = work.groupby(["game_id", "player_id"], as_index=False, dropna=False).agg(
        rim_fga=("u10_ft_fg2a", "sum"),
        mid_fga=("o10_ft_fg2a", "sum"),
        three_fga=("fg3a", "sum"),
    )
    grouped["track_fga"] = (
        grouped["rim_fga"] + grouped["mid_fga"] + grouped["three_fga"]
    )
    return grouped.drop(columns=["mid_fga"])


def _prepare_logs(logs: pd.DataFrame) -> pd.DataFrame:
    needed = ("game_id", "player_id", "minutes", "touches")
    missing = [name for name in needed if name not in logs.columns]
    if missing:
        raise ValueError("tracking logs missing columns: " + ", ".join(missing))
    columns = list(needed)
    if "tracking_ok" in logs.columns:
        columns.append("tracking_ok")
    work = logs.loc[:, columns].copy()
    work["game_id"] = normalize_game_id(work["game_id"])
    work["player_id"] = normalize_player_id(work["player_id"])
    work["track_minutes"] = pd.to_numeric(work["minutes"], errors="coerce")
    work["track_touches"] = pd.to_numeric(work["touches"], errors="coerce")
    keep = ["game_id", "player_id", "track_minutes", "track_touches"]
    if "tracking_ok" in work.columns:
        work["tracking_ok"] = pd.to_numeric(work["tracking_ok"], errors="coerce")
        keep.append("tracking_ok")
    return work.loc[:, keep].drop_duplicates(["game_id", "player_id"])


def _null_bad_tracking(frame: pd.DataFrame) -> pd.DataFrame:
    if "tracking_ok" not in frame.columns:
        return frame
    bad = frame["tracking_ok"].fillna(0).ne(1)
    for column in TRACK_VALUE_COLUMNS:
        if column in frame.columns:
            frame.loc[bad, column] = np.nan
    return frame


def join_tracking(
    appearances: pd.DataFrame,
    logs: pd.DataFrame,
    shots: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join tracking logs and aggregated shots. Appearance rows stay."""
    result = appearances.copy()
    result["game_id"] = normalize_game_id(result["game_id"])
    result["player_id"] = normalize_player_id(result["player_id"])
    prepared_logs = _prepare_logs(logs)
    prepared_shots = aggregate_shot_table(shots)
    result = result.merge(prepared_logs, on=["game_id", "player_id"], how="left")
    result = result.merge(prepared_shots, on=["game_id", "player_id"], how="left")
    result = _null_bad_tracking(result)
    if "tracking_ok" in result.columns:
        result = result.drop(columns=["tracking_ok"])
    return result


def match_rate_by_season(joined: pd.DataFrame) -> pd.DataFrame:
    """Share of appearance rows that matched a tracking-log touches value."""
    if "season_year" not in joined.columns or "track_touches" not in joined.columns:
        raise ValueError("match rate needs season_year and track_touches")
    rows = []
    for season, slice_ in joined.groupby(joined["season_year"].astype(str), sort=True):
        matched = int(slice_["track_touches"].notna().sum())
        rows.append(
            {
                "season_year": season,
                "rows": int(len(slice_)),
                "matched": matched,
                "match_rate": matched / len(slice_) if len(slice_) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _season_in_name(name: str, season: str) -> bool:
    return season in name or season.replace("-", "_") in name


def load_tracking_logs(
    root: Path | None = None,
    seasons: tuple[str, ...] = DEV_SEASONS,
) -> pd.DataFrame:
    """Load regular-season tracking logs for the requested seasons."""
    folder = (Path(root) if root is not None else PBPSTATS_DIR) / "nba_tracking"
    pieces = []
    for path in sorted(folder.glob("tracking_game_logs_regular_season_*.csv")):
        if not any(_season_in_name(path.name, season) for season in seasons):
            continue
        pieces.append(pd.read_csv(path))
    if not pieces:
        raise FileNotFoundError(f"no regular-season tracking logs in {folder}")
    return pd.concat(pieces, ignore_index=True)


def load_tracking_shots(
    root: Path | None = None,
    seasons: tuple[str, ...] = DEV_SEASONS,
) -> pd.DataFrame:
    """Load regular-season grouped shot tables for the requested seasons."""
    folder = (Path(root) if root is not None else PBPSTATS_DIR) / "nba_tracking_shots"
    pieces = []
    for path in sorted(folder.glob("pbpstats-tracking-shots-regular-season-*.csv")):
        if not any(_season_in_name(path.name, season) for season in seasons):
            continue
        pieces.append(pd.read_csv(path))
    if not pieces:
        raise FileNotFoundError(f"no regular-season tracking shots in {folder}")
    return pd.concat(pieces, ignore_index=True)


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


def _prior_sum(
    frame: pd.DataFrame,
    column: str,
    by: list[str],
    window: int | None,
) -> pd.Series:
    shifted = frame.groupby(by, sort=False)[column].shift(1)
    grouped = shifted.groupby(_group_keys(frame, by), sort=False)
    if window is None:
        rolled = grouped.expanding(min_periods=1).sum()
    else:
        rolled = grouped.rolling(window, min_periods=1).sum()
    return _drop_group_level(rolled, n_keys=len(by)).reindex(frame.index)


def _league_tpm_so_far(frame: pd.DataFrame) -> pd.Series:
    daily = (
        frame.groupby(["season_year", "game_date"], as_index=False)
        .agg(
            touches=("track_touches", "sum"),
            minutes=("_touch_minutes", "sum"),
        )
        .sort_values(["season_year", "game_date"])
    )
    prior_touches = daily.groupby("season_year", sort=False)["touches"].cumsum()
    prior_minutes = daily.groupby("season_year", sort=False)["minutes"].cumsum()
    daily["league_tpm"] = _safe_div(
        prior_touches - daily["touches"],
        prior_minutes - daily["minutes"],
    )
    merged = frame.merge(
        daily.loc[:, ["season_year", "game_date", "league_tpm"]],
        on=["season_year", "game_date"],
        how="left",
    )
    return merged["league_tpm"].set_axis(frame.index)


def add_tracking_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged touches-versus-league and shot-share features.

    Call this after the tracking join. Tonight's tracking values stay out
    of tonight's features. Rows stay.
    """
    needed = (
        "player_id",
        "game_id",
        "game_date",
        "season_year",
        "minutes",
        "track_touches",
        "rim_fga",
        "three_fga",
        "track_fga",
    )
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        raise ValueError("tracking features missing columns: " + ", ".join(missing))
    result = frame.copy()
    result["game_date"] = pd.to_datetime(result["game_date"])
    result["season_year"] = result["season_year"].astype(str)
    result["player_id"] = normalize_player_id(result["player_id"])
    result["game_id"] = normalize_game_id(result["game_id"])
    for column in ("minutes", "track_touches", "rim_fga", "three_fga", "track_fga"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["_touch_minutes"] = result["minutes"].where(result["track_touches"].notna())
    result["_shot_rim"] = result["rim_fga"].where(result["track_fga"].notna())
    result["_shot_three"] = result["three_fga"].where(result["track_fga"].notna())
    result["_shot_fga"] = result["track_fga"]
    result = result.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    result["league_tpm_so_far"] = _league_tpm_so_far(result)
    player = ["player_id"]
    season = ["player_id", "season_year"]
    touches_10 = _prior_sum(result, "track_touches", player, TRACK_WINDOW)
    minutes_10 = _prior_sum(result, "_touch_minutes", player, TRACK_WINDOW)
    touches_season = _prior_sum(result, "track_touches", season, None)
    minutes_season = _prior_sum(result, "_touch_minutes", season, None)
    result["track_touches_tpm_vs_league_10"] = _safe_div(
        _safe_div(touches_10, minutes_10),
        result["league_tpm_so_far"],
    )
    result["track_touches_tpm_vs_league_season"] = _safe_div(
        _safe_div(touches_season, minutes_season),
        result["league_tpm_so_far"],
    )
    result["track_rim_share_10"] = _safe_div(
        _prior_sum(result, "_shot_rim", player, TRACK_WINDOW),
        _prior_sum(result, "_shot_fga", player, TRACK_WINDOW),
    )
    result["track_rim_share_season"] = _safe_div(
        _prior_sum(result, "_shot_rim", season, None),
        _prior_sum(result, "_shot_fga", season, None),
    )
    result["track_three_share_10"] = _safe_div(
        _prior_sum(result, "_shot_three", player, TRACK_WINDOW),
        _prior_sum(result, "_shot_fga", player, TRACK_WINDOW),
    )
    result["track_three_share_season"] = _safe_div(
        _prior_sum(result, "_shot_three", season, None),
        _prior_sum(result, "_shot_fga", season, None),
    )
    return result.drop(
        columns=[
            "_touch_minutes",
            "_shot_rim",
            "_shot_three",
            "_shot_fga",
        ]
    ).sort_values(
        ["game_date", "game_id", "player_id"]
    ).reset_index(drop=True)
