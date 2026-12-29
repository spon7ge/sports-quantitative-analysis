"""Prior-only pbpstats player-game features for the scoring-rate model.

Player-game rows join on padded game_id and player_id. Shot quality is
weighted by field-goal attempts. Assisted and unassisted rates and
shares use summed totals over earlier games. Blank shot quality stays
missing. Holdout seasons stay closed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from points.common.rate import RATE_ALL_FEATURES

PBP_WINDOW = 10
PBP_PLAYER_PARQUET = Path("data/pbpstats/player_games/pbpstats_player_game.parquet")
PBP_GROUP_A = (
    "pbp_shot_quality_10",
    "pbp_shot_quality_season",
)
PBP_GROUP_B = (
    "pbp_assisted_pts_per_min_10",
    "pbp_assisted_pts_per_min_season",
    "pbp_unassisted_pts_per_min_10",
    "pbp_unassisted_pts_per_min_season",
)
PBP_GROUP_C = (
    "pbp_unassisted_share_10",
    "pbp_unassisted_share_season",
)
PBP_OWN_LAGGED = (*PBP_GROUP_A, *PBP_GROUP_B, *PBP_GROUP_C)
PBP_VALUE_COLUMNS = (
    "pbp_minutes",
    "pbp_fga",
    "shot_quality_avg",
    "pts_assisted",
    "pts_unassisted",
)
PBP_SOURCE_COLUMNS = (
    "season",
    "game_id",
    "player_id",
    "minutes",
    "fg2_a",
    "fg3_a",
    "shot_quality_avg",
    "pts_assisted2s",
    "pts_assisted3s",
    "pts_unassisted2s",
    "pts_unassisted3s",
)


def pbp_player_sets() -> dict[str, tuple[str, ...]]:
    """05d all-groups rate list, then each pbp group, then all."""
    base = RATE_ALL_FEATURES
    return {
        "05d": base,
        "A": (*base, *PBP_GROUP_A),
        "B": (*base, *PBP_GROUP_B),
        "C": (*base, *PBP_GROUP_C),
        "all": (*base, *PBP_OWN_LAGGED),
    }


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


def _is_integer_dtype(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        return False
    return bool((numeric == numeric.round()).all())


def id_format_report(appearances: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """Record game_id and player_id formats on the clean table and pbp file."""
    rows = []
    for source, frame, season_col in (
        ("clean", appearances, "season_year"),
        ("pbp", pbp, "season"),
    ):
        game_ids = frame["game_id"]
        player_ids = frame["player_id"]
        sample = str(game_ids.iloc[0]) if len(frame) else ""
        rows.append(
            {
                "source": source,
                "rows": int(len(frame)),
                "game_id_dtype": str(game_ids.dtype),
                "game_id_sample": sample,
                "game_id_width": int(game_ids.astype(str).str.len().median())
                if len(frame)
                else 0,
                "player_id_dtype": str(player_ids.dtype),
                "player_id_integer": int(_is_integer_dtype(player_ids)),
                "season_column": season_col,
            }
        )
    return pd.DataFrame(rows)


def duplicate_player_games_by_season(pbp: pd.DataFrame) -> pd.DataFrame:
    """Count extra copies of the same player-game in each season."""
    if "season" not in pbp.columns:
        raise ValueError("duplicate report needs season")
    work = pbp.copy()
    work["game_id"] = normalize_game_id(work["game_id"])
    work["player_id"] = normalize_player_id(work["player_id"])
    rows = []
    for season, slice_ in work.groupby(work["season"].astype(str), sort=True):
        rows.append(
            {
                "season": season,
                "rows": int(len(slice_)),
                "unique_player_games": int(
                    slice_.drop_duplicates(["game_id", "player_id"]).shape[0]
                ),
                "duplicates": int(slice_.duplicated(["game_id", "player_id"]).sum()),
            }
        )
    return pd.DataFrame(rows)


def prepare_pbp_player_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """Keep join keys and the requested pbp values. Blank shot quality stays missing."""
    missing = [name for name in PBP_SOURCE_COLUMNS if name not in pbp.columns]
    if missing:
        raise ValueError("pbp player games missing columns: " + ", ".join(missing))
    work = pbp.loc[:, list(PBP_SOURCE_COLUMNS)].copy()
    work["game_id"] = normalize_game_id(work["game_id"])
    work["player_id"] = normalize_player_id(work["player_id"])
    work["season"] = work["season"].astype(str)
    for column in (
        "minutes",
        "fg2_a",
        "fg3_a",
        "pts_assisted2s",
        "pts_assisted3s",
        "pts_unassisted2s",
        "pts_unassisted3s",
    ):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    quality = work["shot_quality_avg"].replace("", pd.NA)
    work["shot_quality_avg"] = pd.to_numeric(quality, errors="coerce")
    work["pbp_minutes"] = work["minutes"]
    work["pbp_fga"] = work["fg2_a"] + work["fg3_a"]
    work["pts_assisted"] = work["pts_assisted2s"] + work["pts_assisted3s"]
    work["pts_unassisted"] = work["pts_unassisted2s"] + work["pts_unassisted3s"]
    keep = ["season", "game_id", "player_id", *PBP_VALUE_COLUMNS]
    return work.loc[:, keep].drop_duplicates(["game_id", "player_id"])


def load_pbp_player_games(root: Path | None = None) -> pd.DataFrame:
    """Load the pbpstats player-game parquet."""
    path = (Path(root) if root is not None else Path(".")) / PBP_PLAYER_PARQUET
    if not path.is_file():
        raise FileNotFoundError(f"missing pbp player-game table: {path}")
    return pd.read_parquet(path)


def join_pbp_player_games(
    appearances: pd.DataFrame,
    pbp: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join pbp player-game values. Appearance rows stay."""
    result = appearances.copy()
    result["game_id"] = normalize_game_id(result["game_id"])
    result["player_id"] = normalize_player_id(result["player_id"])
    prepared = prepare_pbp_player_games(pbp)
    joined = result.merge(
        prepared.drop(columns=["season"]),
        on=["game_id", "player_id"],
        how="left",
    )
    return joined


def match_rate_by_season(joined: pd.DataFrame) -> pd.DataFrame:
    """Share of appearance rows that matched a pbp player-game."""
    if "season_year" not in joined.columns or "pts_assisted" not in joined.columns:
        raise ValueError("match rate needs season_year and pts_assisted")
    rows = []
    for season, slice_ in joined.groupby(joined["season_year"].astype(str), sort=True):
        matched = int(slice_["pts_assisted"].notna().sum())
        rows.append(
            {
                "season_year": season,
                "rows": int(len(slice_)),
                "matched": matched,
                "match_rate": matched / len(slice_) if len(slice_) else np.nan,
            }
        )
    return pd.DataFrame(rows)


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


def add_pbp_player_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged shot-quality, assisted/unassisted rate, and share features.

    Call this after the pbp join. Tonight's pbp values stay out of
    tonight's features. Rows stay.
    """
    needed = (
        "player_id",
        "game_id",
        "game_date",
        "season_year",
        "minutes",
        "pbp_minutes",
        "pbp_fga",
        "shot_quality_avg",
        "pts_assisted",
        "pts_unassisted",
    )
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        raise ValueError("pbp player features missing columns: " + ", ".join(missing))
    result = frame.copy()
    result["game_date"] = pd.to_datetime(result["game_date"])
    result["season_year"] = result["season_year"].astype(str)
    result["player_id"] = normalize_player_id(result["player_id"])
    result["game_id"] = normalize_game_id(result["game_id"])
    for column in (
        "minutes",
        "pbp_minutes",
        "pbp_fga",
        "shot_quality_avg",
        "pts_assisted",
        "pts_unassisted",
    ):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    quality_known = result["shot_quality_avg"].notna()
    result["_sq_weight"] = result["pbp_fga"].where(quality_known)
    result["_sq_mass"] = result["shot_quality_avg"] * result["_sq_weight"]
    matched = result["pts_assisted"].notna() & result["pts_unassisted"].notna()
    result["_pbp_minutes"] = result["minutes"].where(matched)
    result["_assisted"] = result["pts_assisted"].where(matched)
    result["_unassisted"] = result["pts_unassisted"].where(matched)
    result = result.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    player = ["player_id"]
    season = ["player_id", "season_year"]
    result["pbp_shot_quality_10"] = _safe_div(
        _prior_sum(result, "_sq_mass", player, PBP_WINDOW),
        _prior_sum(result, "_sq_weight", player, PBP_WINDOW),
    )
    result["pbp_shot_quality_season"] = _safe_div(
        _prior_sum(result, "_sq_mass", season, None),
        _prior_sum(result, "_sq_weight", season, None),
    )
    minutes_10 = _prior_sum(result, "_pbp_minutes", player, PBP_WINDOW)
    minutes_season = _prior_sum(result, "_pbp_minutes", season, None)
    result["pbp_assisted_pts_per_min_10"] = _safe_div(
        _prior_sum(result, "_assisted", player, PBP_WINDOW),
        minutes_10,
    )
    result["pbp_assisted_pts_per_min_season"] = _safe_div(
        _prior_sum(result, "_assisted", season, None),
        minutes_season,
    )
    result["pbp_unassisted_pts_per_min_10"] = _safe_div(
        _prior_sum(result, "_unassisted", player, PBP_WINDOW),
        minutes_10,
    )
    result["pbp_unassisted_pts_per_min_season"] = _safe_div(
        _prior_sum(result, "_unassisted", season, None),
        minutes_season,
    )
    assisted_10 = _prior_sum(result, "_assisted", player, PBP_WINDOW)
    unassisted_10 = _prior_sum(result, "_unassisted", player, PBP_WINDOW)
    assisted_season = _prior_sum(result, "_assisted", season, None)
    unassisted_season = _prior_sum(result, "_unassisted", season, None)
    result["pbp_unassisted_share_10"] = _safe_div(
        unassisted_10,
        assisted_10 + unassisted_10,
    )
    result["pbp_unassisted_share_season"] = _safe_div(
        unassisted_season,
        assisted_season + unassisted_season,
    )
    return result.drop(
        columns=[
            "_sq_weight",
            "_sq_mass",
            "_pbp_minutes",
            "_assisted",
            "_unassisted",
        ]
    ).sort_values(
        ["game_date", "game_id", "player_id"]
    ).reset_index(drop=True)
