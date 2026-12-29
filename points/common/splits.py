"""Expanding walk-forward folds for the points models.

Splits follow game date. Rows are never shuffled. Holdout seasons
stay closed. The label is one game, so there is no purge gap.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from points.common.data import DEV_SEASONS, HOLDOUT_SEASONS, assert_dev_only
from points.common.features import (
    MODEL_FEATURES,
    add_lagged_features,
    apply_minute_universe,
    assert_model_features,
)

TEST_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
TRAIN_START_SEASON = "2018-19"
FOLD_COLUMNS = (
    "fold_id",
    "split",
    "season_year",
    "game_date",
    "game_id",
    "player_id",
    "team_id",
)


def expanding_folds(
    test_seasons: tuple[str, ...] = TEST_SEASONS,
    development: tuple[str, ...] = DEV_SEASONS,
) -> list[dict[str, object]]:
    """One expanding fold per test season, trained on earlier development years."""
    folds = []
    for test_season in test_seasons:
        if test_season not in development:
            raise ValueError(f"test season is not a development season: {test_season}")
        train = tuple(
            season for season in development if season < test_season
        )
        if not train or train[0] != TRAIN_START_SEASON:
            raise ValueError(f"fold {test_season} does not start at 2018-19")
        folds.append(
            {
                "fold_id": test_season,
                "train_seasons": train,
                "test_season": test_season,
            }
        )
    return folds


def modeling_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Universe rows with every locked lagged feature present."""
    assert_dev_only(frame)
    assert_model_features(MODEL_FEATURES)
    featured = add_lagged_features(frame)
    ready = apply_minute_universe(featured)
    complete = ready.dropna(subset=list(MODEL_FEATURES)).copy()
    return complete.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def fold_assignments(frame: pd.DataFrame) -> pd.DataFrame:
    """Long fold table: each modeling row is train or test in each fold."""
    assert_dev_only(frame)
    seasons = frame["season_year"].astype(str)
    pieces = []
    for fold in expanding_folds():
        train_seasons = set(fold["train_seasons"])
        test_season = str(fold["test_season"])
        in_fold = frame.loc[seasons.isin(train_seasons | {test_season})].copy()
        in_fold["fold_id"] = test_season
        in_fold["split"] = "train"
        in_fold.loc[in_fold["season_year"].astype(str).eq(test_season), "split"] = (
            "test"
        )
        pieces.append(in_fold)
    assigned = pd.concat(pieces, ignore_index=True)
    return assigned.sort_values(
        ["fold_id", "game_date", "game_id", "player_id"]
    ).reset_index(drop=True)


def fold_summary(assigned: pd.DataFrame) -> pd.DataFrame:
    """Row, player, and date counts for each fold and split."""
    rows = []
    folds = {fold["fold_id"]: fold for fold in expanding_folds()}
    for (fold_id, split), group in assigned.groupby(["fold_id", "split"], sort=True):
        fold = folds[str(fold_id)]
        rows.append(
            {
                "fold_id": fold_id,
                "split": split,
                "train_seasons": ",".join(fold["train_seasons"]),
                "test_season": fold["test_season"],
                "rows": int(len(group)),
                "players": int(group["player_id"].nunique()),
                "dates": int(group["game_date"].nunique()),
                "start": group["game_date"].min(),
                "end": group["game_date"].max(),
            }
        )
    return pd.DataFrame(rows)


def assert_train_before_test(fold_frame: pd.DataFrame) -> None:
    """Refuse a fold whose training dates reach the test window."""
    train = fold_frame.loc[fold_frame["split"].eq("train"), "game_date"]
    test = fold_frame.loc[fold_frame["split"].eq("test"), "game_date"]
    if train.empty or test.empty:
        raise ValueError("fold is missing train or test rows")
    if train.max() >= test.min():
        raise ValueError("training dates overlap or follow test dates")
    holdout = set(fold_frame["season_year"].astype(str)) & set(HOLDOUT_SEASONS)
    if holdout:
        raise ValueError("holdout seasons cannot enter a development fold")


def assert_features_ignore_same_game(frame: pd.DataFrame) -> None:
    """Changing one game's box score must not change that game or earlier features."""
    featured = add_lagged_features(frame)
    target_date = featured["game_date"].max()
    last_day = featured.loc[featured["game_date"].eq(target_date)]
    if last_day.empty:
        raise ValueError("leakage check could not find the target row")
    target_player = last_day["player_id"].iloc[0]
    target = featured["game_date"].eq(target_date) & featured["player_id"].eq(
        target_player
    )
    mutated = frame.copy()
    mutated["game_date"] = pd.to_datetime(mutated["game_date"])
    mutate_mask = mutated["game_date"].eq(target_date) & mutated["player_id"].eq(
        target_player
    )
    mutated.loc[
        mutate_mask,
        ["pts", "minutes", "fga", "fg3_a", "fta", "usg_pct", "opp_pts", "team_pace"],
    ] = [40, 36.0, 30, 12, 10, 0.45, 140, 110.0]
    mutated_features = add_lagged_features(mutated)
    earlier_or_same = featured["game_date"].le(target_date)
    left = featured.loc[earlier_or_same, list(MODEL_FEATURES)].reset_index(drop=True)
    right = mutated_features.loc[earlier_or_same, list(MODEL_FEATURES)].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(left, right)
    if not bool(target.any()):
        raise ValueError("leakage check could not find the target row")


def missing_feature_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Count universe rows missing each locked feature, before the drop rule."""
    assert_dev_only(frame)
    featured = add_lagged_features(frame)
    universe = apply_minute_universe(featured)
    rows = []
    for column in MODEL_FEATURES:
        missing = universe[column].isna()
        rows.append(
            {
                "feature": column,
                "universe_rows": int(len(universe)),
                "missing": int(missing.sum()),
                "missing_share": float(missing.mean()) if len(universe) else 0.0,
                "early_season_missing": int(
                    (missing & universe["season_prior_games"].lt(1)).sum()
                ),
            }
        )
    complete = universe.dropna(subset=list(MODEL_FEATURES))
    rows.append(
        {
            "feature": "any_locked_feature",
            "universe_rows": int(len(universe)),
            "missing": int(len(universe) - len(complete)),
            "missing_share": float(1 - len(complete) / len(universe))
            if len(universe)
            else 0.0,
            "early_season_missing": int(
                universe["season_prior_games"].lt(1).sum()
            ),
        }
    )
    return pd.DataFrame(rows)


def save_fold_assignments(assigned: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = [column for column in FOLD_COLUMNS if column in assigned.columns]
    assigned.loc[:, keep].to_csv(path, index=False)
    return path
