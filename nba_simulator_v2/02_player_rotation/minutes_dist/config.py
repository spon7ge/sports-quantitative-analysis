"""Declared windows, cuts, and model settings. Chosen before test scoring."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
LAYER_ROOT = PACKAGE_DIR.parent
REPO_ROOT = LAYER_ROOT.parents[1]

SEED = 20261115
MODEL_VERSION = "l3-minutes-mixture-v1"

# Layer 3 feature-selection windows, not Layer 2's 2024-25 confirmation split.
VALIDATION_SEASONS = ("2022-23", "2023-24", "2024-25")
TEST_SEASONS = ("2025-26",)
CONFIRMATION_SEASONS = ("2026-27",)
HISTORY_SEASONS = (
    "2019-20",
    "2020-21",
    "2021-22",
    *VALIDATION_SEASONS,
    *TEST_SEASONS,
    *CONFIRMATION_SEASONS,
)

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
MAX_MINUTES = 56.0
LOOKBACK_TEAM_GAMES = 10
REST_CAP_DAYS = 7
# Half of the prior 10-game median, kept inside a role-agnostic band.
SHORT_FRACTION = 0.5
SHORT_FLOOR = 8.0
SHORT_CAP = 16.0
SHORT_DEFAULT = 12.0
# Rotation teammate for the vacated-minutes proxy.
ROTATION_MINUTES = 15.0
# Segment cuts. Fixed, not fit on validation.
HIGH_SPREAD = 10.0
HIGH_ROLL_MINUTES = 24.0

STATIC_CALIBRATION_DATES = 40
ROLLING_CALIBRATION_DATES = 30
REFIT_EVERY_DAYS = 14
# One median fit at 20k rows took ~20s. Seven quantiles stay under a few minutes at 8k.
LINEAR_MAX_ROWS = 8000

LGB_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.06,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "verbosity": -1,
    "n_jobs": 4,
    "force_col_wise": True,
}


def box_file(season: str) -> Path:
    return REPO_ROOT / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet"


def saved_minutes_bundle() -> Path:
    """Completed appearance-conditional quantile bundle from the minutes notebook."""
    return REPO_ROOT / "models" / "saved_models" / "min_nba_model_01.joblib"


def saved_minutes_holdout() -> Path:
    """Walk-forward plus 2026-27 rows written by the completed notebook."""
    return REPO_ROOT / "data" / "oos" / "nba" / "minutes_predictions_2026-10-26.parquet"


def template_predictions() -> Path:
    return LAYER_ROOT / "artifacts" / "backtest" / "players.parquet"


def artifacts_dir() -> Path:
    return PACKAGE_DIR / "artifacts"


def reports_dir() -> Path:
    return PACKAGE_DIR / "reports"


def registry_path() -> Path:
    return PACKAGE_DIR / "feature_registry.yaml"


def prior_league_dates(dates, before, count: int) -> pd.DatetimeIndex:
    """The last `count` distinct dates strictly before `before`."""
    values = pd.to_datetime(pd.Index(dates).unique()).sort_values()
    prior = values[values < pd.Timestamp(before)]
    if len(prior) < count:
        raise ValueError(f"need {count} league dates before {pd.Timestamp(before).date()}, found {len(prior)}")
    return pd.DatetimeIndex(prior[-count:])


def assert_time_order(train_end, calibration_end, test_start) -> None:
    """Training ends before calibration ends, and calibration ends before the scored games."""
    train_end = pd.Timestamp(train_end)
    calibration_end = pd.Timestamp(calibration_end)
    test_start = pd.Timestamp(test_start)
    if not (train_end < calibration_end < test_start):
        raise ValueError(f"time order violated: train_end={train_end.date()} calibration_end={calibration_end.date()} test_start={test_start.date()}")
