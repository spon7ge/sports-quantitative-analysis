"""Windows, rules, and model settings. Declared before any held-out scoring."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
LAYER_ROOT = PACKAGE_DIR.parent


def _repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"could not find repo root from {start}")


REPO_ROOT = _repo_root(Path(__file__).resolve())

SEED = 20261116
MODEL_VERSION = "l3-minutes-gbm-v1"

# Same trio as the rest of Layer 3: select on validation, score test and confirmation once.
VALIDATION_SEASONS = ("2022-23", "2023-24", "2024-25")
TEST_SEASONS = ("2025-26",)
CONFIRMATION_SEASONS = ("2026-27",)
# Box history feeds rolling features; PBP starts in 2021-22, which is the first training season.
BOX_SEASONS = ("2020-21", "2021-22", *VALIDATION_SEASONS, *TEST_SEASONS, *CONFIRMATION_SEASONS)
PBP_SEASONS = ("2021-22", *VALIDATION_SEASONS, *TEST_SEASONS, *CONFIRMATION_SEASONS)
FIRST_TRAIN_SEASON = "2021-22"

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
MAX_MINUTES = 58.0
REST_CAP_DAYS = 10

# Availability (#3). A key teammate averaged at least this many minutes over his
# previous 10 appearances and appeared for the team in one of its previous 10 games.
ROSTER_LOOKBACK_GAMES = 10
KEY_MINUTES = 20.0
WOWY_SHRINK_GAMES = 5.0
PAIR_PRIOR_SECONDS = 600.0
PAIR_HALF_LIFE_GAMES = 40.0

# Coach rotation. Box scores for 2024-25 through 2026-27 (5,492 team-games) have a
# median of 10 players at 5 or more minutes in every pregame-spread band. Declared,
# not fit. The five starters stay. The next five are the highest remaining targets.
COACH_ROTATION_SIZE = 10

# Garbage time (#2): fourth quarter at 20+, or 15+ with five minutes or less left.
# Overtime is never garbage time. Declared, not fit.
GARBAGE_MARGIN = 20
GARBAGE_LATE_MARGIN = 15
GARBAGE_LATE_SECONDS = 300
BLOWOUT_HALF_LIFE_GAMES = 60.0
PULL_PRIOR_MINUTES = 5.0
SPREAD_BIN_EDGES = (0.0, 3.0, 6.0, 9.0, 12.0)
SPREAD_PRIOR_GAMES = 20.0

# Segment cuts for reporting. Fixed before scoring.
HIGH_SPREAD = 10.0

REFIT_EVERY_DAYS = 30
BOOTSTRAP_REPLICATES = 200
LGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "verbosity": -1,
    "n_jobs": 6,
}


def box_file(season: str) -> Path:
    return REPO_ROOT / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet"


def pbp_file(season: str) -> Path:
    return REPO_ROOT / "data" / "PlayByPlay" / "cleaned" / f"s{season[-2:]}_pbp_cleaned.parquet"


def tables_dir() -> Path:
    """Lineup reconstruction written by `python -m src build`."""
    return LAYER_ROOT / "artifacts" / "tables"


def artifacts_dir() -> Path:
    return PACKAGE_DIR / "artifacts"


def reports_dir() -> Path:
    return PACKAGE_DIR / "reports"
