"""Layer 3 configuration. Every tunable lives here.

Shrinkage strengths are pseudo-counts in the unit named by each field. They
are training choices fixed before the backtest, not knobs tuned on it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
L1_ROOT = PACKAGE_ROOT.parent / "01_game_enviroment"

# Cleaned PBP files are named by the calendar year in which the season ends.
PBP_SEASONS: dict[str, str] = {"2025-26": "s26", "2026-27": "s27"}

ZONES: tuple[str, ...] = ("rim", "paint", "mid", "corner3", "above3")
THREE_ZONES = frozenset({3, 4})
SHOT_AREA_ZONE: dict[str, int] = {
    "Restricted Area": 0,
    "Paint(Non-RA)": 1,
    "mid-range center": 2,
    "left wing mid-range": 2,
    "right wing mid-range": 2,
    "mid-range left": 2,
    "mid-range right": 2,
    "left corner 3": 3,
    "right corner 3": 3,
    "center 3": 4,
    "left wing 3": 4,
    "right wing 3": 4,
}

# Terminal action of one chance (one shot, trip, or turnover).
TERMINALS: tuple[str, ...] = ("fga", "ft_trip", "tov")

STATS: tuple[str, ...] = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "oreb", "dreb", "reb", "ast", "tov", "stl", "blk",
)
STAT_INDEX: dict[str, int] = {name: i for i, name in enumerate(STATS)}

REGULATION_PERIODS = 4


def ensure_l1_importable() -> None:
    """Layer 1 owns the possession definition; import it rather than copy it."""
    if str(L1_ROOT) not in sys.path:
        sys.path.insert(0, str(L1_ROOT))


@dataclass(frozen=True)
class GameStateBins:
    """Margin is the offense's absolute lead at possession start."""

    close_max: int = 5
    blowout_min: int = 11
    late_period: int = REGULATION_PERIODS

    @property
    def n_states(self) -> int:
        return 6

    def labels(self) -> list[str]:
        return [f"{m}_{p}" for m in ("close", "mid", "blowout") for p in ("q1to3", "q4ot")]


@dataclass(frozen=True)
class Shrinkage:
    usage_player: float = 100.0  # chances on floor, toward league usage
    usage_state: float = 300.0  # chances on floor, toward the player's pooled rate
    usage_lineup: float = 60.0  # lineup chances, toward rate-implied shares
    assisted: float = 30.0  # FGM, toward the league assisted share
    assisted_state: float = 60.0
    pass_source: float = 8.0  # shared assisted makes, toward the passer's overall credit rate
    pass_credit: float = 40.0  # teammates' assisted makes on floor, toward the league rate (~1/4)
    terminal: float = 150.0  # chances as actor
    terminal_state: float = 300.0
    zone: float = 40.0  # FGA
    fg_zone: float = 40.0  # FGA in zone
    and1: float = 150.0  # FGM
    trip: float = 40.0  # FT trips
    ft_pct: float = 30.0  # FTA
    stolen: float = 60.0  # turnovers
    defense_rate: float = 400.0  # opponent chances on floor
    rebound: float = 150.0  # live misses on floor


@dataclass(frozen=True)
class L3Config:
    model_version: str = "l3-usage-two-step-v1"
    seasons: tuple[str, ...] = ("2025-26", "2026-27")
    validation_start: str = "2026-10-31"  # diagnostics only: fit before, validate up to backtest_start
    backtest_start: str = "2026-11-10"  # held-out test window starts here
    backtest_games: int = 50
    backtest_sims: int = 10_000
    seed: int = 20261126
    max_chances: int = 8
    bins: GameStateBins = field(default_factory=GameStateBins)
    shrink: Shrinkage = field(default_factory=Shrinkage)
    pbp_dir: Path = REPO_ROOT / "data" / "PlayByPlay" / "cleaned"
    box_dir: Path = REPO_ROOT / "data" / "silver" / "nba"
    artifacts: Path = PACKAGE_ROOT / "artifacts"
    reports: Path = PACKAGE_ROOT / "reports"

    def pbp_file(self, season: str) -> Path:
        return self.pbp_dir / f"{PBP_SEASONS[season]}_pbp_cleaned.parquet"

    def box_file(self, season: str) -> Path:
        return self.box_dir / season / "regular_season" / "player_gamelogs.parquet"
