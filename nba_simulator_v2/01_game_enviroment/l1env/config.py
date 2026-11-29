"""Paths and model parameters for Layer 1. Every tunable lives here."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"could not find repo root from {start}")


REPO_ROOT = _repo_root(Path(__file__).resolve())


def configure_runtime_env() -> None:
    """Point PyTensor/Matplotlib caches at writable package-local dirs.

    Call before importing pymc. Existing environment values win.
    """
    cache = PACKAGE_ROOT / "artifacts"
    os.environ.setdefault("PYTENSOR_FLAGS", f"base_compiledir={cache / '.pytensor'}")
    os.environ.setdefault("MPLCONFIGDIR", str(cache / ".mpl"))

# PBP files are named by the calendar year in which the season ends.
PBP_SEASONS: dict[str, str] = {
    "2021-22": "s22",
    "2022-23": "s23",
    "2023-24": "s24",
    "2024-25": "s25",
    "2025-26": "s26",
    "2026-27": "s27",
}
# Box scores go back further; the two pre-PBP seasons only seed rolling features.
BOX_SEASONS: tuple[str, ...] = (
    "2019-20",
    "2020-21",
    *PBP_SEASONS.keys(),
)

REGULATION_PERIODS = 4
PERIOD_SECONDS = 720.0
OT_SECONDS = 300.0


@dataclass(frozen=True)
class Paths:
    pbp_dir: Path = REPO_ROOT / "data" / "PlayByPlay" / "cleaned"
    box_dir: Path = REPO_ROOT / "data" / "silver" / "nba"
    artifacts: Path = PACKAGE_ROOT / "artifacts"
    reports: Path = PACKAGE_ROOT / "reports"

    @property
    def tables(self) -> Path:
        return self.artifacts / "tables"

    @property
    def models(self) -> Path:
        return self.artifacts / "models"

    def pbp_file(self, season: str) -> Path:
        if season not in PBP_SEASONS:
            raise KeyError(f"no cleaned play-by-play season named {season}")
        return self.pbp_dir / f"s{season[-2:]}_pbp_cleaned.parquet"

    def box_file(self, season: str) -> Path:
        return self.box_dir / season / "regular_season" / "player_gamelogs.parquet"


@dataclass(frozen=True)
class ReconstructionConfig:
    # Offensive rebounds reset the shot clock to 14s, so 24s is not an upper
    # bound; beyond 90s a possession is far more likely a missing event.
    max_valid_duration_s: float = 90.0


@dataclass(frozen=True)
class FeatureConfig:
    ewm_halflife_games: float = 10.0
    # Prior-season pace counts as this many games when blending with
    # season-to-date pace early in a season.
    prior_season_weight_games: float = 10.0
    rest_cap_days: int = 4
    league_halflife_days: float = 30.0


@dataclass(frozen=True)
class PaceModelConfig:
    draws: int = 800
    tune: int = 800
    chains: int = 4
    # 0.9 left 1-2% divergent transitions in 2-season folds (sigma_season vs.
    # the league-pace slope); 0.97 removed them.
    target_accept: float = 0.97
    seed: int = 20261115
    features: tuple[str, ...] = (
        "x_team_pace",
        "x_opp_pace",
        "x_home",
        "x_rest_diff",
        "x_b2b",
        "x_opp_b2b",
    )
    use_market_total: bool = False
    season_effects: bool = True
    team_effects: bool = True
    dynamic_team_effects: bool = False
    matchup_effects: bool = False


@dataclass(frozen=True)
class DurationModelConfig:
    seed: int = 20261115
    # Possessions starting with less than this many seconds left in the period
    # are routed to the end-of-period model (see docs). Chosen from data in the
    # censoring diagnostic, not tuned on test seasons.
    end_period_cutoff_s: float = 36.0
    quantiles: tuple[float, ...] = (
        0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95,
    )
    # Shipped duration model. None means "use the pre-declared selection rule"
    # (train_final.select_duration_model); the rule's pick is still recorded.
    selected_model: str | None = "quantile"
    num_boost_round: int = 600
    early_stopping_rounds: int = 50
    lgb_params: dict = field(
        default_factory=lambda: {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 500,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
        }
    )
