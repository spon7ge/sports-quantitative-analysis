"""Layer 3 configuration. Values are declared before held-out scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"could not find repo root from {start}")


REPO_ROOT = _repo_root(Path(__file__).resolve())

REGULATION_PERIODS = 4
REGULATION_PERIOD_CS = 720 * 100
OVERTIME_PERIOD_CS = 300 * 100
SUPPORTED_SEASON_TYPE = "Regular Season"


def period_length_cs(period: int) -> int:
    if period < 1:
        raise ValueError(f"period must be positive, got {period}")
    return REGULATION_PERIOD_CS if period <= REGULATION_PERIODS else OVERTIME_PERIOD_CS


def game_length_cs(n_periods: int) -> int:
    return sum(period_length_cs(period) for period in range(1, n_periods + 1))


@dataclass(frozen=True)
class L3Config:
    model_version: str = "l3-rotation-template-v2"
    donor_window_games: int = 20
    minute_tolerance_seconds: float = 2.0
    long_event_gap_seconds: float = 240.0
    phase_seconds: int = 180
    mean_benchmark_window_games: int = 20
    mean_benchmark_min_appearances: int = 3
    fallback_starter_minutes: float = 30.0
    fallback_bench_minutes: float = 15.0
    pbp_seasons: tuple[str, ...] = ("2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27")
    validation_seasons: tuple[str, ...] = ("2022-23", "2023-24", "2024-25")
    test_seasons: tuple[str, ...] = ("2025-26",)
    partial_season: str = "2026-27"
    bootstrap_replicates: int = 200
    bootstrap_seed: int = 20261115
    blowout_margin: int = 20
    blowout_minutes_left: int = 6
    blowout_core_players: int = 8

    def pbp_file(self, season: str) -> Path:
        suffix = season[-2:]
        return REPO_ROOT / "data" / "PlayByPlay" / "cleaned" / f"s{suffix}_pbp_cleaned.parquet"

    def raw_pbp_file(self, season: str) -> Path:
        return REPO_ROOT / "data" / "PlayByPlay" / "raw" / f"s{season[-2:]}_pbp.parquet"

    def box_file(self, season: str) -> Path:
        return REPO_ROOT / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet"

    @property
    def lineup_feed_dir(self) -> Path:
        return REPO_ROOT / "data" / "props" / "rotowire_nba_lineup"

    @property
    def artifacts(self) -> Path:
        return PACKAGE_ROOT / "artifacts"

    @property
    def tables(self) -> Path:
        return self.artifacts / "tables"

    @property
    def reports(self) -> Path:
        return PACKAGE_ROOT / "reports"


def load_config(path: Path | None = None) -> L3Config:
    source = path or (PACKAGE_ROOT / "config.yaml")
    if not source.exists():
        raise FileNotFoundError(f"missing Layer 3 config: {source}")
    raw = yaml.safe_load(source.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{source} must be a mapping")
    known = set(L3Config.__dataclass_fields__)
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    for key in ("pbp_seasons", "validation_seasons", "test_seasons"):
        if key in raw:
            raw[key] = tuple(raw[key])
    return L3Config(**raw)
