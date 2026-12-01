"""Public market-target record and the errors callers have to handle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

LINE_SOURCES = ("pinnacle", "rotowire", "proxy_line")


class NoSnapshotError(LookupError):
    """No Pinnacle snapshot has snapshot_ts at or before the decision time."""


class MissingPriceError(ValueError):
    """A two-way market is missing one side's American price."""


@dataclass(frozen=True)
class MarketTargets:
    game_id: str
    decision_ts: datetime
    snapshot_ts: datetime
    line_source: str
    spread_home: float
    total_line: float
    mean_margin_home: float
    mean_total: float
    p_home_cover: float
    p_away_cover: float
    p_over: float
    p_under: float
    devig_method: str
    margin_sd: float
    total_sd: float
    margin_shifted: bool
    total_shifted: bool

    def __post_init__(self) -> None:
        if self.line_source not in LINE_SOURCES:
            raise ValueError(
                "line_source must be pinnacle, rotowire, or proxy_line"
            )
        _require_aware(self.decision_ts, "decision_ts")
        _require_aware(self.snapshot_ts, "snapshot_ts")
        if self.margin_sd <= 0 or self.total_sd <= 0:
            raise ValueError("margin_sd and total_sd must be positive")
        _require_probability(self.p_home_cover, "p_home_cover")
        _require_probability(self.p_away_cover, "p_away_cover")
        _require_probability(self.p_over, "p_over")
        _require_probability(self.p_under, "p_under")
        if not math.isclose(self.p_home_cover + self.p_away_cover, 1.0, abs_tol=1e-9):
            raise ValueError("cover probabilities must sum to 1")
        if not math.isclose(self.p_over + self.p_under, 1.0, abs_tol=1e-9):
            raise ValueError("total probabilities must sum to 1")
        if self.margin_shifted != (self.p_home_cover != 0.5):
            raise ValueError("margin_shifted does not match p_home_cover")
        if self.total_shifted != (self.p_over != 0.5):
            raise ValueError("total_shifted does not match p_over")
        for name in ("spread_home", "total_line", "mean_margin_home", "mean_total"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")


def _require_aware(value: datetime, name: str) -> None:
    if not isinstance(value, datetime):
        raise ValueError(f"{name} must be timezone-aware")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _require_probability(value: float, name: str) -> None:
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1")
