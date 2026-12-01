"""Declared knobs for the joint pregame simulator.

Foul rates, intentional-foul windows, shock priors, and the tiny chance
model are defaults. They are not fit on a season. ``fit_foul_per_chance``
exists so a caller can estimate a rate from a table they already built; the
unit test feeds it a synthetic table only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Stage 1 clock: one second is 100 centiseconds. Regulation is 4 x 72000 cs.
CS_PER_SECOND = 100
CS_PER_MINUTE = 60 * CS_PER_SECOND

HOME_TEAM_ID = 1
AWAY_TEAM_ID = 2

DRAW_COLUMNS: tuple[str, ...] = (
    "game_id",
    "draw_id",
    "player_id",
    "team_id",
    "PTS",
    "FGM",
    "FGA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
    "MIN",
)


def _finite(name: str, value: float) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _unit_interval(name: str, value: float, *, allow_zero: bool) -> None:
    number = _finite(name, value)
    if allow_zero:
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return
    if not 0.0 < number < 1.0:
        raise ValueError(f"{name} must be in (0, 1)")


@dataclass(frozen=True)
class LiveSimConfig:
    """Defaults for one live game. Calibration may return new shock scales.

    It must not assign them back onto this dataclass. The priors
    ``margin_sd`` and ``total_sd`` are printed and used as calibration
    targets. They are not estimated from NBA games.
    """

    margin_sd: float = 12.5
    total_sd: float = 18.0
    home_shock_scale: float = 1.0
    away_shock_scale: float = 1.0
    pilot_draws: int = 1000
    full_draws_live: int = 10000
    full_draws_backtest: int = 2000
    include_overtime: bool = True
    foul_per_chance: float = 0.08
    intentional_foul_margin: float = 5.0
    intentional_foul_seconds: float = 120.0
    intentional_foul_period: int = 4
    blowout_margin: float = 20.0
    blowout_late_margin: float = 15.0
    blowout_late_seconds: float = 300.0
    foul_trouble_pf: int = 5
    foul_trouble_early_pf: int = 4
    foul_trouble_early_periods: tuple[int, ...] = (1, 2, 3)
    max_chances_per_possession: int = 8
    max_overtimes: int = 4
    # Tiny chance model. Declared, not fit. Logit shocks move make_prob up
    # and turnover_prob down. Shooting fouls are a share of personal-foul
    # events and become a two-shot trip at ft_make_prob.
    shooting_foul_share: float = 0.45
    ft_make_prob: float = 0.78
    make_prob: float = 0.48
    turnover_prob: float = 0.14
    three_rate: float = 0.38
    block_given_miss: float = 0.06
    steal_given_turnover: float = 0.50
    oreb_given_miss: float = 0.27
    assist_given_make: float = 0.55
    possessions_per_team_mean: float = 100.0
    period_seconds: float = 720.0
    n_periods: int = 4
    overtime_seconds: float = 300.0
    # Short search on the tiny model. Not 10_000 draws, and not a season fit.
    calibration_draws: int = 300
    calibration_steps: int = 2

    def __post_init__(self) -> None:
        periods = tuple(int(period) for period in self.foul_trouble_early_periods)
        object.__setattr__(self, "foul_trouble_early_periods", periods)
        self._validate(periods)

    def _validate(self, periods: tuple[int, ...]) -> None:
        if self.margin_sd <= 0 or self.total_sd <= 0:
            raise ValueError("prior standard deviations must be positive")
        if self.home_shock_scale <= 0 or self.away_shock_scale <= 0:
            raise ValueError("shock scales must be positive")
        for name in ("pilot_draws", "full_draws_live", "full_draws_backtest"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.include_overtime, bool):
            raise TypeError("include_overtime must be bool")
        _unit_interval("foul_per_chance", self.foul_per_chance, allow_zero=True)
        _unit_interval("shooting_foul_share", self.shooting_foul_share, allow_zero=True)
        _unit_interval("ft_make_prob", self.ft_make_prob, allow_zero=False)
        _unit_interval("make_prob", self.make_prob, allow_zero=False)
        _unit_interval("turnover_prob", self.turnover_prob, allow_zero=False)
        for name in (
            "three_rate",
            "block_given_miss",
            "steal_given_turnover",
            "oreb_given_miss",
            "assist_given_make",
        ):
            _unit_interval(name, getattr(self, name), allow_zero=True)
        if min(self.intentional_foul_margin, self.intentional_foul_seconds) < 0:
            raise ValueError("intentional-foul window must be nonnegative")
        if self.intentional_foul_period < 1:
            raise ValueError("intentional_foul_period must be positive")
        if min(self.blowout_margin, self.blowout_late_margin, self.blowout_late_seconds) < 0:
            raise ValueError("blowout thresholds must be nonnegative")
        if self.foul_trouble_pf < 1 or self.foul_trouble_early_pf < 1:
            raise ValueError("foul thresholds must be positive")
        if any(period < 1 for period in periods):
            raise ValueError("foul-trouble periods must be positive")
        if self.max_chances_per_possession < 1:
            raise ValueError("max_chances_per_possession must be positive")
        if self.max_overtimes < 0:
            raise ValueError("max_overtimes must be nonnegative")
        if self.possessions_per_team_mean <= 0:
            raise ValueError("possessions_per_team_mean must be positive")
        if self.n_periods != 4 or self.period_seconds != 720:
            raise ValueError("regulation is 4 periods of 720 seconds")
        if self.overtime_seconds != 300:
            raise ValueError("an overtime period is 300 seconds")
        if self.calibration_draws < 2 or self.calibration_steps < 1:
            raise ValueError("calibration needs at least two draws and one step")


def fit_foul_per_chance(table: pd.DataFrame, column: str = "foul") -> float:
    """Mean of a 0/1 foul column.

    The live loop keeps the declared ``foul_per_chance`` unless a caller
    passes a different config. This function does not open season files.
    """

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a DataFrame")
    if column not in table.columns:
        raise ValueError(f"missing column {column}")
    values = table[column].to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError("foul table is empty")
    if not np.isfinite(values).all():
        raise ValueError("foul flags must be finite")
    return float(values.mean())
