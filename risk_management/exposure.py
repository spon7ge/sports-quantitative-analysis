"""Stake exposure by player, team, game, and factor, checked against limits."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field

import pandas as pd

from ._validation import (
    finite_number,
    float_column,
    label_column,
    positions_frame,
    unique_labels,
)

type FactorLimits = Mapping[Hashable, tuple[float | None, float | None]]

_BREACH_COLUMNS = ["scope", "name", "value", "lower", "upper"]
# Summed stake fractions carry roundoff, so a book sized exactly at a cap
# would otherwise be flagged.
_TOL = 1e-9


@dataclass(frozen=True)
class ExposureReport:
    """Every value is open stake as a fraction of the full bankroll."""

    total: float
    player: pd.Series
    team: pd.Series
    game: pd.Series
    factor: pd.Series


@dataclass(frozen=True)
class RiskLimits:
    """Upper bounds as bankroll fractions; ``None`` disables a check."""

    max_total: float | None = None
    max_player: float | None = None
    max_team: float | None = None
    max_game: float | None = None
    factor_limits: FactorLimits = field(default_factory=dict)
    max_drawdown: float | None = None


def measure_exposure(
    positions: pd.DataFrame,
    *,
    bankroll: float,
    factor_exposures: pd.DataFrame | None = None,
) -> ExposureReport:
    """Aggregate open stakes indexed by position ID.

    ``positions`` needs ``stake`` (bankroll currency), ``team``, and ``game``.
    An optional ``player`` column groups player props; leave it missing on
    team markets. ``factor_exposures`` has one row per position and one column
    per factor, with signed loadings per unit staked.
    """
    positions_frame(positions, ["stake", "team", "game"])
    bankroll = finite_number(bankroll, "bankroll")
    if bankroll <= 0:
        raise ValueError("bankroll must be positive")
    stake = float_column(positions, "stake")
    if (stake < 0).any():
        raise ValueError("stake must be nonnegative")
    weights = stake / bankroll

    player = pd.Series(dtype=float)
    if "player" in positions.columns:
        player = _group(weights, positions["player"])
    return ExposureReport(
        total=float(weights.sum()),
        player=player,
        team=_group(weights, label_column(positions, "team")),
        game=_group(weights, label_column(positions, "game")),
        factor=_factor_exposure(weights, factor_exposures),
    )


def limit_breaches(
    report: ExposureReport, limits: RiskLimits, *, drawdown: float | None = None
) -> pd.DataFrame:
    """Return one row per breached limit, in total/player/team/game/factor order.

    ``drawdown`` is the current fraction below peak, as reported by
    ``measure_drawdown``; it is checked only when both it and
    ``limits.max_drawdown`` are given.
    """
    rows: list[tuple[str, Hashable, float, float | None, float | None]] = []
    if limits.max_total is not None and report.total > limits.max_total + _TOL:
        rows.append(("total", "portfolio", report.total, None, limits.max_total))
    for scope, values, cap in [
        ("player", report.player, limits.max_player),
        ("team", report.team, limits.max_team),
        ("game", report.game, limits.max_game),
    ]:
        if cap is not None:
            rows.extend(
                (scope, name, value, None, cap)
                for name, value in values[values > cap + _TOL].items()
            )
    for name, (low, high) in limits.factor_limits.items():
        if name not in report.factor.index:
            raise ValueError(f"factor limit {name!r} has no measured exposure")
        value = float(report.factor[name])
        below = low is not None and value < low - _TOL
        above = high is not None and value > high + _TOL
        if below or above:
            rows.append(("factor", name, value, low, high))
    if (
        drawdown is not None
        and limits.max_drawdown is not None
        and drawdown > limits.max_drawdown + _TOL
    ):
        rows.append(("drawdown", "portfolio", drawdown, None, limits.max_drawdown))
    return pd.DataFrame(rows, columns=_BREACH_COLUMNS)


def _group(weights: pd.Series, labels: pd.Series) -> pd.Series:
    return weights.groupby(labels, sort=False).sum().rename("exposure")


def _factor_exposure(
    weights: pd.Series, factor_exposures: pd.DataFrame | None
) -> pd.Series:
    if factor_exposures is None:
        return pd.Series(dtype=float, name="exposure")
    if not isinstance(factor_exposures, pd.DataFrame):
        raise ValueError("factor_exposures must be a pandas DataFrame")
    unique_labels(factor_exposures.index, "factor_exposures row")
    unique_labels(factor_exposures.columns, "factor_exposures column")
    if not factor_exposures.index.sort_values().equals(weights.index.sort_values()):
        raise ValueError("factor_exposures rows must match position IDs")
    loadings = factor_exposures.loc[weights.index]
    for column in loadings.columns:
        float_column(loadings, column)
    return (loadings.astype(float).T @ weights).rename("exposure")
