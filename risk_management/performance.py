"""Expected versus realized profit, closing-line value, and drawdowns."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import float_column, positions_frame


@dataclass(frozen=True)
class PerformanceReport:
    """Profits are in bankroll currency; ``mean_clv`` is per unit staked."""

    expected_profit: float
    settled_expected_profit: float
    realized_profit: float
    settled_count: int
    mean_clv: float


@dataclass(frozen=True)
class DrawdownReport:
    """Drawdowns are positive fractions below the running equity peak."""

    series: pd.Series
    current: float
    maximum: float


def closing_line_value(positions: pd.DataFrame) -> pd.Series:
    """Expected net return per unit staked if the closing price were fair.

    ``decimal_odds`` is the price taken. ``closing_probability`` must be the
    de-vigged closing probability of the same outcome, not the raw implied
    probability, or every bet looks worse by the closing margin.
    """
    positions_frame(positions, ["decimal_odds", "closing_probability"])
    odds = float_column(positions, "decimal_odds")
    probability = float_column(positions, "closing_probability")
    if (odds <= 1).any():
        raise ValueError("decimal_odds must be greater than 1")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("closing_probability must be between 0 and 1")
    return (odds * probability - 1).rename("clv")


def measure_performance(positions: pd.DataFrame) -> PerformanceReport:
    """Summarize a book indexed by position ID.

    Needs ``stake``, ``expected_return`` (net per unit at entry),
    ``realized_return`` (net per unit; missing while unsettled), and the
    closing-line columns. Realized profit is compared with the expected profit
    of the settled positions only, so open bets do not distort the gap.
    """
    positions_frame(
        positions,
        ["stake", "expected_return", "realized_return"],
    )
    stake = float_column(positions, "stake")
    if (stake < 0).any():
        raise ValueError("stake must be nonnegative")
    expected = float_column(positions, "expected_return")
    realized = float_column(positions, "realized_return", allow_missing=True)
    if (realized.dropna() < -1).any():
        raise ValueError("realized_return cannot lose more than the stake")
    settled = realized.notna()
    clv = closing_line_value(positions)
    total_stake = float(stake.sum())
    return PerformanceReport(
        expected_profit=float(stake @ expected),
        settled_expected_profit=float(stake[settled] @ expected[settled]),
        realized_profit=float(stake[settled] @ realized[settled]),
        settled_count=int(settled.sum()),
        mean_clv=float(stake @ clv) / total_stake if total_stake else 0.0,
    )


def measure_drawdown(equity: pd.Series) -> DrawdownReport:
    """Measure drawdowns from a time-ordered series of bankroll values."""
    if not isinstance(equity, pd.Series) or equity.empty:
        raise ValueError("equity must be a nonempty pandas Series")
    values = equity.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("equity must contain finite positive values")
    peak = np.maximum.accumulate(values)
    drawdown = pd.Series(1 - values / peak, index=equity.index, name="drawdown")
    return DrawdownReport(
        series=drawdown,
        current=float(drawdown.iloc[-1]),
        maximum=float(drawdown.max()),
    )
