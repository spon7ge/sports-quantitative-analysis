"""Hedge sizing that depends on forward risk and return, never on sunk P&L."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import finite_number, unique_labels


@dataclass(frozen=True)
class HedgeDecision:
    """``stake_fraction`` is the hedge stake as a fraction of bankroll."""

    hedge: bool
    stake_fraction: float
    utility_gain: float


def evaluate_hedge(
    portfolio_returns: pd.Series,
    hedge_returns: pd.Series,
    *,
    risk_aversion: float,
    max_fraction: float,
    min_utility_gain: float = 0.0,
) -> HedgeDecision:
    """Size a hedge that maximizes ``mean - risk_aversion / 2 * variance``.

    Both Series are indexed by equally likely simulation scenarios.
    ``portfolio_returns`` is the open book's remaining net return as a fraction
    of bankroll; ``hedge_returns`` is the candidate's net payout per unit
    staked at its current price, so its vig is part of the cost. Profit or loss
    already booked does not enter: a losing book is hedged only when the hedge
    improves the forward objective by more than ``min_utility_gain``.
    """
    portfolio, hedge = _aligned(portfolio_returns, hedge_returns)
    risk_aversion = finite_number(risk_aversion, "risk_aversion")
    max_fraction = finite_number(max_fraction, "max_fraction")
    min_utility_gain = finite_number(min_utility_gain, "min_utility_gain")
    if risk_aversion < 0 or max_fraction < 0:
        raise ValueError("risk_aversion and max_fraction must be nonnegative")

    mean = hedge.mean()
    covariance = np.mean((portfolio - portfolio.mean()) * (hedge - mean))
    variance = hedge.var()
    # d utility / d stake at zero stake; the hedge only helps if this is positive.
    slope = mean - risk_aversion * covariance
    curvature = risk_aversion * variance
    if slope <= 0:
        stake = 0.0
    elif curvature == 0:
        stake = max_fraction
    else:
        stake = min(slope / curvature, max_fraction)
    gain = float(stake * slope - curvature * stake**2 / 2)
    if stake == 0 or gain <= min_utility_gain:
        return HedgeDecision(hedge=False, stake_fraction=0.0, utility_gain=0.0)
    return HedgeDecision(hedge=True, stake_fraction=float(stake), utility_gain=gain)


def _aligned(portfolio: pd.Series, hedge: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    for series, name in [(portfolio, "portfolio_returns"), (hedge, "hedge_returns")]:
        if not isinstance(series, pd.Series) or series.empty:
            raise ValueError(f"{name} must be a nonempty pandas Series")
        unique_labels(series.index, f"{name} scenario")
    if not portfolio.index.sort_values().equals(hedge.index.sort_values()):
        raise ValueError("portfolio and hedge scenario labels must match")
    arrays = (
        portfolio.to_numpy(dtype=float, na_value=np.nan),
        hedge.loc[portfolio.index].to_numpy(dtype=float, na_value=np.nan),
    )
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("scenario returns must be finite real numbers")
    return arrays
