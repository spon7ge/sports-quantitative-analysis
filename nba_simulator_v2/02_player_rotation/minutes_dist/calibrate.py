"""Romano-style conformalized quantile regression for the mixture intervals."""

from __future__ import annotations

import numpy as np

from minutes_dist.config import MAX_MINUTES, QUANTILES

# Column positions in the QUANTILES grid.
_Q05, _Q10, _Q90, _Q95 = 0, 1, 5, 6


def romano_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample upper empirical quantile at `level` of the conformity scores."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    n = len(ordered)
    if n == 0:
        raise ValueError("conformal quantile needs at least one calibration score")
    rank = int(np.ceil((n + 1) * level))
    rank = min(max(rank, 1), n)
    return float(ordered[rank - 1])


def _interval_scores(y: np.ndarray, quantiles: np.ndarray, low: int, high: int) -> np.ndarray:
    return np.maximum(quantiles[:, low] - y, y - quantiles[:, high])


def apply_cqr(y_cal: np.ndarray, raw_cal: np.ndarray, raw_target: np.ndarray) -> np.ndarray:
    """Widen the 80% and 90% mixture intervals by calibration conformity scores.

    80% uses quantiles 10/90 and 90% uses 5/95. Interior quantiles stay put,
    then the grid is projected so it stays nondecreasing and inside [0, 56].
    """
    y_cal = np.asarray(y_cal, dtype=float)
    raw_cal = np.asarray(raw_cal, dtype=float)
    if raw_cal.ndim != 2 or raw_cal.shape[1] != len(QUANTILES):
        raise ValueError(f"raw_cal must have {len(QUANTILES)} quantile columns")
    if len(y_cal) != len(raw_cal):
        raise ValueError("calibration outcomes and quantiles have different lengths")
    widen_80 = romano_quantile(_interval_scores(y_cal, raw_cal, _Q10, _Q90), 0.80)
    widen_90 = romano_quantile(_interval_scores(y_cal, raw_cal, _Q05, _Q95), 0.90)
    adjusted = np.array(raw_target, dtype=float, copy=True)
    adjusted[:, _Q10] -= widen_80
    adjusted[:, _Q90] += widen_80
    adjusted[:, _Q05] -= widen_90
    adjusted[:, _Q95] += widen_90
    adjusted = np.clip(adjusted, 0.0, MAX_MINUTES)
    return np.maximum.accumulate(adjusted, axis=1)
