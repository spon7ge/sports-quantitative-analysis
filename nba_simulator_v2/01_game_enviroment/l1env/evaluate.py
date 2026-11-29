"""Point, interval, and distributional scoring rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y)))


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def medae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.median(np.abs(pred - y)))


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample CRPS, E|X - y| - 0.5 E|X - X'|, using the sorted-sample identity."""
    x = np.sort(samples, axis=1)
    s = x.shape[1]
    term1 = np.mean(np.abs(x - y[:, None]), axis=1)
    w = 2 * np.arange(1, s + 1) - s - 1
    term2 = (x * w).sum(axis=1) / (s * s)
    return term1 - term2


def pinball_loss(q: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def crps_quantiles(q: np.ndarray, levels: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS approximated as twice the mean pinball loss over a quantile grid."""
    losses = np.stack([pinball_loss(q[:, k], y, levels[k]) for k in range(len(levels))], axis=1)
    return 2 * losses.mean(axis=1)


def coverage(lower: np.ndarray, upper: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((y >= lower) & (y <= upper)))


def pit_ks(pit: np.ndarray) -> float:
    """KS distance of PIT values from Uniform(0, 1); 0 is perfect calibration."""
    return float(stats.kstest(pit, "uniform").statistic)


def pit_histogram(pit: np.ndarray, bins: int = 10) -> np.ndarray:
    counts, _ = np.histogram(pit, bins=bins, range=(0, 1))
    return counts / counts.sum()


def calibration_table(frame: pd.DataFrame, by: str, pred: str, y: str, lo: str, hi: str) -> pd.DataFrame:
    """Mean prediction vs outcome and interval coverage within groups."""
    g = frame.assign(_cov=(frame[y] >= frame[lo]) & (frame[y] <= frame[hi])).groupby(by, observed=True)
    return g.agg(n=(y, "size"), mean_pred=(pred, "mean"), mean_obs=(y, "mean"), coverage=("_cov", "mean")).reset_index()
