"""Pinball loss, quantile calibration, interval coverage, and date-block bootstrap gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from minutes_gbm.config import QUANTILES

Q_COLUMNS = tuple(f"q{int(round(level * 100)):02d}" for level in QUANTILES)


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    diff = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return np.maximum(tau * diff, (tau - 1.0) * diff)


def pinball_matrix(y: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Per-row pinball averaged over the quantile levels."""
    return np.column_stack([pinball(y, quantiles[:, k], tau) for k, tau in enumerate(QUANTILES)]).mean(axis=1)


def quantile_calibration(y: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Share of outcomes at or below each predicted quantile. Calibrated means it equals the level."""
    return (np.asarray(y, dtype=float)[:, None] <= np.asarray(quantiles, dtype=float)).mean(axis=0)


def score_quantiles(y: np.ndarray, quantiles: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    calibration = quantile_calibration(y, quantiles)
    return {
        "n": int(len(y)),
        "pinball": float(pinball_matrix(y, quantiles).mean()),
        "mae_median": float(np.mean(np.abs(quantiles[:, 2] - y))),
        "coverage_50": float(np.mean((y >= quantiles[:, 1]) & (y <= quantiles[:, 3]))),
        "coverage_80": float(np.mean((y >= quantiles[:, 0]) & (y <= quantiles[:, 4]))),
        "width_80": float(np.mean(quantiles[:, 4] - quantiles[:, 0])),
        "calibration": {f"{level:.2f}": float(share) for level, share in zip(QUANTILES, calibration, strict=True)},
        "calibration_error": float(np.mean(np.abs(calibration - np.asarray(QUANTILES)))),
    }


def score_frame(frame: pd.DataFrame, prefix: str = "") -> dict:
    columns = [f"{prefix}{column}" for column in Q_COLUMNS]
    return score_quantiles(frame["minutes"].to_numpy(dtype=float), frame.loc[:, columns].to_numpy(dtype=float))


def bootstrap_gap(dates: pd.Series, loss_new: np.ndarray, loss_old: np.ndarray, replicates: int, seed: int) -> dict:
    """Mean loss gap (new - old) with a 90% interval from resampling whole game dates."""
    frame = pd.DataFrame({"date": pd.to_datetime(dates).to_numpy(), "gap": np.asarray(loss_new) - np.asarray(loss_old)})
    by_date = frame.groupby("date")["gap"].agg(["sum", "size"])
    sums = by_date["sum"].to_numpy()
    sizes = by_date["size"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(replicates, len(sums)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"gap": float(frame["gap"].mean()), "lo90": float(np.quantile(boot, 0.05)), "hi90": float(np.quantile(boot, 0.95)), "n": int(len(frame))}
