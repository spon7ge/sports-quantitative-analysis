"""Scores for the mixture, the recent-average baseline, and the stored template."""

from __future__ import annotations

import numpy as np
import pandas as pd

from minutes_dist.config import HIGH_ROLL_MINUTES, HIGH_SPREAD, MAX_MINUTES, QUANTILES
from minutes_dist.distribution import crps_from_quantiles, pinball

Q_COLUMNS = tuple(f"q{int(level * 100):02d}" for level in QUANTILES)
BASE_COLUMNS = tuple(f"base_{column}" for column in Q_COLUMNS)


def attach_quantiles(frame: pd.DataFrame, quantiles: np.ndarray, prefix: str = "q") -> pd.DataFrame:
    out = frame.copy()
    for column, values in zip(Q_COLUMNS, quantiles.T, strict=True):
        name = column if prefix == "q" else f"{prefix}{column}"
        out[name] = values
    return out


def residual_interval(pred: np.ndarray, residual_quantiles: np.ndarray) -> np.ndarray:
    grid = np.asarray(pred, dtype=float)[:, None] + np.asarray(residual_quantiles, dtype=float)[None, :]
    grid = np.clip(grid, 0.0, MAX_MINUTES)
    return np.maximum.accumulate(grid, axis=1)


def add_segments(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    starter = out["prev_starter"]
    out["segment_role"] = np.where(starter.ge(0.5), "prev_starter", np.where(starter.notna(), "prev_bench", "role_unknown"))
    spread = out["abs_spread"]
    out["segment_spread"] = np.where(spread.ge(HIGH_SPREAD), "high_spread", np.where(spread.notna(), "low_spread", "spread_unknown"))
    rolling = out["roll_mean_10"]
    out["segment_minutes"] = np.where(
        rolling.ge(HIGH_ROLL_MINUTES),
        "high_minutes",
        np.where(rolling.notna(), "low_minutes", "minutes_unknown"),
    )
    out["segment_teammates"] = np.where(out["teammates_out_last"].ge(1), "teammates_out", "teammates_none")
    return out


def _coverage(y: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    inside = (y >= low) & (y <= high)
    return float(np.mean(inside))


def score_quantiles(y: np.ndarray, quantiles: np.ndarray, p0: np.ndarray | None = None) -> dict:
    y = np.asarray(y, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    pinballs = {}
    for index, level in enumerate(QUANTILES):
        pinballs[f"{level:.2f}"] = float(pinball(y, quantiles[:, index], level).mean())
    atom = np.zeros(len(y)) if p0 is None else np.asarray(p0, dtype=float)
    return {
        "n": int(len(y)),
        "mae_median": float(np.mean(np.abs(quantiles[:, 3] - y))),
        "pinball_mean": float(np.mean(list(pinballs.values()))),
        "pinball": pinballs,
        "crps": float(crps_from_quantiles(y, quantiles, atom).mean()) if len(y) else float("nan"),
        "coverage_80": _coverage(y, quantiles[:, 1], quantiles[:, 5]),
        "coverage_90": _coverage(y, quantiles[:, 0], quantiles[:, 6]),
        "width_80": float(np.mean(quantiles[:, 5] - quantiles[:, 1])),
        "width_90": float(np.mean(quantiles[:, 6] - quantiles[:, 0])),
    }


def score_frame(frame: pd.DataFrame, columns: tuple[str, ...] = Q_COLUMNS, p0_column: str | None = "p0") -> dict:
    p0 = frame[p0_column].to_numpy(dtype=float) if p0_column and p0_column in frame.columns else None
    return score_quantiles(frame["minutes"].to_numpy(dtype=float), frame.loc[:, list(columns)].to_numpy(dtype=float), p0)


def segment_scores(frame: pd.DataFrame, columns: tuple[str, ...] = Q_COLUMNS) -> pd.DataFrame:
    rows = []
    segment_columns = ("segment_role", "segment_spread", "segment_minutes", "segment_teammates")
    for column in segment_columns:
        for label, part in frame.groupby(column, sort=False):
            scored = score_frame(part, columns)
            rows.append(
                {
                    "segment": column,
                    "level": label,
                    "n": scored["n"],
                    "mae_median": scored["mae_median"],
                    "pinball_mean": scored["pinball_mean"],
                    "crps": scored["crps"],
                    "coverage_80": scored["coverage_80"],
                    "coverage_90": scored["coverage_90"],
                    "width_80": scored["width_80"],
                    "width_90": scored["width_90"],
                }
            )
    return pd.DataFrame(rows)


def reliability(pred: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    pred = np.asarray(pred, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(pred, edges, right=False) - 1, 0, n_bins - 1)
    index = np.where(pred >= 1.0, n_bins - 1, index)
    rows = []
    for bin_id in range(n_bins):
        mask = index == bin_id
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin_left": float(edges[bin_id]),
                "bin_right": float(edges[bin_id + 1]),
                "n": int(mask.sum()),
                "mean_predicted": float(pred[mask].mean()),
                "mean_outcome": float(outcome[mask].mean()),
            }
        )
    brier = float(np.mean((pred - outcome) ** 2))
    return pd.DataFrame(rows), brier


def interval_coverage(y: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    mask = np.isfinite(low) & np.isfinite(high) & np.isfinite(y)
    if not np.any(mask):
        return {"n": 0, "coverage": float("nan"), "width": float("nan")}
    return {
        "n": int(mask.sum()),
        "coverage": _coverage(y[mask], low[mask], high[mask]),
        "width": float(np.mean(high[mask] - low[mask])),
    }
