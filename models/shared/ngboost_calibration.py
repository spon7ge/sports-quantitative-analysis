"""Affine calibration and diagnostics for Normal predictive distributions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import kstest, norm


def _aligned_finite(loc, scale, y=None) -> list[np.ndarray]:
    loc_array = np.asarray(loc, dtype=float).reshape(-1)
    scale_array = np.asarray(scale, dtype=float).reshape(-1)
    arrays = [loc_array, scale_array]
    if y is not None:
        arrays.append(np.asarray(y, dtype=float).reshape(-1))
    if not loc_array.size:
        raise ValueError("calibration inputs are empty")
    if any(len(array) != len(loc_array) for array in arrays):
        raise ValueError("calibration inputs must align")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("calibration inputs must be finite")
    if np.any(scale_array <= 0):
        raise ValueError("distribution scale must be positive")
    return arrays


@dataclass(frozen=True)
class NormalCalibration:
    """Location bias and scale correction in standardized-residual space."""

    location_bias_z: float
    scale_multiplier: float
    method: str = "normal_affine_z"

    def __post_init__(self) -> None:
        if not np.isfinite(self.location_bias_z):
            raise ValueError("location bias must be finite")
        if not np.isfinite(self.scale_multiplier) or self.scale_multiplier <= 0:
            raise ValueError("scale multiplier must be finite and positive")

    def apply(self, loc, scale) -> tuple[np.ndarray, np.ndarray]:
        loc_array, scale_array = _aligned_finite(loc, scale)
        return (
            loc_array + scale_array * self.location_bias_z,
            scale_array * self.scale_multiplier,
        )

    def to_payload(self) -> dict[str, float | str]:
        return asdict(self)


def fit_normal_calibration(loc, scale, y) -> NormalCalibration:
    """Fit affine Normal calibration from standardized residual moments."""
    loc_array, scale_array, y_array = _aligned_finite(loc, scale, y)
    z = (y_array - loc_array) / scale_array
    multiplier = float(np.std(z, ddof=0))
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("standardized residual scale is degenerate")
    return NormalCalibration(float(np.mean(z)), multiplier)


def fit_oof_normal_calibration(oof: pd.DataFrame) -> NormalCalibration:
    """Fit final Normal calibration only from supplied OOF forecast rows."""
    required = ["dist_loc", "dist_scale", "minutes"]
    missing = set(required) - set(oof.columns)
    if missing:
        raise ValueError(f"OOF frame is missing {sorted(missing)}")
    return fit_normal_calibration(*(oof[column] for column in required))


def normal_quantiles(loc, scale, levels: Sequence[float]) -> dict[str, np.ndarray]:
    """Return named quantiles from one Normal distribution per row."""
    loc_array, scale_array = _aligned_finite(loc, scale)
    output: dict[str, np.ndarray] = {}
    for level in levels:
        alpha = float(level)
        if not 0 < alpha < 1:
            raise ValueError("quantile levels must be between zero and one")
        output[f"q_{alpha:.2f}"] = loc_array + scale_array * norm.ppf(alpha)
    return output


def normal_diagnostics(loc, scale, y) -> dict[str, int | float]:
    """Compute proper scores and PIT diagnostics for Normal predictions."""
    loc_array, scale_array, y_array = _aligned_finite(loc, scale, y)
    z = (y_array - loc_array) / scale_array
    pit = norm.cdf(z)
    phi = norm.pdf(z)
    crps = scale_array * (z * (2 * pit - 1) + 2 * phi - 1 / np.sqrt(np.pi))
    return {
        "n": int(len(y_array)),
        "nll": float(np.mean(-norm.logpdf(y_array, loc=loc_array, scale=scale_array))),
        "crps": float(np.mean(crps)),
        "pit_mean": float(np.mean(pit)),
        "pit_std": float(np.std(pit, ddof=0)),
        "pit_ks": float(kstest(pit, "uniform").statistic),
    }


def nested_normal_calibration(oof: pd.DataFrame) -> pd.DataFrame:
    """Calibrate each OOF fold using observations from prior folds only."""
    required = {"fold_id", "dist_loc", "dist_scale", "minutes"}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"OOF frame is missing {sorted(missing)}")
    try:
        required_values = oof.loc[:, sorted(required)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("OOF required columns must be numeric and finite") from exc
    if not np.isfinite(required_values).all():
        raise ValueError("OOF required columns must be finite")

    fold_values = oof["fold_id"].to_numpy(dtype=float)
    parts = []
    for fold_id in sorted(pd.unique(fold_values)):
        if fold_id == 1:
            continue
        train = oof.loc[fold_values < fold_id]
        test = oof.loc[fold_values == fold_id].copy()
        if train.empty:
            continue
        calibration = fit_normal_calibration(
            train["dist_loc"], train["dist_scale"], train["minutes"]
        )
        test["dist_loc_cal"], test["dist_scale_cal"] = calibration.apply(
            test["dist_loc"], test["dist_scale"]
        )
        test["location_bias_z"] = calibration.location_bias_z
        test["scale_multiplier"] = calibration.scale_multiplier
        parts.append(test)
    if not parts:
        raise ValueError("nested calibration requires at least two folds")
    return pd.concat(parts).sort_index()
