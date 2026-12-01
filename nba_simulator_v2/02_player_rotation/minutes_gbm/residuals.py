"""How far played minutes landed from the quantile model's median.

Roles are declared, not fit. A starter is a starter. Anyone else projected
for at least 10 minutes is rotation, and the rest are deep bench. An early
exit is a player projected for at least 20 minutes who finished at least 15
below that projection. The 80 percent band is the model's own q10 to q90.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROTATION_MINUTES = 10.0
EARLY_EXIT_PROJECTION = 20.0
EARLY_EXIT_DROP = 15.0
HIGH_SPREAD = 10.0
_COLUMNS = ("starter", "q10", "q50", "q90", "minutes")


def minute_role(starter, projected) -> np.ndarray:
    """Role label for each projected minute total."""
    projected = np.asarray(projected, dtype=float)
    is_starter = np.asarray(starter).astype(bool)
    if projected.shape != is_starter.shape:
        raise ValueError("starter and projected minutes must have the same shape")
    role = np.full(projected.shape, "deep_bench", dtype=object)
    role[projected >= ROTATION_MINUTES] = "rotation"
    role[is_starter] = "starter"
    return role


def minute_residual_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Residual scale, skew, early-exit rate, and q10–q90 coverage by role."""
    missing = [column for column in _COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"minute residuals need columns {missing}")
    work = frame.loc[:, list(_COLUMNS)].copy()
    if "abs_spread" in frame.columns:
        work["abs_spread"] = pd.to_numeric(frame["abs_spread"], errors="coerce")
    for column in ("q10", "q50", "q90", "minutes"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=list(_COLUMNS))
    work["role"] = minute_role(work["starter"], work["q50"])
    work["residual"] = work["minutes"] - work["q50"]
    work["covered"] = work["minutes"].ge(work["q10"]) & work["minutes"].le(work["q90"])
    work["early_exit"] = work["q50"].ge(EARLY_EXIT_PROJECTION) & work["minutes"].le(
        work["q50"] - EARLY_EXIT_DROP
    )
    pieces = [_role_rows(work, "all")]
    if "abs_spread" in work.columns:
        pieces.append(_role_rows(work.loc[work["abs_spread"].lt(HIGH_SPREAD)], "spread_under_10"))
        pieces.append(_role_rows(work.loc[work["abs_spread"].ge(HIGH_SPREAD)], "spread_10_plus"))
    return pd.concat(pieces, ignore_index=True)


def _role_rows(frame: pd.DataFrame, context: str) -> pd.DataFrame:
    rows = []
    for role, part in frame.groupby("role", sort=True):
        residual = part["residual"].to_numpy(dtype=float)
        rows.append(
            {
                "role": role,
                "context": context,
                "n": int(len(part)),
                "residual_sd": float(pd.Series(residual).std(ddof=1)),
                "residual_mean": float(residual.mean()),
                "residual_skew": float(pd.Series(residual).skew()),
                "residual_p10": float(np.quantile(residual, 0.10)),
                "residual_p50": float(np.quantile(residual, 0.50)),
                "residual_p90": float(np.quantile(residual, 0.90)),
                "early_exit_rate": float(part["early_exit"].mean()),
                "coverage_80": float(part["covered"].mean()),
                "mae": float(np.mean(np.abs(residual))),
            }
        )
    return pd.DataFrame(rows)
