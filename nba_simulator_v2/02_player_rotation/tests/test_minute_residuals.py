"""Residual summaries of projected minutes against the minutes that were played."""

from __future__ import annotations

import numpy as np
import pandas as pd

from minutes_gbm.residuals import minute_residual_summary


def test_starter_residuals_keep_the_left_tail_and_the_model_coverage() -> None:
    frame = pd.DataFrame(
        {
            "starter": [1, 1, 1, 1, 0, 0],
            "q10": [22.0, 22.0, 22.0, 22.0, 2.0, 8.0],
            "q50": [30.0, 30.0, 30.0, 30.0, 4.0, 16.0],
            "q90": [36.0, 36.0, 36.0, 36.0, 9.0, 24.0],
            "minutes": [30.0, 25.0, 35.0, 10.0, 4.0, 16.0],
            "abs_spread": [3.0, 3.0, 12.0, 12.0, 3.0, 12.0],
        }
    )
    summary = minute_residual_summary(frame).set_index(["role", "context"])
    starter = summary.loc[("starter", "all")]
    residual = np.array([0.0, -5.0, 5.0, -20.0])
    assert starter["n"] == 4
    assert starter["residual_sd"] == np.std(residual, ddof=1)
    assert starter["residual_mean"] == residual.mean()
    assert starter["early_exit_rate"] == 0.25
    assert starter["coverage_80"] == 0.75
    assert summary.loc[("rotation", "all"), "n"] == 1
    assert summary.loc[("deep_bench", "all"), "n"] == 1
    assert summary.loc[("starter", "spread_10_plus"), "n"] == 2
    assert summary.loc[("starter", "spread_under_10"), "early_exit_rate"] == 0.0
