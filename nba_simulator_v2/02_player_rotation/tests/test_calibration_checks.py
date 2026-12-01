"""PIT and interval coverage when the truth is drawn from the forecast itself.

The numbers below check the calculator. They are not a claim about NBA minutes.
"""

from __future__ import annotations

import numpy as np
import pytest

from minutes_gbm.calibration_checks import pit_from_knots, synthetic_same_distribution_check


def test_median_knot_has_pit_one_half():
    minutes = np.array([0.0, 12.0, 22.0, 32.0, 38.0, 43.0, 48.0])
    probs = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])
    assert pit_from_knots(np.array([32.0]), minutes, probs)[0] == pytest.approx(0.5)


def test_synthetic_coverage_is_near_nominal_and_pit_is_not_degenerate():
    report = synthetic_same_distribution_check(n=20_000, seed=20261116)
    assert report["nba_minutes_calibration"] is False
    assert "box" in report["interpretation"].lower()
    assert report["coverage_50"] == pytest.approx(0.50, abs=0.02)
    assert report["pit_min"] < 0.15
    assert report["pit_max"] > 0.85
    assert report["pit_max_abs_bin_gap"] < 0.02
    assert report["pit_degenerate"] is False


def test_a_constant_pit_is_degenerate():
    report = synthetic_same_distribution_check(n=20_000, seed=20261116)
    assert report["pit_degenerate"] is False
    constant = np.full(100, 0.5)
    from minutes_gbm.calibration_checks import pit_is_degenerate

    assert pit_is_degenerate(constant) is True
