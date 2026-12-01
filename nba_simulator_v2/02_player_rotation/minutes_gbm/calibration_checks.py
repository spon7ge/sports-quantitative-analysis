"""PIT and central-interval coverage for a forecast drawn from itself.

The synthetic check builds quantile knots, draws outcomes from that same
piecewise-linear distribution, and scores the draws. Coverage near the nominal
50 percent means the calculator is wired correctly. It is not evidence about
NBA minutes, and it does not refit a model on box scores.
"""

from __future__ import annotations

import numpy as np

from minutes_gbm.evaluate import score_quantiles

_MINUTE_KNOTS = np.array([0.0, 12.0, 22.0, 32.0, 38.0, 43.0, 48.0])
_PROB_KNOTS = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])


def pit_from_knots(y, minute_knots, prob_knots) -> np.ndarray:
    """Piecewise-linear probability-integral transform through shared knots."""
    minutes = np.asarray(minute_knots, dtype=float)
    probs = np.asarray(prob_knots, dtype=float)
    if minutes.ndim != 1 or probs.ndim != 1 or minutes.shape != probs.shape:
        raise ValueError("minute knots and probability knots must be 1-d and the same length")
    if minutes.size < 2:
        raise ValueError("need at least two knots")
    if np.any(np.diff(minutes) < 0) or np.any(np.diff(probs) < 0):
        raise ValueError("knots must be nondecreasing")
    outcomes = np.asarray(y, dtype=float)
    return np.interp(outcomes, minutes, probs, left=float(probs[0]), right=float(probs[-1]))


def pit_is_degenerate(pit) -> bool:
    """True when the PIT sample collapses or leaves a decile empty."""
    values = np.asarray(pit, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        return True
    if float(np.max(values) - np.min(values)) < 0.2:
        return True
    counts, _ = np.histogram(values, bins=10, range=(0.0, 1.0))
    return bool(np.any(counts == 0))


def synthetic_same_distribution_check(n: int = 20_000, seed: int = 20261116) -> dict:
    """Draw from the forecast distribution and score those draws.

    ``coverage_50`` uses the same central-interval definition as
    ``minutes_gbm.evaluate.score_quantiles``. The interpretation string is the
    limit of the claim: this is a calculator check, not NBA box-score calibration.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 100:
        raise ValueError(f"synthetic check needs at least 100 draws, got {n!r}")
    uniforms = np.random.default_rng(seed).random(n)
    outcomes = np.interp(uniforms, _PROB_KNOTS, _MINUTE_KNOTS)
    pit = pit_from_knots(outcomes, _MINUTE_KNOTS, _PROB_KNOTS)
    quantiles = np.tile(_MINUTE_KNOTS[1:-1], (n, 1))
    scored = score_quantiles(outcomes, quantiles)
    counts, _ = np.histogram(pit, bins=10, range=(0.0, 1.0))
    shares = counts / float(n)
    return {
        "n": int(n),
        "seed": int(seed),
        "coverage_50": float(scored["coverage_50"]),
        "coverage_80": float(scored["coverage_80"]),
        "pit_mean": float(np.mean(pit)),
        "pit_std": float(np.std(pit)),
        "pit_min": float(np.min(pit)),
        "pit_max": float(np.max(pit)),
        "pit_max_abs_bin_gap": float(np.max(np.abs(shares - 0.1))),
        "pit_degenerate": pit_is_degenerate(pit),
        "nominal_coverage_50": 0.50,
        "nba_minutes_calibration": False,
        "interpretation": (
            "Outcomes were drawn from the same piecewise-linear distribution "
            "that the quantiles describe. Coverage near 50 percent checks this "
            "calculator. It is not calibration on NBA box scores."
        ),
    }
