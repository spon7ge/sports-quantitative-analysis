"""Labels and a discrete log score. This pass does not run a backtest."""

from __future__ import annotations

import math
from collections import Counter

PMF_EPS = 1e-4
LINE_SOURCES = frozenset({"pinnacle", "rotowire", "proxy_line"})
AVAILABILITY_SOURCES = frozenset({"oracle_availability", "report"})


def label_run(line_source: str, availability_source: str) -> dict[str, str]:
    """One line source and one availability source.

    ``oracle_availability`` and ``report`` are different claims. A run carries
    one of them, not both.
    """
    if line_source not in LINE_SOURCES:
        raise ValueError("line_source must be pinnacle, rotowire, or proxy_line")
    if availability_source not in AVAILABILITY_SOURCES:
        raise ValueError(
            "availability_source must be oracle_availability or report; "
            "do not mix them in one label"
        )
    return {
        "line_source": line_source,
        "availability_source": availability_source,
    }


def discrete_pmf(
    draws_stat: list[int] | tuple[int, ...],
    actual: int,
    eps: float = PMF_EPS,
) -> dict[int, float]:
    """Discrete PMF of the draws, with the observed integer floored at ``eps``.

    ``eps`` defaults to ``1e-4``. The probability of ``actual`` is
    ``max(count / n, eps)``. Every probability is then divided by the sum, so
    the returned PMF sums to 1. Empty bins that are not ``actual`` get no mass.
    """
    if not math.isfinite(eps) or eps <= 0 or eps >= 1:
        raise ValueError("eps must be in (0, 1)")
    draws = [_stat_int(value) for value in draws_stat]
    if not draws:
        raise ValueError("draws_stat is empty")
    observed = _stat_int(actual)
    counts = Counter(draws)
    n = len(draws)
    keys = set(counts) | {observed}
    probabilities = {key: counts.get(key, 0) / n for key in keys}
    probabilities[observed] = max(probabilities[observed], eps)
    total = sum(probabilities.values())
    if total <= 0 or not math.isfinite(total):
        raise ValueError("pmf total is not positive")
    return {key: value / total for key, value in probabilities.items()}


def discrete_pmf_loglik(
    draws_stat: list[int] | tuple[int, ...],
    actual: int,
    eps: float = PMF_EPS,
) -> float:
    """Log probability of ``actual`` under :func:`discrete_pmf`.

    ``eps`` defaults to ``1e-4``.
    """
    pmf = discrete_pmf(draws_stat, actual, eps=eps)
    probability = pmf[_stat_int(actual)]
    if probability <= 0 or not math.isfinite(probability):
        raise ValueError("probability of actual is not positive")
    return math.log(probability)


def _stat_int(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("stat values must be integers")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError("stat values must be integers")
        return int(value)
    raise ValueError("stat values must be integers")
