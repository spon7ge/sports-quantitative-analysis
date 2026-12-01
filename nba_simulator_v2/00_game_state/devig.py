"""Two-outcome de-vig.

Integer spreads can push at the book. This stage does not model that push.
``two_way_no_push`` forces every market into two prices that are rescaled to
sum to 1, so a push is given no probability mass.
"""

from __future__ import annotations

import math

from validation import is_missing

from models import MissingPriceError

_METHODS = ("proportional", "shin")


def american_to_decimal(odds: float) -> float:
    """American odds to decimal odds.

    Negative odds pay ``1 + 100/abs(odds)``. Positive odds pay ``1 + odds/100``.
    American prices inside (-100, 100) are not real odds and are rejected.
    """
    number = _as_american(odds)
    if number < 0:
        return 1.0 + 100.0 / abs(number)
    return 1.0 + number / 100.0


def raw_implied(odds: float) -> float:
    """Raw implied probability, ``1 / decimal``, before de-vig."""
    return 1.0 / american_to_decimal(odds)


def devig_two_way(
    american_a: float,
    american_b: float,
    method: str,
) -> tuple[float, float]:
    """Return de-vigged probabilities for the two named sides, in that order.

    A missing side raises ``MissingPriceError``. No price is invented.
    """
    if method not in _METHODS:
        raise ValueError(
            f"devig_method must be one of {list(_METHODS)}, got {method!r}"
        )
    if is_missing(american_a) or is_missing(american_b):
        raise MissingPriceError("both sides of a two-way market need an American price")
    raw_a = raw_implied(american_a)
    raw_b = raw_implied(american_b)
    if method == "proportional":
        return _proportional(raw_a, raw_b)
    return _shin(raw_a, raw_b)


def _as_american(odds: float) -> float:
    message = "American odds must be a number with absolute value at least 100"
    if isinstance(odds, bool):
        raise ValueError(message)
    try:
        number = float(odds)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number) or number == 0 or abs(number) < 100:
        raise ValueError(
            "American odds must be finite and have absolute value at least 100"
        )
    return number


def _proportional(raw_a: float, raw_b: float) -> tuple[float, float]:
    total = raw_a + raw_b
    if total <= 0 or not math.isfinite(total):
        raise ValueError("raw implied probabilities must be positive")
    return raw_a / total, raw_b / total


def _shin(raw_a: float, raw_b: float) -> tuple[float, float]:
    """Standard two-outcome Shin probabilities.

    With raw inverse odds ``q_i`` and ``Q = q_1 + q_2``, ``c_i = q_i^2 / Q``.
    The insider weight ``z`` solves

        sqrt(z^2 + 4(1-z) c_1) + sqrt(z^2 + 4(1-z) c_2) = 2

    which is the n=2 case of the probabilities summing to 1. The closed form is

        u = 1 - z = 2 (1 - c_1 - c_2) / (1 - (c_1 - c_2)^2)
        p_i = (sqrt(z^2 + 4(1-z) c_i) - z) / (2 (1-z))
    """
    if raw_a <= 0 or raw_b <= 0:
        raise ValueError("raw implied probabilities must be positive")
    total = raw_a + raw_b
    c1 = raw_a * raw_a / total
    c2 = raw_b * raw_b / total
    difference = c1 - c2
    denominator = 1.0 - difference * difference
    if denominator == 0 or not math.isfinite(denominator):
        raise ValueError("Shin equation is undefined for these prices")
    unchanged = 2.0 * (1.0 - c1 - c2) / denominator
    if not math.isfinite(unchanged) or unchanged <= 0.0 or unchanged > 1.0:
        raise ValueError("Shin insider weight is outside [0, 1)")
    insider = 1.0 - unchanged
    probability_a = _shin_probability(insider, unchanged, c1)
    probability_b = _shin_probability(insider, unchanged, c2)
    return probability_a, probability_b


def _shin_probability(insider: float, unchanged: float, component: float) -> float:
    inside = insider * insider + 4.0 * unchanged * component
    if inside < 0:
        raise ValueError("Shin radical was negative")
    probability = (math.sqrt(inside) - insider) / (2.0 * unchanged)
    if not math.isfinite(probability) or not 0.0 < probability < 1.0:
        raise ValueError("Shin probability fell outside (0, 1)")
    return probability
