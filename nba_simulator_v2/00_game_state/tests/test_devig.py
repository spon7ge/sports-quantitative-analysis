"""Two-way de-vig. Integer-spread pushes are not given probability mass."""

from __future__ import annotations

import math

import pytest
from devig import american_to_decimal, devig_two_way, raw_implied

from models import MissingPriceError


def test_american_to_decimal_negative_and_positive() -> None:
    assert american_to_decimal(-110) == pytest.approx(1 + 100 / 110)
    assert american_to_decimal(130) == pytest.approx(1 + 130 / 100)
    assert american_to_decimal(-150) == pytest.approx(1 + 100 / 150)
    assert american_to_decimal(100) == pytest.approx(2.0)
    assert american_to_decimal(-100) == pytest.approx(2.0)


def test_raw_implied_is_reciprocal_of_decimal() -> None:
    decimal = american_to_decimal(-110)
    assert raw_implied(-110) == pytest.approx(1 / decimal)


@pytest.mark.parametrize("odds", [0, 50, -50, 99, -99, math.nan, math.inf])
def test_invalid_american_odds_raise(odds: float) -> None:
    with pytest.raises(ValueError):
        american_to_decimal(odds)


def test_proportional_even_money_is_exactly_one_half() -> None:
    # -110/-110 -> each decimal is 1+100/110. The two raw implied values are
    # identical, so each share of the sum is exactly 1/2.
    home, away = devig_two_way(-110, -110, "proportional")
    assert home == 0.5
    assert away == 0.5
    assert home + away == 1.0


def test_proportional_worked_example_minus_150_plus_130() -> None:
    # -150 -> decimal 1+100/150 = 5/3, raw = 0.6
    # +130 -> decimal 1+130/100 = 2.3, raw = 1/2.3
    raw_fav = 0.6
    raw_dog = 1 / 2.3
    total = raw_fav + raw_dog
    assert total == pytest.approx(1.034782608695652, abs=1e-15)
    fav, dog = devig_two_way(-150, 130, "proportional")
    assert fav == pytest.approx(raw_fav / total, abs=1e-12)
    assert dog == pytest.approx(raw_dog / total, abs=1e-12)
    assert fav + dog == pytest.approx(1.0)


def test_shin_symmetric_books_are_one_half() -> None:
    home, away = devig_two_way(-110, -110, "shin")
    assert home == pytest.approx(0.5, abs=1e-12)
    assert away == pytest.approx(0.5, abs=1e-12)
    assert home + away == pytest.approx(1.0)


def test_shin_hand_calculated_minus_150_plus_100() -> None:
    # Two-outcome Shin. Raw inverse odds q_i = 1/decimal.
    #   -150 -> decimal 5/3, q1 = 0.6
    #   +100 -> decimal 2,   q2 = 0.5
    #   Q = q1 + q2 = 1.1
    #   c_i = q_i^2 / Q
    #   c1 = 0.36/1.1 = 36/110, c2 = 0.25/1.1 = 25/110
    #   d = c1 - c2 = 11/110 = 1/10
    # Closed form from sum_i sqrt(z^2 + 4(1-z) c_i) = 2 (the n=2 balance):
    #   u = 1 - z = 2 (1 - c1 - c2) / (1 - d^2)
    #   1 - c1 - c2 = 49/110
    #   1 - d^2 = 99/100
    #   u = 2 * (49/110) / (99/100) = 980/1089
    #   z = 109/1089
    #   sqrt(c2 side) = 1 - u d = 991/1089
    #   sqrt(c1 side) = 2 - 991/1089 = 1187/1089
    #   p2 = (991/1089 - 109/1089) / (2u) = 882/1960 = 9/20 = 0.45
    #   p1 = (1187/1089 - 109/1089) / (2u) = 1078/1960 = 11/20 = 0.55
    home, away = devig_two_way(-150, 100, "shin")
    assert home == pytest.approx(0.55, abs=1e-12)
    assert away == pytest.approx(0.45, abs=1e-12)
    assert home + away == pytest.approx(1.0)
    # Distinct from proportional de-vig of the same prices (0.6/1.1, 0.5/1.1).
    assert home != pytest.approx(0.6 / 1.1, abs=1e-4)


def test_missing_side_raises_and_does_not_invent_a_price() -> None:
    with pytest.raises(MissingPriceError):
        devig_two_way(-110, None, "proportional")
    with pytest.raises(MissingPriceError):
        devig_two_way(None, -110, "shin")


def test_unknown_devig_method_raises() -> None:
    with pytest.raises(ValueError):
        devig_two_way(-110, -110, "additive")
