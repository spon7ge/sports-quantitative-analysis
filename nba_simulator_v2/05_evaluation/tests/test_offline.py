"""Offline labels and the discrete PMF log score. No backtest."""

from __future__ import annotations

import math

import pytest
from offline import PMF_EPS, discrete_pmf, discrete_pmf_loglik, label_run


def test_label_run_keeps_one_line_source_and_one_availability_source() -> None:
    labeled = label_run("rotowire", "oracle_availability")
    assert labeled["line_source"] == "rotowire"
    assert labeled["availability_source"] == "oracle_availability"
    assert labeled["line_source"] != "pinnacle"
    live = label_run("pinnacle", "report")
    assert live["availability_source"] == "report"
    assert "oracle_availability" not in live.values()
    proxy = label_run("proxy_line", "report")
    assert proxy["line_source"] == "proxy_line"


@pytest.mark.parametrize(
    ("line_source", "availability_source"),
    [
        ("consensus", "report"),
        ("pinnacle", "box_score"),
        ("pinnacle", "oracle_availability+report"),
        ("rotowire", "oracle_availability,report"),
    ],
)
def test_unknown_labels_raise(line_source: str, availability_source: str) -> None:
    with pytest.raises(ValueError):
        label_run(line_source, availability_source)


def test_loglik_is_finite_when_the_draw_contains_the_actual() -> None:
    draws = [10, 10, 11, 12]
    score = discrete_pmf_loglik(draws, 10)
    assert math.isfinite(score)
    pmf = discrete_pmf(draws, 10)
    assert sum(pmf.values()) == pytest.approx(1.0)
    assert score == pytest.approx(math.log(pmf[10]))
    assert PMF_EPS == pytest.approx(1e-4)


def test_floor_then_renormalize_sums_to_one() -> None:
    draws = [1, 1, 1, 2]
    pmf = discrete_pmf(draws, 9)
    assert sum(pmf.values()) == pytest.approx(1.0)
    total = 1.0 + PMF_EPS
    assert pmf[9] == pytest.approx(PMF_EPS / total)
    assert pmf[1] == pytest.approx(0.75 / total)
    assert pmf[2] == pytest.approx(0.25 / total)
    default_score = discrete_pmf_loglik(draws, 9)
    explicit = discrete_pmf_loglik(draws, 9, eps=1e-4)
    assert default_score == pytest.approx(explicit)
    assert default_score == pytest.approx(math.log(pmf[9]))


def test_rare_observed_integer_is_floored_then_renormalized() -> None:
    draws = [0] * 19999 + [5]
    pmf = discrete_pmf(draws, 5, eps=1e-4)
    assert sum(pmf.values()) == pytest.approx(1.0)
    raw = 1 / 20000
    assert raw < 1e-4
    floored_total = 1e-4 + (19999 / 20000)
    assert pmf[5] == pytest.approx(1e-4 / floored_total)
    assert math.isfinite(discrete_pmf_loglik(draws, 5, eps=1e-4))


def test_empty_draws_and_non_integers_raise() -> None:
    with pytest.raises(ValueError):
        discrete_pmf_loglik([], 1)
    with pytest.raises(ValueError):
        discrete_pmf_loglik([1.5, 2.0], 2)
