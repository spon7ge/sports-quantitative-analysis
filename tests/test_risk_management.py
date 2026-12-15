import numpy as np
import pandas as pd
import pytest
from risk_management import (
    RiskLimits,
    closing_line_value,
    evaluate_hedge,
    limit_breaches,
    measure_drawdown,
    measure_exposure,
    measure_performance,
)


def _positions(**overrides):
    frame = pd.DataFrame(
        {
            "stake": [50.0, 30.0, 20.0],
            "player": ["p1", None, "p2"],
            "team": ["LAL", "LAL", "BOS"],
            "game": ["g1", "g1", "g2"],
            "decimal_odds": [2.0, 1.9, 2.5],
            "closing_probability": [0.55, 0.5, 0.4],
            "expected_return": [0.08, 0.02, 0.05],
            "realized_return": [1.0, -1.0, np.nan],
        },
        index=pd.Index(["a", "b", "c"], name="position_id"),
    )
    for column, values in overrides.items():
        frame[column] = values
    return frame


def test_measures_total_player_team_game_and_factor_exposure():
    factors = pd.DataFrame({"pace": [1.0, 0.0, -1.0]}, index=["c", "b", "a"])
    report = measure_exposure(_positions(), bankroll=1_000, factor_exposures=factors)

    assert report.total == pytest.approx(0.10)
    assert report.player.to_dict() == pytest.approx({"p1": 0.05, "p2": 0.02})
    assert report.team.to_dict() == pytest.approx({"LAL": 0.08, "BOS": 0.02})
    assert report.game.to_dict() == pytest.approx({"g1": 0.08, "g2": 0.02})
    assert report.factor.to_dict() == pytest.approx({"pace": 0.02 - 0.05})


def test_reports_only_the_limits_that_are_breached():
    factors = pd.DataFrame({"pace": [1.0, 0.0, 0.0]}, index=["a", "b", "c"])
    report = measure_exposure(_positions(), bankroll=1_000, factor_exposures=factors)
    limits = RiskLimits(
        max_total=0.2,
        max_player=0.05,
        max_team=0.1,
        max_game=0.05,
        factor_limits={"pace": (None, 0.04)},
        max_drawdown=0.1,
    )

    breaches = limit_breaches(report, limits, drawdown=0.15)

    assert breaches[["scope", "name"]].to_records(index=False).tolist() == [
        ("game", "g1"),
        ("factor", "pace"),
        ("drawdown", "portfolio"),
    ]
    assert breaches["value"].tolist() == pytest.approx([0.08, 0.05, 0.15])


def test_lower_factor_limit_and_no_breaches_return_empty_frame():
    factors = pd.DataFrame({"pace": [-1.0, 0.0, 0.0]}, index=["a", "b", "c"])
    report = measure_exposure(_positions(), bankroll=1_000, factor_exposures=factors)

    low = limit_breaches(report, RiskLimits(factor_limits={"pace": (-0.01, None)}))
    assert low[["scope", "name", "lower"]].to_records(index=False).tolist() == [
        ("factor", "pace", -0.01)
    ]
    assert limit_breaches(report, RiskLimits()).empty


def test_exposure_exactly_at_a_limit_is_not_a_breach():
    factors = pd.DataFrame({"pace": [1.0, 0.0, -1.0]}, index=["a", "b", "c"])
    report = measure_exposure(_positions(), bankroll=1_000, factor_exposures=factors)

    limits = RiskLimits(max_total=0.1, factor_limits={"pace": (-0.03, 0.03)})
    assert limit_breaches(report, limits).empty


@pytest.mark.parametrize(
    ("positions", "bankroll", "message"),
    [
        (_positions(stake=[-1.0, 30.0, 20.0]), 1_000, "stake"),
        (_positions(stake=[np.nan, 30.0, 20.0]), 1_000, "stake"),
        (_positions().drop(columns="game"), 1_000, "game"),
        (_positions(team=["LAL", None, "BOS"]), 1_000, "team"),
        (_positions().set_axis(["a", "a", "c"]), 1_000, "unique"),
        (_positions(), 0, "bankroll"),
    ],
)
def test_rejects_invalid_positions(positions, bankroll, message):
    with pytest.raises(ValueError, match=message):
        measure_exposure(positions, bankroll=bankroll)


def test_rejects_factor_rows_that_do_not_match_positions():
    factors = pd.DataFrame({"pace": [1.0, 0.0]}, index=["a", "b"])
    with pytest.raises(ValueError, match="factor_exposures"):
        measure_exposure(_positions(), bankroll=1_000, factor_exposures=factors)


def test_rejects_unknown_factor_limit():
    report = measure_exposure(_positions(), bankroll=1_000)
    with pytest.raises(ValueError, match="pace"):
        limit_breaches(report, RiskLimits(factor_limits={"pace": (None, 0.1)}))


def test_closing_line_value_is_expected_return_at_the_closing_price():
    clv = closing_line_value(_positions())
    assert clv.to_dict() == pytest.approx({"a": 0.10, "b": -0.05, "c": 0.0})


def test_closing_line_value_rejects_invalid_probability():
    with pytest.raises(ValueError, match="closing_probability"):
        closing_line_value(_positions(closing_probability=[1.2, 0.5, 0.4]))


def test_performance_compares_realized_to_expected_on_settled_positions():
    report = measure_performance(_positions())

    assert report.expected_profit == pytest.approx(50 * 0.08 + 30 * 0.02 + 20 * 0.05)
    assert report.settled_expected_profit == pytest.approx(50 * 0.08 + 30 * 0.02)
    assert report.realized_profit == pytest.approx(50 - 30)
    assert report.settled_count == 2
    assert report.mean_clv == pytest.approx((50 * 0.10 - 30 * 0.05) / 100)


def test_drawdown_measures_distance_below_running_peak():
    equity = pd.Series([100.0, 120.0, 90.0, 110.0, 130.0, 117.0])
    report = measure_drawdown(equity)

    assert report.series.tolist() == pytest.approx([0, 0, 0.25, 1 / 12, 0, 0.1])
    assert report.maximum == pytest.approx(0.25)
    assert report.current == pytest.approx(0.1)


def test_drawdown_rejects_nonpositive_equity():
    with pytest.raises(ValueError, match="equity"):
        measure_drawdown(pd.Series([100.0, 0.0]))


def _scenarios(portfolio, hedge):
    index = pd.RangeIndex(len(portfolio), name="scenario")
    return pd.Series(portfolio, index=index), pd.Series(hedge, index=index)


def test_hedges_when_variance_reduction_outweighs_its_cost():
    portfolio, hedge = _scenarios([0.04, -0.03, 0.04, -0.03], [-1.0, 0.9, -1.0, 0.9])
    decision = evaluate_hedge(portfolio, hedge, risk_aversion=20, max_fraction=1)

    covariance = np.cov(portfolio, hedge, ddof=0)[0, 1]
    variance = hedge.var(ddof=0)
    expected = (hedge.mean() - 20 * covariance) / (20 * variance)
    assert decision.stake_fraction == pytest.approx(expected)
    assert decision.stake_fraction > 0
    assert decision.utility_gain > 0
    assert decision.hedge


def test_does_not_hedge_a_losing_book_with_an_uncorrelated_negative_ev_bet():
    portfolio, hedge = _scenarios([-0.05, -0.05, -0.01, -0.01], [0.9, -1.0, 0.9, -1.0])
    decision = evaluate_hedge(portfolio, hedge, risk_aversion=20, max_fraction=1)

    assert decision.stake_fraction == 0
    assert decision.utility_gain == 0
    assert not decision.hedge


def test_hedge_stake_is_capped_and_gain_threshold_applies():
    portfolio, hedge = _scenarios([0.04, -0.03, 0.04, -0.03], [-1.0, 0.9, -1.0, 0.9])

    capped = evaluate_hedge(portfolio, hedge, risk_aversion=20, max_fraction=0.001)
    assert capped.stake_fraction == pytest.approx(0.001)

    strict = evaluate_hedge(
        portfolio, hedge, risk_aversion=20, max_fraction=1, min_utility_gain=1
    )
    assert not strict.hedge


def test_risk_neutral_hedge_requires_positive_expected_return():
    portfolio, hedge = _scenarios([0.04, -0.03], [-1.0, 0.9])
    decision = evaluate_hedge(portfolio, hedge, risk_aversion=0, max_fraction=0.5)
    assert decision.stake_fraction == 0


def test_hedge_rejects_misaligned_scenarios():
    portfolio = pd.Series([0.1, -0.1], index=[0, 1])
    hedge = pd.Series([0.9, -1.0], index=[1, 2])
    with pytest.raises(ValueError, match="scenario"):
        evaluate_hedge(portfolio, hedge, risk_aversion=1, max_fraction=1)
