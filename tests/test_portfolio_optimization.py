import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def engine():
    from portfolio_optimization_engine import PortfolioOptimizationEngine

    return PortfolioOptimizationEngine()


def _inputs(returns, covariance=None):
    expected = pd.Series(returns, dtype=float)
    if covariance is None:
        covariance = np.eye(len(expected))
    return expected, pd.DataFrame(
        covariance, index=expected.index, columns=expected.index
    )


def test_uses_full_covariance_and_aligns_labels(engine):
    expected, covariance = _inputs({"a": 0.2, "b": 0.1}, [[0.4, 0.1], [0.1, 0.2]])
    result = engine.optimize(expected, covariance.loc[["b", "a"]], bankroll=100)

    assert result.weights.to_dict() == pytest.approx({"a": 3 / 7, "b": 2 / 7})
    assert result.positions.to_dict() == pytest.approx({"a": 300 / 7, "b": 200 / 7})
    assert result.cash == pytest.approx(200 / 7)
    assert result.expected_return == pytest.approx(0.8 / 7)
    assert result.variance == pytest.approx(0.8 / 7)
    assert result.volatility == pytest.approx(np.sqrt(0.8 / 7))


def test_enforces_total_and_position_stake_caps(engine):
    expected, covariance = _inputs({"a": 0.3, "b": 0.2, "c": 0.1})
    caps = pd.Series({"c": 0.3, "a": 0.25, "b": 0.3})
    result = engine.optimize(
        expected,
        covariance,
        bankroll=500,
        risk_aversion=0,
        max_total_fraction=0.4,
        max_position_fraction=caps,
    )

    assert result.weights.to_dict() == pytest.approx({"a": 0.25, "b": 0.15, "c": 0})
    assert result.positions.sum() == pytest.approx(200)
    assert result.cash == pytest.approx(300)


def test_enforces_group_concentration_and_signed_factor_neutrality(engine):
    expected, covariance = _inputs({"a": 0.3, "b": 0.2, "c": 0.1})
    factors = pd.DataFrame(
        {"same_game": [1, 1, 0], "direction": [1, -1, 1]},
        index=expected.index,
    ).iloc[::-1]
    result = engine.optimize(
        expected,
        covariance * 0.01,
        bankroll=100,
        max_total_fraction=0.5,
        max_position_fraction=0.25,
        factor_exposures=factors,
        factor_limits={"same_game": (None, 0.3), "direction": (0, 0)},
    )

    assert result.weights.to_dict() == pytest.approx({"a": 0.05, "b": 0.25, "c": 0.2})
    assert result.factor_exposures.to_dict() == pytest.approx(
        {"same_game": 0.3, "direction": 0}, abs=1e-8
    )


def test_supports_a_feasible_nonzero_factor_floor(engine):
    expected, covariance = _inputs({"a": -0.1, "b": -0.2})
    result = engine.optimize(
        expected,
        covariance,
        bankroll=100,
        factor_exposures=pd.DataFrame({"coverage": [1, 1]}, index=expected.index),
        factor_limits={"coverage": (0.25, None)},
    )

    assert result.weights.to_dict() == pytest.approx({"a": 0.175, "b": 0.075})
    assert result.factor_exposures["coverage"] == pytest.approx(0.25)


def test_reports_unconstrained_factors_and_holds_cash_for_negative_edges(engine):
    expected, covariance = _inputs({"a": -0.1, "b": -0.2})
    result = engine.optimize(
        expected,
        covariance,
        bankroll=100,
        factor_exposures=pd.DataFrame({"game": [1, 0]}, index=expected.index),
    )

    assert result.weights.to_dict() == {"a": 0, "b": 0}
    assert result.factor_exposures.to_dict() == {"game": 0}
    assert result.cash == 100


def test_accepts_singular_covariance_and_small_return_units(engine):
    expected, covariance = _inputs({"a": 2e-10, "b": 2e-10}, np.ones((2, 2)) * 1e-9)
    result = engine.optimize(expected, covariance, bankroll=100)

    assert result.weights.sum() == pytest.approx(0.2)


def test_zero_budget_returns_cash(engine):
    expected, covariance = _inputs({"a": 0.3, "b": 0.2})
    result = engine.optimize(
        expected, covariance, bankroll=100, max_total_fraction=0, risk_aversion=0
    )

    assert result.weights.to_dict() == {"a": 0, "b": 0}
    assert result.cash == 100


def test_incompatible_risk_controls_raise_infeasibility(engine):
    from portfolio_optimization_engine import InfeasiblePortfolioError

    expected, covariance = _inputs({"a": 0.2, "b": 0.1})
    factors = pd.DataFrame({"game": [1, 1]}, index=expected.index)
    with pytest.raises(InfeasiblePortfolioError, match="infeasible"):
        engine.optimize(
            expected,
            covariance,
            bankroll=100,
            max_total_fraction=0.5,
            factor_exposures=factors,
            factor_limits={"game": (0.6, None)},
        )


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1, 0.2], [0.3, 1]], "symmetric"),
        ([[1, 2], [2, 1]], "positive semidefinite"),
        ([[1, np.nan], [np.nan, 1]], "finite"),
        ([[-1e-20, 0], [0, -1e-20]], "positive semidefinite"),
    ],
)
def test_rejects_invalid_covariance(engine, matrix, message):
    expected, covariance = _inputs({"a": 0.2, "b": 0.1}, matrix)
    with pytest.raises(ValueError, match=message):
        engine.optimize(expected, covariance, bankroll=100)


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("bankroll", 0, "bankroll"),
        ("risk_aversion", -1, "risk_aversion"),
        ("max_total_fraction", 1.1, "max_total_fraction"),
        ("max_position_fraction", np.inf, "max_position_fraction"),
        ("max_position_fraction", pd.Series({"a": 0.2}), "match"),
        ("factor_limits", {"unknown": (0, 1)}, "factor_exposures"),
        (
            "factor_exposures",
            pd.DataFrame({"game": [np.nan, 1]}, index=["a", "b"]),
            "finite",
        ),
    ],
)
def test_rejects_invalid_options(engine, option, value, message):
    expected, covariance = _inputs({"a": 0.2, "b": 0.1})
    options = {"bankroll": 100, option: value}
    with pytest.raises(ValueError, match=message):
        engine.optimize(expected, covariance, **options)


def test_rejects_mislabeled_covariance_before_optimization(engine):
    expected, covariance = _inputs({"a": 0.2, "b": 0.1})
    with pytest.raises(ValueError, match="covariance.*match"):
        engine.optimize(expected, covariance.rename(columns={"a": "x"}), bankroll=100)


def test_rejects_duplicate_position_ids(engine):
    expected, covariance = _inputs([0.2, 0.1])
    expected.index = ["a", "a"]
    with pytest.raises(ValueError, match="unique"):
        engine.optimize(expected, covariance, bankroll=100)
