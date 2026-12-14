"""Long-only position sizing from labeled return and risk estimates."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import LinearConstraint, linprog, minimize

type _FloatArray = NDArray[np.float64]
type FactorLimits = Mapping[Hashable, tuple[float | None, float | None]]

_FEASIBILITY_TOL = 1e-8
_COVARIANCE_TOL = 1e-10


class InfeasiblePortfolioError(ValueError):
    """No portfolio can meet the requested constraints."""


@dataclass(frozen=True)
class PortfolioOptimizationResult:
    """Positions and cash are in bankroll currency; weights are fractions."""

    weights: pd.Series
    positions: pd.Series
    cash: float
    expected_return: float
    variance: float
    volatility: float
    factor_exposures: pd.Series


class PortfolioOptimizationEngine:
    """Size unleveraged positions without requiring the full bankroll to be used."""

    def optimize(
        self,
        expected_returns: pd.Series,
        covariance: pd.DataFrame,
        *,
        bankroll: float,
        risk_aversion: float = 1.0,
        max_total_fraction: float = 1.0,
        max_position_fraction: float | pd.Series = 1.0,
        factor_exposures: pd.DataFrame | None = None,
        factor_limits: FactorLimits | None = None,
    ) -> PortfolioOptimizationResult:
        """Maximize ``mu @ w - risk_aversion / 2 * (w @ covariance @ w)``.

        Index returns by position ID, use those IDs on both covariance axes and
        on factor rows, and give factors unique column labels. Exposure limits
        are (lower, upper) pairs; ``None`` leaves that side unbounded. Both stake
        caps and factor exposures are measured against the full bankroll.

        Invalid inputs raise ``ValueError``. Conflicting limits raise
        ``InfeasiblePortfolioError``; numerical solver failures raise
        ``RuntimeError`` without returning an unchecked allocation.
        """
        if not isinstance(expected_returns, pd.Series) or expected_returns.empty:
            raise ValueError("expected_returns must be a nonempty pandas Series")
        labels = expected_returns.index
        _validate_labels(labels, "expected_returns")
        mu = _finite_array(expected_returns, "expected_returns")
        sigma = _covariance_matrix(covariance, labels)
        bankroll = _finite_number(bankroll, "bankroll")
        risk_aversion = _finite_number(risk_aversion, "risk_aversion")
        if bankroll <= 0 or risk_aversion < 0:
            raise ValueError("bankroll must be positive and risk_aversion nonnegative")
        budget = _fraction(max_total_fraction, "max_total_fraction")
        caps = _position_caps(max_position_fraction, labels)
        factors, factor_names = _factor_matrix(factor_exposures, labels)
        constraint_matrix, upper = _constraints(
            factors, factor_names, factor_limits, budget
        )
        with np.errstate(over="ignore"):
            penalty = risk_aversion * sigma
        if not np.isfinite(penalty).all():
            raise ValueError("risk_aversion times covariance must be finite")

        weights = _solve(mu, penalty, caps, constraint_matrix, upper)
        exposures = factors.T @ weights
        expected_return = float(mu @ weights)
        variance = float(weights @ (sigma @ weights))
        if (
            not np.isfinite(exposures).all()
            or not np.isfinite([expected_return, variance]).all()
        ):
            raise RuntimeError("portfolio diagnostics are not finite")
        variance = max(0.0, variance)
        return PortfolioOptimizationResult(
            weights=pd.Series(weights, index=labels, name="weight"),
            positions=pd.Series(bankroll * weights, index=labels, name="position"),
            cash=bankroll * max(0.0, 1.0 - float(weights.sum())),
            expected_return=expected_return,
            variance=variance,
            volatility=float(np.sqrt(variance)),
            factor_exposures=pd.Series(exposures, index=factor_names, name="exposure"),
        )


def _validate_labels(labels: pd.Index, name: str) -> None:
    if isinstance(labels, pd.MultiIndex):
        missing = any(-1 in codes for codes in labels.codes)
    else:
        missing = labels.hasnans
    if not labels.is_unique or missing:
        raise ValueError(f"{name} labels must be unique and nonmissing")


def _match_labels(actual: pd.Index, expected: pd.Index, name: str) -> None:
    _validate_labels(actual, name)
    if len(actual) != len(expected) or not actual.isin(expected).all():
        raise ValueError(f"{name} labels must match expected_returns")


def _finite_array(values: pd.Series | pd.DataFrame, name: str) -> _FloatArray:
    try:
        if np.iscomplexobj(values.to_numpy()):
            raise ValueError("complex numbers are not supported")
        array = values.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain finite real numbers") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def _finite_number(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def _fraction(value: float, name: str) -> float:
    number = _finite_number(value, name)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return number


def _covariance_matrix(covariance: pd.DataFrame, labels: pd.Index) -> _FloatArray:
    if not isinstance(covariance, pd.DataFrame):
        raise ValueError("covariance must be a pandas DataFrame")
    _match_labels(covariance.index, labels, "covariance row")
    _match_labels(covariance.columns, labels, "covariance column")
    matrix = _finite_array(covariance.loc[labels, labels], "covariance")
    scale = np.abs(matrix).max()
    if scale == 0:
        return matrix
    normalized = matrix / scale
    if np.abs(normalized - normalized.T).max() > _COVARIANCE_TOL:
        raise ValueError("covariance must be symmetric")
    normalized = (normalized + normalized.T) / 2
    smallest = np.linalg.eigvalsh(normalized)[0]
    if smallest < -_COVARIANCE_TOL:
        raise ValueError("covariance must be positive semidefinite")
    if smallest < 0:
        # Roundoff in a singular sample covariance must not make the QP nonconvex.
        normalized.flat[:: len(labels) + 1] -= smallest
    return normalized * scale


def _position_caps(value: float | pd.Series, labels: pd.Index) -> _FloatArray:
    if isinstance(value, pd.Series):
        _match_labels(value.index, labels, "max_position_fraction")
        caps = _finite_array(value.loc[labels], "max_position_fraction")
        if np.any((caps < 0) | (caps > 1)):
            raise ValueError("max_position_fraction must be between 0 and 1")
        return caps
    return np.full(len(labels), _fraction(value, "max_position_fraction"))


def _factor_matrix(
    exposures: pd.DataFrame | None, labels: pd.Index
) -> tuple[_FloatArray, pd.Index]:
    if exposures is None:
        return np.empty((len(labels), 0)), pd.Index([])
    if not isinstance(exposures, pd.DataFrame):
        raise ValueError("factor_exposures must be a pandas DataFrame")
    _match_labels(exposures.index, labels, "factor_exposures row")
    _validate_labels(exposures.columns, "factor_exposures column")
    return _finite_array(exposures.loc[labels], "factor_exposures"), exposures.columns


def _constraints(
    factors: _FloatArray, names: pd.Index, limits: FactorLimits | None, budget: float
) -> tuple[_FloatArray, _FloatArray]:
    if limits is not None and not isinstance(limits, Mapping):
        raise ValueError("factor_limits must map factor names to (lower, upper) pairs")
    rows = [np.ones(factors.shape[0])]
    upper = [budget]
    factor_columns = {name: index for index, name in enumerate(names)}
    for name, bounds in (limits or {}).items():
        if name not in factor_columns:
            raise ValueError(
                f"factor_limits name {name!r} is missing from factor_exposures"
            )
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"factor_limits[{name!r}] must be a (lower, upper) pair")
        low, high = bounds
        if low is not None:
            low = _finite_number(low, f"lower limit for {name!r}")
        if high is not None:
            high = _finite_number(high, f"upper limit for {name!r}")
        if low is not None and high is not None and low > high:
            raise ValueError(f"lower limit for {name!r} exceeds upper limit")
        column = factors[:, factor_columns[name]]
        if low is not None:
            rows.append(-column)
            upper.append(-low)
        if high is not None:
            rows.append(column)
            upper.append(high)
    matrix, bounds_array = np.array(rows), np.array(upper)
    # Normalize each factor limit so the solver's tolerances are scale independent.
    scale = np.maximum(np.abs(matrix).max(axis=1), np.abs(bounds_array))
    scale[scale == 0] = 1
    return matrix / scale[:, None], bounds_array / scale


def _solve(
    mu: _FloatArray,
    penalty: _FloatArray,
    caps: _FloatArray,
    matrix: _FloatArray,
    upper: _FloatArray,
) -> _FloatArray:
    weights = np.zeros_like(mu)
    bounds = list(zip(weights, caps, strict=True))
    scale = max(np.abs(mu).max(), np.abs(penalty).max())
    linear = not penalty.any()
    mu_scaled = mu / scale if scale else mu
    if linear or np.any(upper < 0):
        feasible = linprog(
            -mu_scaled if linear else weights,
            A_ub=matrix,
            b_ub=upper,
            bounds=bounds,
            method="highs",
            options={"primal_feasibility_tolerance": _FEASIBILITY_TOL / 10},
        )
        if feasible.status == 2:
            raise InfeasiblePortfolioError("bankroll and factor limits are infeasible")
        if not feasible.success:
            raise RuntimeError(f"portfolio linear solver failed: {feasible.message}")
        weights = feasible.x

    if not linear:
        penalty_scaled = penalty / scale

        def loss(w: _FloatArray) -> float:
            return float(w @ (0.5 * (penalty_scaled @ w) - mu_scaled))

        result = minimize(
            loss,
            weights,
            jac=lambda w: penalty_scaled @ w - mu_scaled,
            bounds=bounds,
            constraints=LinearConstraint(matrix, -np.inf, upper),
            method="SLSQP",
            options={"ftol": 1e-12},
        )
        if not result.success:
            raise RuntimeError(f"portfolio optimization failed: {result.message}")
        weights = result.x

    clipped = np.clip(weights, 0, caps)
    if (
        not np.isfinite(weights).all()
        or np.any(np.abs(weights - clipped) > _FEASIBILITY_TOL)
        or np.any(matrix @ clipped - upper > _FEASIBILITY_TOL)
    ):
        raise RuntimeError("portfolio solver returned weights that violate constraints")
    return clipped
