"""Mixture quantiles and scores. The zero and short pieces enter the CDF, not an average."""

from __future__ import annotations

import numpy as np

from minutes_dist.config import MAX_MINUTES, QUANTILES

_LEVELS = np.asarray(QUANTILES, dtype=float)
_KNOTS = np.concatenate([[0.0], _LEVELS, [1.0]])


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Pinball loss of forecast q at level tau. y and q are broadcasts."""
    residual = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return np.where(residual >= 0.0, residual * tau, -residual * (1.0 - tau))


def _prepare_knots(conditional_quantiles: np.ndarray) -> np.ndarray:
    grid = np.sort(np.clip(np.asarray(conditional_quantiles, dtype=float), 0.0, MAX_MINUTES), axis=1)
    xs = np.concatenate(
        [np.zeros((grid.shape[0], 1)), grid, np.full((grid.shape[0], 1), MAX_MINUTES)],
        axis=1,
    )
    for column in range(1, xs.shape[1]):
        xs[:, column] = np.maximum(xs[:, column], xs[:, column - 1])
    return xs


def _row_cdf(xs: np.ndarray, y: np.ndarray) -> np.ndarray:
    index = np.clip((y[:, None] >= xs).sum(axis=1) - 1, 0, xs.shape[1] - 2)
    x0 = np.take_along_axis(xs, index[:, None], 1)[:, 0]
    x1 = np.take_along_axis(xs, index[:, None] + 1, 1)[:, 0]
    p0 = _KNOTS[index]
    p1 = _KNOTS[index + 1]
    weight = np.clip((y - x0) / np.maximum(x1 - x0, 1e-12), 0.0, 1.0)
    return p0 + weight * (p1 - p0)


def _row_quantile(xs: np.ndarray, u: np.ndarray) -> np.ndarray:
    index = np.clip(np.searchsorted(_KNOTS, u, side="right") - 1, 0, len(_KNOTS) - 2)
    x0 = np.take_along_axis(xs, index[:, None], 1)[:, 0]
    x1 = np.take_along_axis(xs, index[:, None] + 1, 1)[:, 0]
    p0 = _KNOTS[index]
    p1 = _KNOTS[index + 1]
    weight = np.clip((u - p0) / np.maximum(p1 - p0, 1e-12), 0.0, 1.0)
    return x0 + weight * (x1 - x0)


def mixture_quantiles(
    p0: np.ndarray,
    p_short_given_plays: np.ndarray,
    threshold: np.ndarray,
    conditional_quantiles: np.ndarray,
) -> np.ndarray:
    """Unconditional minute quantiles.

    P(Y=0) = p0. Given Y>0, probability p_short_given_plays is placed on
    (0, threshold] using the shape of the played-minutes quantile model, and
    the rest on (threshold, max]. A requested level at or below p0 is 0.
    """
    xs = _prepare_knots(conditional_quantiles)
    n = xs.shape[0]
    tau = np.clip(np.asarray(threshold, dtype=float), 0.0, MAX_MINUTES)
    g_tau = np.clip(_row_cdf(xs, tau), 1e-6, 1.0 - 1e-6)
    zero = np.clip(np.asarray(p0, dtype=float), 0.0, 1.0)
    short = np.clip(np.asarray(p_short_given_plays, dtype=float), 0.0, 1.0)
    out = np.zeros((n, len(_LEVELS)), dtype=float)
    for column, level in enumerate(_LEVELS):
        u = np.where(zero >= 1.0, 0.0, (level - zero) / np.maximum(1.0 - zero, 1e-12))
        u = np.clip(u, 0.0, 1.0)
        on_short = u <= short
        u_short = np.where(short > 0.0, (u / np.maximum(short, 1e-12)) * g_tau, g_tau)
        u_long = np.where(
            short < 1.0,
            g_tau + ((u - short) / np.maximum(1.0 - short, 1e-12)) * (1.0 - g_tau),
            g_tau,
        )
        u_model = np.clip(np.where(on_short, u_short, u_long), 0.0, 1.0)
        minutes = _row_quantile(xs, u_model)
        minutes = np.where(on_short, np.minimum(minutes, tau), np.maximum(minutes, tau))
        out[:, column] = np.where(level <= zero, 0.0, minutes)
    out = np.clip(out, 0.0, MAX_MINUTES)
    return np.maximum.accumulate(out, axis=1)


def crps_from_cdf(cdf, y: float, step: float = 1.0, upper: float = 60.0) -> float:
    """Riemann sum of (F(z) - 1{y<=z})^2 on [0, upper)."""
    grid = np.arange(0.0, upper, step)
    error = cdf(grid) - (y <= grid).astype(float)
    return float(np.sum(error**2) * step)


def crps_from_quantiles(y: np.ndarray, quantiles: np.ndarray, p0: np.ndarray | None = None) -> np.ndarray:
    """Approximate CRPS as twice the trapezoidal integral of pinball loss over tau.

    Knots are tau = 0 (quantile 0), the mixture grid, and tau = 1 (56 minutes).
    ``p0`` is accepted so callers can pass the atom; the mixture quantiles already
    sit at 0 for every level at or below that atom, which is what the integral uses.
    """
    del p0
    y = np.asarray(y, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    taus = np.concatenate([[0.0], _LEVELS, [1.0]])
    grid = np.concatenate(
        [np.zeros((len(y), 1)), quantiles, np.full((len(y), 1), MAX_MINUTES)],
        axis=1,
    )
    residual = y[:, None] - grid
    loss = np.where(residual >= 0.0, residual * taus, -residual * (1.0 - taus))
    integral = np.trapezoid(loss, taus, axis=1)
    return 2.0 * integral
