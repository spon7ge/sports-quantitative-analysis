"""Holdout market scoring for NBA points props.

Push-aware probabilities live here so probability.py stays unchanged.
Holdout guards in the development modules stay in place.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from points.common.probability import (
    N_PRED_BINS,
    PROB_EPS,
    _assign_bins,
    fit_empirical,
)

WHOLE_LINE_ATOL = 1e-9
DEFAULT_BOOTSTRAPS = 2000
DEFAULT_SEED = 42
THRESHOLDS = (0.0, 0.03, 0.05, 0.08)
MAIN_THRESHOLD = 0.03
LINE_SIZE_CUTS = (15.0, 20.0, 25.0, 30.0)


def is_whole_number_line(line: pd.Series | np.ndarray | float) -> pd.Series | bool:
    values = np.asarray(line, dtype=float)
    whole = np.isfinite(values) & (np.abs(values - np.round(values)) <= WHOLE_LINE_ATOL)
    if np.isscalar(line) or (isinstance(line, float | int | np.floating)):
        return bool(whole.reshape(-1)[0])
    index = line.index if isinstance(line, pd.Series) else None
    return pd.Series(whole, index=index)


def _clip_prob(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), PROB_EPS, 1.0 - PROB_EPS)


def _empirical_share(
    fitted: dict[str, object],
    pred: np.ndarray,
    mask_fn,
) -> np.ndarray:
    edges = np.asarray(fitted["edges"], dtype=float)
    bins = _assign_bins(pred, edges)
    grouped = fitted["residuals"]
    if not isinstance(grouped, list):
        raise TypeError("empirical residuals must be a list of arrays")
    share = np.empty(len(pred), dtype=float)
    for index, residual in enumerate(grouped):
        mask = bins == index
        if not bool(mask.any()):
            continue
        sample = np.asarray(residual, dtype=float)
        simulated = pred[mask][:, None] + sample[None, :]
        share[mask] = mask_fn(simulated, mask).mean(axis=1)
    leftover = bins >= len(grouped)
    if bool(leftover.any()):
        sample = np.asarray(fitted["all_residuals"], dtype=float)
        simulated = pred[leftover][:, None] + sample[None, :]
        share[leftover] = mask_fn(simulated, leftover).mean(axis=1)
    return share


def line_probabilities(
    fitted: dict[str, object],
    pred: pd.Series,
    line: pd.Series,
) -> pd.DataFrame:
    """P(over), P(under), and P(push) from frozen empirical residuals.

    Whole-number lines use half-point fences around L because points
    are integers. Half-point lines keep P(over) = P(pred + r > L).
    Ties on a half-point line count as under, matching notebook 09.
    """
    pred_v = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    line_v = pd.to_numeric(line, errors="coerce").to_numpy(dtype=float)
    whole = np.abs(line_v - np.round(line_v)) <= WHOLE_LINE_ATOL

    def over_mask(simulated: np.ndarray, mask: np.ndarray) -> np.ndarray:
        fences = np.where(whole[mask], line_v[mask] + 0.5, line_v[mask])
        return simulated > fences[:, None]

    def under_mask(simulated: np.ndarray, mask: np.ndarray) -> np.ndarray:
        half = ~whole[mask]
        under_half = simulated <= line_v[mask][:, None]
        under_whole = simulated < (line_v[mask][:, None] - 0.5)
        return np.where(half[:, None], under_half, under_whole)

    p_over = _empirical_share(fitted, pred_v, over_mask)
    p_under = _empirical_share(fitted, pred_v, under_mask)
    p_push = np.clip(1.0 - p_over - p_under, 0.0, 1.0)
    total = p_over + p_under + p_push
    p_over = np.divide(p_over, total, out=np.zeros_like(p_over), where=total > 0)
    p_under = np.divide(p_under, total, out=np.zeros_like(p_under), where=total > 0)
    p_push = np.divide(p_push, total, out=np.zeros_like(p_push), where=total > 0)
    cond = p_over + p_under
    p_over_nopush = np.divide(
        p_over, cond, out=np.full_like(p_over, 0.5), where=cond > 0
    )
    return pd.DataFrame(
        {
            "p_over": p_over,
            "p_under": p_under,
            "p_push": p_push,
            "p_over_nopush": _clip_prob(p_over_nopush),
        },
        index=pred.index,
    )


def empirical_median(
    fitted: dict[str, object],
    pred: pd.Series,
) -> pd.Series:
    """Median of pred + residual in the predicted-points bin."""
    pred_v = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    edges = np.asarray(fitted["edges"], dtype=float)
    bins = _assign_bins(pred_v, edges)
    grouped = fitted["residuals"]
    if not isinstance(grouped, list):
        raise TypeError("empirical residuals must be a list of arrays")
    median = np.empty(len(pred_v), dtype=float)
    for index, residual in enumerate(grouped):
        mask = bins == index
        if not bool(mask.any()):
            continue
        median[mask] = pred_v[mask] + float(np.median(np.asarray(residual, dtype=float)))
    leftover = bins >= len(grouped)
    if bool(leftover.any()):
        sample = np.asarray(fitted["all_residuals"], dtype=float)
        median[leftover] = pred_v[leftover] + float(np.median(sample))
    return pd.Series(median, index=pred.index, name="pred_median")


def fit_frozen_empirical(
    pred: pd.Series,
    residual: pd.Series,
    n_bins: int = N_PRED_BINS,
) -> dict[str, object]:
    """Fit one empirical distribution on pooled earlier OOS residuals."""
    return fit_empirical(pred, residual, n_bins=n_bins)


def american_to_implied(price: float) -> float:
    """Convert American odds to an implied probability."""
    value = float(price)
    if not np.isfinite(value) or value == 0:
        raise ValueError(f"invalid American price: {price}")
    if value > 0:
        return 100.0 / (value + 100.0)
    return (-value) / ((-value) + 100.0)


def american_to_decimal(price: float) -> float:
    value = float(price)
    if not np.isfinite(value) or value == 0:
        raise ValueError(f"invalid American price: {price}")
    if value > 0:
        return 1.0 + value / 100.0
    return 1.0 + 100.0 / (-value)


def no_vig_over_probability(over_price: float, under_price: float) -> float:
    """Multiplicative no-vig over probability from two American prices."""
    over = american_to_implied(over_price)
    under = american_to_implied(under_price)
    total = over + under
    if total <= 0:
        raise ValueError("implied probabilities must be positive")
    return over / total


def expected_value(p_win: float, p_lose: float, price: float) -> float:
    """EV of a 1-unit bet. Pushes return the stake and drop out."""
    decimal = american_to_decimal(price)
    return float(p_win) * (decimal - 1.0) - float(p_lose)


def player_game_weights(frame: pd.DataFrame) -> pd.Series:
    """Give each player-game total weight 1, split across its rows."""
    counts = frame.groupby(["game_id", "player_id"], sort=False)["game_id"].transform(
        "size"
    )
    return (1.0 / counts.astype(float)).rename("weight")


def select_combined_bets(tickets: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One ticket per player-game: the qualifying side with the highest EV."""
    needed = ("game_id", "player_id", "ev")
    missing = [name for name in needed if name not in tickets.columns]
    if missing:
        raise ValueError("combined tickets missing columns: " + ", ".join(missing))
    eligible = tickets.loc[pd.to_numeric(tickets["ev"], errors="coerce").gt(threshold)]
    if eligible.empty:
        return eligible.copy()
    ordered = eligible.sort_values(
        ["game_id", "player_id", "ev", "book", "side"],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    )
    return ordered.drop_duplicates(["game_id", "player_id"], keep="first").reset_index(
        drop=True
    )


def grade_side(pts: pd.Series, line: pd.Series, side: pd.Series) -> pd.Series:
    """Win, loss, or push for one side of a points line."""
    actual = pd.to_numeric(pts, errors="coerce")
    market = pd.to_numeric(line, errors="coerce")
    picked = side.astype("string")
    outcome = pd.Series("push", index=pts.index, dtype="string")
    over = picked.eq("over")
    under = picked.eq("under")
    outcome = outcome.mask(over & actual.gt(market), "win")
    outcome = outcome.mask(over & actual.lt(market), "loss")
    outcome = outcome.mask(under & actual.lt(market), "win")
    outcome = outcome.mask(under & actual.gt(market), "loss")
    return outcome


def bet_pnl(outcome: pd.Series, price: pd.Series) -> pd.Series:
    """Profit of a 1-unit stake at the listed American price."""
    pnl = pd.Series(0.0, index=outcome.index)
    wins = outcome.eq("win")
    losses = outcome.eq("loss")
    decimals = price.map(
        lambda value: american_to_decimal(value) if pd.notna(value) else np.nan
    )
    pnl = pnl.mask(wins, decimals - 1.0)
    pnl = pnl.mask(losses, -1.0)
    return pnl


def weighted_log_loss(
    actual: pd.Series,
    predicted: pd.Series,
    weight: pd.Series,
) -> float:
    y = pd.to_numeric(actual, errors="coerce")
    p = _clip_prob(pd.to_numeric(predicted, errors="coerce"))
    w = pd.to_numeric(weight, errors="coerce")
    mask = y.notna() & np.isfinite(p) & w.notna() & w.gt(0)
    if not bool(mask.any()):
        return float("nan")
    loss = -(y.loc[mask] * np.log(p[mask.to_numpy()]) + (1.0 - y.loc[mask]) * np.log(1.0 - p[mask.to_numpy()]))
    return float(np.average(loss, weights=w.loc[mask]))


def weighted_brier(
    actual: pd.Series,
    predicted: pd.Series,
    weight: pd.Series,
) -> float:
    y = pd.to_numeric(actual, errors="coerce")
    p = pd.to_numeric(predicted, errors="coerce")
    w = pd.to_numeric(weight, errors="coerce")
    mask = y.notna() & p.notna() & w.notna() & w.gt(0)
    if not bool(mask.any()):
        return float("nan")
    err = (p.loc[mask] - y.loc[mask]) ** 2
    return float(np.average(err, weights=w.loc[mask]))


def weighted_mean(values: pd.Series, weight: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weight, errors="coerce")
    mask = v.notna() & w.notna() & w.gt(0)
    if not bool(mask.any()):
        return float("nan")
    return float(np.average(v.loc[mask], weights=w.loc[mask]))


def paired_weighted_log_loss_difference(
    frame: pd.DataFrame,
    prob_a: str,
    prob_b: str,
    outcome_col: str,
    weight_col: str,
    n_boot: int = DEFAULT_BOOTSTRAPS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Weighted log loss(a) minus log loss(b), resampled by game date."""
    work = frame.loc[
        :, ["game_date", outcome_col, prob_a, prob_b, weight_col]
    ].copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    y = pd.to_numeric(work[outcome_col], errors="coerce")
    w = pd.to_numeric(work[weight_col], errors="coerce")
    pa = _clip_prob(pd.to_numeric(work[prob_a], errors="coerce"))
    pb = _clip_prob(pd.to_numeric(work[prob_b], errors="coerce"))
    work["loss_a"] = -(y * np.log(pa) + (1.0 - y) * np.log(1.0 - pa))
    work["loss_b"] = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    work["w"] = w
    work["w_loss_a"] = work["w"] * work["loss_a"]
    work["w_loss_b"] = work["w"] * work["loss_b"]
    grouped = work.groupby("game_date", as_index=False).agg(
        w_loss_a=("w_loss_a", "sum"),
        w_loss_b=("w_loss_b", "sum"),
        w=("w", "sum"),
    )
    loss_a = float(work["w_loss_a"].sum() / work["w"].sum())
    loss_b = float(work["w_loss_b"].sum() / work["w"].sum())
    dates = grouped["game_date"].to_numpy()
    sum_a = grouped["w_loss_a"].to_numpy()
    sum_b = grouped["w_loss_b"].to_numpy()
    weights = grouped["w"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = np.full(n_boot, np.nan)
    if len(dates):
        draws = rng.integers(0, len(dates), size=(n_boot, len(dates)))
        for index, picked in enumerate(draws):
            denom = weights[picked].sum()
            diffs[index] = (sum_a[picked].sum() - sum_b[picked].sum()) / denom
    finite = diffs[np.isfinite(diffs)]
    if finite.size:
        low, high = np.quantile(finite, [0.025, 0.975])
    else:
        low, high = np.nan, np.nan
    return {
        "n": int(len(work)),
        "n_dates": int(len(dates)),
        "log_loss_a": loss_a,
        "log_loss_b": loss_b,
        "log_loss_diff": loss_a - loss_b,
        "ci_low": float(low),
        "ci_high": float(high),
    }


def max_drawdown(pnl: pd.Series) -> float:
    """Largest peak-to-trough drop on a cumulative PnL path."""
    if pnl.empty:
        return 0.0
    equity = pd.to_numeric(pnl, errors="coerce").fillna(0.0).cumsum()
    peak = equity.cummax()
    drawdown = equity - peak
    return float(drawdown.min()) if len(drawdown) else 0.0


def line_size_group(line: pd.Series) -> pd.Series:
    values = pd.to_numeric(line, errors="coerce")
    group = pd.Series(pd.NA, index=line.index, dtype="string")
    group = group.mask(values.lt(LINE_SIZE_CUTS[0]), "under_15")
    group = group.mask(
        values.ge(LINE_SIZE_CUTS[0]) & values.lt(LINE_SIZE_CUTS[1]),
        "15_to_19.5",
    )
    group = group.mask(
        values.ge(LINE_SIZE_CUTS[1]) & values.lt(LINE_SIZE_CUTS[2]),
        "20_to_24.5",
    )
    group = group.mask(
        values.ge(LINE_SIZE_CUTS[2]) & values.lt(LINE_SIZE_CUTS[3]),
        "25_to_29.5",
    )
    group = group.mask(values.ge(LINE_SIZE_CUTS[3]), "30_plus")
    return group


def summarize_bets(bets: pd.DataFrame) -> dict[str, float | int]:
    """Bets, win rate among decided tickets, ROI, and max drawdown."""
    if bets.empty:
        return {
            "bets": 0,
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "win_rate": float("nan"),
            "roi": float("nan"),
            "pnl": 0.0,
            "max_drawdown": 0.0,
        }
    ordered = bets.sort_values(
        ["game_date", "game_id", "player_id", "book"],
        kind="mergesort",
    )
    wins = int(ordered["outcome"].eq("win").sum())
    losses = int(ordered["outcome"].eq("loss").sum())
    pushes = int(ordered["outcome"].eq("push").sum())
    decided = wins + losses
    pnl = float(ordered["pnl"].sum())
    return {
        "bets": int(len(ordered)),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": float(wins / decided) if decided else float("nan"),
        "roi": float(pnl / len(ordered)),
        "pnl": pnl,
        "max_drawdown": max_drawdown(ordered["pnl"]),
    }


def bootstrap_roi(
    bets: pd.DataFrame,
    n_boot: int = DEFAULT_BOOTSTRAPS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """95% ROI interval by resampling game dates."""
    if bets.empty:
        return {"roi": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    work = bets.copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    grouped = work.groupby("game_date", as_index=False).agg(
        pnl=("pnl", "sum"),
        n=("pnl", "size"),
    )
    roi = float(work["pnl"].sum() / len(work))
    dates = grouped["game_date"].to_numpy()
    pnl = grouped["pnl"].to_numpy()
    counts = grouped["n"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(dates), size=(n_boot, len(dates)))
    stats = np.full(n_boot, np.nan)
    for index, picked in enumerate(draws):
        n = counts[picked].sum()
        stats[index] = pnl[picked].sum() / n if n else np.nan
    finite = stats[np.isfinite(stats)]
    low, high = (
        np.quantile(finite, [0.025, 0.975]) if finite.size else (np.nan, np.nan)
    )
    return {"roi": roi, "ci_low": float(low), "ci_high": float(high)}


def calibration_table(
    frame: pd.DataFrame,
    prob_col: str,
    outcome_col: str,
    weight_col: str | None = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Reliability table, optionally weighted."""
    work = frame.loc[:, [prob_col, outcome_col] + ([weight_col] if weight_col else [])].copy()
    work[prob_col] = pd.to_numeric(work[prob_col], errors="coerce")
    work[outcome_col] = pd.to_numeric(work[outcome_col], errors="coerce")
    if weight_col:
        work[weight_col] = pd.to_numeric(work[weight_col], errors="coerce")
    else:
        work["_weight"] = 1.0
        weight_col = "_weight"
    work = work.dropna()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    work["bin"] = pd.cut(work[prob_col], bins=edges, include_lowest=True, right=True)
    rows = []
    for interval, slice_ in work.groupby("bin", observed=False, sort=True):
        weight = slice_[weight_col]
        rows.append(
            {
                "bin": str(interval),
                "n": int(len(slice_)),
                "weight": float(weight.sum()) if len(slice_) else 0.0,
                "mean_pred": (
                    float(np.average(slice_[prob_col], weights=weight))
                    if len(slice_)
                    else np.nan
                ),
                "mean_actual": (
                    float(np.average(slice_[outcome_col], weights=weight))
                    if len(slice_)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)
