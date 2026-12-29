"""Turn walk-forward point forecasts into over probabilities.

Each distribution is fit on earlier out-of-sample residuals, then scored
on the next test season. Tonight's box score stays out, except the
starter flag from start_position. Holdout seasons stay closed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, norm

from points.common.data import assert_dev_only
from points.common.metrics import minutes_group

METHODS = ("normal", "negbin", "empirical")
OOS_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
PROB_TEST_SEASONS = ("2022-23", "2023-24", "2024-25")
LINE_OFFSETS = tuple(offset + 0.5 for offset in range(-5, 5))
COVERAGE_LEVELS = (0.5, 0.8, 0.9)
LAST10_GAMES = 10
N_PRED_BINS = 5
N_RELIABILITY_BINS = 10
PROB_EPS = 1e-6
MIN_SIGMA = 0.75
MIN_NB_MEAN = 0.05
MAX_POINTS = 80
LAG_COLUMNS = tuple(f"pts_lag_{step}" for step in range(1, LAST10_GAMES + 1))


def to_half_point_line(value: float) -> float:
    """Move a median to the next points line that cannot push."""
    return float(np.floor(float(value)) + 0.5)


def calibration_folds(
    oos_seasons: Sequence[str] = OOS_SEASONS,
) -> list[dict[str, object]]:
    """Fit each test season on earlier out-of-sample residual seasons."""
    seasons = tuple(str(season) for season in oos_seasons)
    if len(seasons) < 2:
        raise ValueError("probability scoring needs at least two OOS seasons")
    folds = []
    for index, test_season in enumerate(seasons[1:], start=1):
        fit_seasons = seasons[:index]
        if max(fit_seasons) >= test_season:
            raise ValueError("fit seasons must come before the test season")
        folds.append({"fit_seasons": fit_seasons, "test_season": test_season})
    return folds


def add_proxy_line_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add last-10 median, half-point proxy line, and lag points.

    Lags use earlier appearances of the same player only. Tonight's
    points stay out of tonight's line.
    """
    if "season_year" in frame.columns:
        assert_dev_only(frame)
    needed = ("player_id", "game_id", "game_date", "pts")
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        raise ValueError("proxy line missing columns: " + ", ".join(missing))
    result = frame.copy()
    result["game_date"] = pd.to_datetime(result["game_date"])
    ordered = result.sort_values(["player_id", "game_date", "game_id"])
    grouped = ordered.groupby("player_id", sort=False)["pts"]
    for step, column in enumerate(LAG_COLUMNS, start=1):
        ordered[column] = grouped.shift(step)
    complete = ordered.loc[:, list(LAG_COLUMNS)].notna().all(axis=1)
    median = ordered.loc[:, list(LAG_COLUMNS)].median(axis=1)
    ordered["last10_median"] = median.where(complete)
    ordered["proxy_line"] = ordered["last10_median"].map(
        lambda value: to_half_point_line(value) if pd.notna(value) else np.nan
    )
    for column in (*LAG_COLUMNS, "last10_median", "proxy_line"):
        result[column] = ordered[column].reindex(result.index)
    return result


def last10_hit_rate(frame: pd.DataFrame, line: pd.Series) -> pd.Series:
    """Share of the last 10 earlier games that went over the given line."""
    missing = [name for name in LAG_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError("last-10 hit rate missing lags: " + ", ".join(missing))
    aligned = pd.to_numeric(line, errors="coerce").reindex(frame.index)
    hits = pd.Series(0.0, index=frame.index)
    known = aligned.notna()
    for column in LAG_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce")
        known = known & values.notna()
        hits = hits + values.gt(aligned).astype(float)
    rate = hits / float(LAST10_GAMES)
    return rate.where(known)


def _clip_prob(prob: np.ndarray | pd.Series) -> np.ndarray:
    values = np.asarray(prob, dtype=float)
    return np.clip(values, PROB_EPS, 1.0 - PROB_EPS)


def log_loss(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean binary log loss. Probabilities are clipped away from 0 and 1."""
    y = pd.to_numeric(actual, errors="coerce")
    p = pd.to_numeric(predicted, errors="coerce")
    mask = y.notna() & p.notna()
    if not bool(mask.any()):
        return float("nan")
    clipped = _clip_prob(p.loc[mask])
    outcome = y.loc[mask].to_numpy(dtype=float)
    loss = outcome * np.log(clipped) + (1.0 - outcome) * np.log(1.0 - clipped)
    return float(-np.mean(loss))


def brier_score(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean squared error of the over probability."""
    y = pd.to_numeric(actual, errors="coerce")
    p = pd.to_numeric(predicted, errors="coerce")
    mask = y.notna() & p.notna()
    if not bool(mask.any()):
        return float("nan")
    err = p.loc[mask].to_numpy(dtype=float) - y.loc[mask].to_numpy(dtype=float)
    return float(np.mean(err**2))


def _row_log_loss(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    y = pd.to_numeric(actual, errors="coerce")
    p = _clip_prob(pd.to_numeric(predicted, errors="coerce"))
    values = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return pd.Series(values, index=actual.index)


def crps_normal(
    actual: pd.Series,
    mean: pd.Series,
    sigma: pd.Series,
) -> pd.Series:
    """Closed-form CRPS for a Normal forecast."""
    y = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    mu = pd.to_numeric(mean, errors="coerce").to_numpy(dtype=float)
    sd = np.clip(
        pd.to_numeric(sigma, errors="coerce").to_numpy(dtype=float),
        MIN_SIGMA,
        None,
    )
    z = (y - mu) / sd
    values = sd * (
        z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )
    return pd.Series(values, index=actual.index)


def _discrete_crps(actual: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """CRPS from a discrete CDF evaluated at 0..K for every row."""
    support = np.arange(cdf.shape[1])
    hit = actual[:, None] <= support[None, :]
    return np.sum((cdf - hit.astype(float)) ** 2, axis=1)


def _prediction_bins(pred: np.ndarray, n_bins: int) -> np.ndarray:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(pred, quantiles))
    if len(edges) < 2:
        span = float(np.nanmax(pred) - np.nanmin(pred)) if len(pred) else 1.0
        pad = span if span > 0 else 1.0
        edges = np.array([np.nanmin(pred) - pad, np.nanmax(pred) + pad])
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _assign_bins(pred: np.ndarray, edges: np.ndarray) -> np.ndarray:
    inner = edges[1:-1]
    if len(inner) == 0:
        return np.zeros(len(pred), dtype=int)
    return np.digitize(pred, inner, right=True)


def fit_normal(
    pred: pd.Series,
    residual: pd.Series,
    n_bins: int = N_PRED_BINS,
) -> dict[str, object]:
    """Fit residual RMSE in predicted-points bins. Mean stays the prediction."""
    pred_v = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    resid_v = pd.to_numeric(residual, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(pred_v) & np.isfinite(resid_v)
    pred_v = pred_v[mask]
    resid_v = resid_v[mask]
    if len(pred_v) == 0:
        raise ValueError("normal fit needs finite predictions and residuals")
    edges = _prediction_bins(pred_v, n_bins)
    bins = _assign_bins(pred_v, edges)
    global_sigma = max(float(np.sqrt(np.mean(resid_v**2))), MIN_SIGMA)
    sigmas = []
    for index in range(int(bins.max()) + 1 if len(bins) else 1):
        piece = resid_v[bins == index]
        if len(piece) == 0:
            sigmas.append(global_sigma)
        else:
            sigmas.append(max(float(np.sqrt(np.mean(piece**2))), MIN_SIGMA))
    return {
        "method": "normal",
        "edges": edges,
        "sigma": np.asarray(sigmas, dtype=float),
        "global_sigma": global_sigma,
    }


def _nb_params(mean: np.ndarray, dispersion: float) -> tuple[np.ndarray, np.ndarray]:
    mu = np.clip(mean, MIN_NB_MEAN, None)
    size = np.full(len(mu), float(dispersion))
    prob = size / (size + mu)
    return size, prob


def fit_negative_binomial(pred: pd.Series, pts: pd.Series) -> dict[str, object]:
    """Fit one NB2 dispersion. The mean stays at the point prediction."""
    mean = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    actual = pd.to_numeric(pts, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(mean) & np.isfinite(actual)
    mean = np.clip(mean[mask], MIN_NB_MEAN, None)
    actual = np.clip(np.rint(actual[mask]), 0, None)
    if len(mean) == 0:
        raise ValueError("negative binomial fit needs finite predictions and points")

    def objective(log_dispersion: float) -> float:
        size, prob = _nb_params(mean, float(np.exp(log_dispersion)))
        loglik = nbinom.logpmf(actual, size, prob)
        if not np.all(np.isfinite(loglik)):
            return 1e12
        return float(-np.sum(loglik))

    fitted = minimize_scalar(objective, bounds=(-4.0, 12.0), method="bounded")
    dispersion = float(np.exp(fitted.x))
    return {
        "method": "negbin",
        "dispersion": dispersion,
        "mean_used": mean,
    }


def fit_empirical(
    pred: pd.Series,
    residual: pd.Series,
    n_bins: int = N_PRED_BINS,
) -> dict[str, object]:
    """Store out-of-sample residuals inside predicted-points bins."""
    pred_v = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    resid_v = pd.to_numeric(residual, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(pred_v) & np.isfinite(resid_v)
    pred_v = pred_v[mask]
    resid_v = resid_v[mask]
    if len(pred_v) == 0:
        raise ValueError("empirical fit needs finite predictions and residuals")
    edges = _prediction_bins(pred_v, n_bins)
    bins = _assign_bins(pred_v, edges)
    grouped = []
    for index in range(int(bins.max()) + 1 if len(bins) else 1):
        piece = resid_v[bins == index]
        grouped.append(piece if len(piece) else resid_v)
    return {
        "method": "empirical",
        "edges": edges,
        "residuals": grouped,
        "all_residuals": resid_v,
    }


def _normal_sigma(fitted: dict[str, object], pred: np.ndarray) -> np.ndarray:
    edges = np.asarray(fitted["edges"], dtype=float)
    sigma = np.asarray(fitted["sigma"], dtype=float)
    bins = _assign_bins(pred, edges)
    bins = np.clip(bins, 0, len(sigma) - 1)
    return sigma[bins]


def over_probability(
    method: str,
    fitted: dict[str, object],
    pred: pd.Series,
    line: pd.Series,
) -> pd.Series:
    """P(points > line) from one fitted distribution."""
    if method not in METHODS:
        raise ValueError(f"unknown probability method: {method}")
    pred_v = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    line_v = pd.to_numeric(line, errors="coerce").to_numpy(dtype=float)
    if method == "normal":
        sigma = _normal_sigma(fitted, pred_v)
        prob = 1.0 - norm.cdf((line_v - pred_v) / sigma)
    elif method == "negbin":
        size, nb_prob = _nb_params(pred_v, float(fitted["dispersion"]))
        cutoff = np.floor(line_v)
        prob = 1.0 - nbinom.cdf(cutoff, size, nb_prob)
    else:
        edges = np.asarray(fitted["edges"], dtype=float)
        bins = _assign_bins(pred_v, edges)
        grouped = fitted["residuals"]
        if not isinstance(grouped, list):
            raise TypeError("empirical residuals must be a list of arrays")
        prob = np.empty(len(pred_v), dtype=float)
        threshold = line_v - pred_v
        for index, residual in enumerate(grouped):
            mask = bins == index
            if not bool(mask.any()):
                continue
            sample = np.sort(np.asarray(residual, dtype=float))
            # Over means residual > line - pred, so ties stay under.
            cleared = len(sample) - np.searchsorted(
                sample, threshold[mask], side="right"
            )
            prob[mask] = cleared / float(len(sample))
        leftover = bins >= len(grouped)
        if bool(leftover.any()):
            sample = np.sort(np.asarray(fitted["all_residuals"], dtype=float))
            cleared = len(sample) - np.searchsorted(
                sample, threshold[leftover], side="right"
            )
            prob[leftover] = cleared / float(len(sample))
    return pd.Series(_clip_prob(prob), index=pred.index, name="p_over")


def _interval_bounds(
    method: str,
    fitted: dict[str, object],
    pred: np.ndarray,
    level: float,
) -> tuple[np.ndarray, np.ndarray]:
    tail = (1.0 - level) / 2.0
    if method == "normal":
        sigma = _normal_sigma(fitted, pred)
        z = float(norm.ppf(1.0 - tail))
        return pred - z * sigma, pred + z * sigma
    if method == "negbin":
        size, nb_prob = _nb_params(pred, float(fitted["dispersion"]))
        low = nbinom.ppf(tail, size, nb_prob)
        high = nbinom.ppf(1.0 - tail, size, nb_prob)
        return np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    edges = np.asarray(fitted["edges"], dtype=float)
    bins = _assign_bins(pred, edges)
    grouped = fitted["residuals"]
    if not isinstance(grouped, list):
        raise TypeError("empirical residuals must be a list of arrays")
    low = np.empty(len(pred), dtype=float)
    high = np.empty(len(pred), dtype=float)
    for index, residual in enumerate(grouped):
        mask = bins == index
        if not bool(mask.any()):
            continue
        sample = np.asarray(residual, dtype=float)
        low[mask] = pred[mask] + float(np.quantile(sample, tail))
        high[mask] = pred[mask] + float(np.quantile(sample, 1.0 - tail))
    leftover = bins >= len(grouped)
    if bool(leftover.any()):
        sample = np.asarray(fitted["all_residuals"], dtype=float)
        low[leftover] = pred[leftover] + float(np.quantile(sample, tail))
        high[leftover] = pred[leftover] + float(np.quantile(sample, 1.0 - tail))
    return low, high


def _method_crps(
    method: str,
    fitted: dict[str, object],
    pred: np.ndarray,
    actual: np.ndarray,
) -> np.ndarray:
    if method == "normal":
        sigma = _normal_sigma(fitted, pred)
        return crps_normal(
            pd.Series(actual),
            pd.Series(pred),
            pd.Series(sigma),
        ).to_numpy()
    support = np.arange(0, MAX_POINTS + 1)
    if method == "negbin":
        size, nb_prob = _nb_params(pred, float(fitted["dispersion"]))
        cdf = nbinom.cdf(support[None, :], size[:, None], nb_prob[:, None])
        return _discrete_crps(actual, np.asarray(cdf, dtype=float))
    edges = np.asarray(fitted["edges"], dtype=float)
    bins = _assign_bins(pred, edges)
    grouped = fitted["residuals"]
    if not isinstance(grouped, list):
        raise TypeError("empirical residuals must be a list of arrays")
    cdf = np.empty((len(pred), len(support)), dtype=float)

    def _fill_cdf(mask: np.ndarray, residual: np.ndarray) -> None:
        sample = np.sort(np.asarray(residual, dtype=float))
        n_sample = float(len(sample))
        for col, point in enumerate(support):
            # F(k) = share of residual draws with pred + residual <= k.
            cdf[mask, col] = (
                np.searchsorted(sample, point - pred[mask], side="right") / n_sample
            )

    for index, residual in enumerate(grouped):
        mask = bins == index
        if bool(mask.any()):
            _fill_cdf(mask, np.asarray(residual, dtype=float))
    leftover = bins >= len(grouped)
    if bool(leftover.any()):
        _fill_cdf(leftover, np.asarray(fitted["all_residuals"], dtype=float))
    return _discrete_crps(actual, cdf)


def starter_group(started_tonight: pd.Series) -> pd.Series:
    """Tonight's starter flag from start_position. Bench is the complement."""
    started = pd.to_numeric(started_tonight, errors="coerce")
    group = pd.Series(pd.NA, index=started.index, dtype="string")
    group = group.mask(started.eq(1.0), "starter")
    group = group.mask(started.eq(0.0), "bench")
    return group


def expanding_probability_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Fit each distribution on earlier OOS seasons and score the next one."""
    assert_dev_only(frame)
    needed = ("season_year", "game_date", "pts", "pred_pts", "proxy_line", *LAG_COLUMNS)
    work = frame.copy()
    missing_lags = any(col not in work.columns for col in LAG_COLUMNS)
    if "proxy_line" not in work.columns or missing_lags:
        work = add_proxy_line_features(work)
    missing = [name for name in needed if name not in work.columns]
    if missing:
        raise ValueError("probability frame missing columns: " + ", ".join(missing))
    work["game_date"] = pd.to_datetime(work["game_date"])
    work["season_year"] = work["season_year"].astype(str)
    work["pred_pts"] = pd.to_numeric(work["pred_pts"], errors="coerce")
    work["pts"] = pd.to_numeric(work["pts"], errors="coerce")
    pieces = []
    for fold in calibration_folds():
        fit_seasons = tuple(str(season) for season in fold["fit_seasons"])
        test_season = str(fold["test_season"])
        fit = work.loc[work["season_year"].isin(fit_seasons)].copy()
        test = work.loc[work["season_year"].eq(test_season)].copy()
        if fit.empty or test.empty:
            raise ValueError(f"calibration fold {test_season} is missing rows")
        residual = fit["pts"] - fit["pred_pts"]
        fitted_methods = {
            "normal": fit_normal(fit["pred_pts"], residual),
            "negbin": fit_negative_binomial(fit["pred_pts"], fit["pts"]),
            "empirical": fit_empirical(fit["pred_pts"], residual),
        }
        test = test.loc[test["proxy_line"].notna() & test["pred_pts"].notna()].copy()
        pred = test["pred_pts"].to_numpy(dtype=float)
        actual = test["pts"].to_numpy(dtype=float)
        test["over_proxy"] = test["pts"].gt(test["proxy_line"]).astype(float)
        test["p_half"] = 0.5
        test["p_last10_proxy"] = last10_hit_rate(test, test["proxy_line"])
        if "season_minutes" in test.columns:
            test["minutes_group"] = minutes_group(test["season_minutes"])
        if "started_tonight" in test.columns:
            test["starter_group"] = starter_group(test["started_tonight"])
        for method, fitted in fitted_methods.items():
            scored = test.copy()
            scored["method"] = method
            scored["fit_seasons"] = ",".join(fit_seasons)
            scored["p_over_proxy"] = over_probability(
                method,
                fitted,
                scored["pred_pts"],
                scored["proxy_line"],
            )
            for offset in LINE_OFFSETS:
                line = scored["pred_pts"] + offset
                tag = f"{offset:+.1f}"
                scored[f"line_offset_{tag}"] = line
                scored[f"over_offset_{tag}"] = scored["pts"].gt(line).astype(float)
                scored[f"p_over_offset_{tag}"] = over_probability(
                    method,
                    fitted,
                    scored["pred_pts"],
                    line,
                )
                scored[f"p_last10_offset_{tag}"] = last10_hit_rate(scored, line)
            scored["crps"] = _method_crps(method, fitted, pred, actual)
            for level in COVERAGE_LEVELS:
                low, high = _interval_bounds(method, fitted, pred, level)
                tag = str(int(level * 100))
                scored[f"lo_{tag}"] = low
                scored[f"hi_{tag}"] = high
                scored[f"covered_{tag}"] = (
                    (scored["pts"] >= low) & (scored["pts"] <= high)
                ).astype(float)
            if method == "normal":
                scored["sigma"] = _normal_sigma(fitted, pred)
            if method == "negbin":
                scored["nb_dispersion"] = float(fitted["dispersion"])
            pieces.append(scored)
    if not pieces:
        raise ValueError("no probability test rows were scored")
    return pd.concat(pieces, ignore_index=True)


def reliability_table(
    frame: pd.DataFrame,
    prob_col: str,
    outcome_col: str,
    n_bins: int = N_RELIABILITY_BINS,
) -> pd.DataFrame:
    """Mean predicted probability and hit rate in equal-width bins."""
    work = frame.loc[:, [prob_col, outcome_col]].copy()
    work[prob_col] = pd.to_numeric(work[prob_col], errors="coerce")
    work[outcome_col] = pd.to_numeric(work[outcome_col], errors="coerce")
    work = work.dropna()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    work["bin"] = pd.cut(
        work[prob_col],
        bins=edges,
        include_lowest=True,
        right=True,
    )
    rows = []
    for interval, slice_ in work.groupby("bin", observed=False, sort=True):
        rows.append(
            {
                "bin": str(interval),
                "n": int(len(slice_)),
                "mean_pred": float(slice_[prob_col].mean()) if len(slice_) else np.nan,
                "mean_actual": (
                    float(slice_[outcome_col].mean()) if len(slice_) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def coverage_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of actual points inside each stored prediction interval."""
    rows = []
    for level in COVERAGE_LEVELS:
        tag = str(int(level * 100))
        column = f"covered_{tag}"
        if column not in frame.columns:
            raise ValueError(f"missing coverage column: {column}")
        covered = pd.to_numeric(frame[column], errors="coerce")
        rows.append(
            {
                "level": float(level),
                "n": int(covered.notna().sum()),
                "coverage": float(covered.mean()) if covered.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def paired_log_loss_difference(
    frame: pd.DataFrame,
    prob_a: str,
    prob_b: str,
    outcome_col: str,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, float | int]:
    """Log loss(a) minus log loss(b), resampled by game date."""
    work = frame.loc[:, ["game_date", outcome_col, prob_a, prob_b]].copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    work["loss_a"] = _row_log_loss(work[outcome_col], work[prob_a])
    work["loss_b"] = _row_log_loss(work[outcome_col], work[prob_b])
    grouped = work.groupby("game_date", as_index=False).agg(
        sum_a=("loss_a", "sum"),
        sum_b=("loss_b", "sum"),
        n=("loss_a", "size"),
    )
    loss_a = float(work["loss_a"].mean())
    loss_b = float(work["loss_b"].mean())
    dates = grouped["game_date"].to_numpy()
    sum_a = grouped["sum_a"].to_numpy()
    sum_b = grouped["sum_b"].to_numpy()
    counts = grouped["n"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = np.full(n_boot, np.nan)
    if len(dates):
        draws = rng.integers(0, len(dates), size=(n_boot, len(dates)))
        for index, picked in enumerate(draws):
            n = counts[picked].sum()
            diffs[index] = (sum_a[picked].sum() - sum_b[picked].sum()) / n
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


def score_probability_slice(
    frame: pd.DataFrame,
    prob_col: str,
    outcome_col: str,
    crps_col: str | None = "crps",
) -> dict[str, float | int]:
    """Log loss, Brier, and optional mean CRPS for one slice."""
    scored = {
        "n": int(len(frame)),
        "log_loss": log_loss(frame[outcome_col], frame[prob_col]),
        "brier": brier_score(frame[outcome_col], frame[prob_col]),
    }
    if crps_col is not None and crps_col in frame.columns:
        scored["crps"] = float(pd.to_numeric(frame[crps_col], errors="coerce").mean())
    else:
        scored["crps"] = float("nan")
    return scored


def metrics_by_probability_group(
    frame: pd.DataFrame,
    group: str,
    prob_col: str = "p_over_proxy",
    outcome_col: str = "over_proxy",
) -> pd.DataFrame:
    """Score one method inside each slice of a grouping column."""
    if group not in frame.columns:
        raise ValueError(f"unknown probability group: {group}")
    rows = []
    for value, slice_ in frame.groupby(group, dropna=False, sort=True):
        scored = score_probability_slice(slice_, prob_col, outcome_col)
        coverage = coverage_table(slice_)
        row = {"group": value, **scored}
        for _, cover in coverage.iterrows():
            row[f"coverage_{int(cover['level'] * 100)}"] = cover["coverage"]
        rows.append(row)
    return pd.DataFrame(rows)


def pick_probability_method(table: pd.DataFrame) -> str:
    """Keep the lowest log loss whose paired intervals beat both baselines."""
    needed = ("method", "log_loss", "vs_half_ci_high", "vs_last10_ci_high")
    missing = [name for name in needed if name not in table.columns]
    if missing:
        raise ValueError("pick table missing columns: " + ", ".join(missing))
    eligible = table.loc[
        table["vs_half_ci_high"].lt(0.0) & table["vs_last10_ci_high"].lt(0.0)
    ]
    pool = eligible if not eligible.empty else table
    ordered = pool.sort_values(["log_loss", "method"], kind="mergesort")
    return str(ordered.iloc[0]["method"])
