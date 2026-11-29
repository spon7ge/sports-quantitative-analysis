"""Quantile scores, calibration, crossing, and interval sharpness."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from minutes_xgb.config import N_BOOT, QUANTILES, SEED
from minutes_xgb.paths import ensure_repo_on_path

ensure_repo_on_path()
from models.shared.metrics import (  # noqa: E402
    interval_coverage,
    paired_date_bootstrap,
    pinball_loss,
)
from models.shared.minutes_sampler import row_crps  # noqa: E402
from models.shared.quantile_offsets import row_mean_pinball  # noqa: E402

TAIL_KNOTS = (
    ("lower", 0.05),
    ("lower", 0.10),
    ("upper", 0.90),
    ("upper", 0.95),
)

QUANTILE_COLUMNS = tuple(f"q_{level:.2f}" for level in QUANTILES)

# Alpha is the excluded probability of the central interval.
WIS_INTERVALS = (
    (0.80, "q_0.40", "q_0.60"),
    (0.60, "q_0.30", "q_0.70"),
    (0.40, "q_0.20", "q_0.80"),
    (0.20, "q_0.10", "q_0.90"),
    (0.10, "q_0.05", "q_0.95"),
)


def _alpha(key: str) -> float:
    return float(str(key).split("_", 1)[1])


def score_predictions(
    y_true,
    preds: Mapping[str, np.ndarray],
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pinball loss per quantile and central interval coverage."""
    actual = np.asarray(y_true, dtype=float)
    pinball_rows = []
    for key, pred in preds.items():
        alpha = _alpha(key)
        pinball_rows.append(
            {
                "split": split,
                "quantile": alpha,
                "pinball": pinball_loss(actual, pred, alpha),
            }
        )
    coverage_rows = []
    for low, high, nominal in ((0.10, 0.90, 0.80), (0.05, 0.95, 0.90)):
        low_key, high_key = f"q_{low:.2f}", f"q_{high:.2f}"
        if low_key not in preds or high_key not in preds:
            continue
        coverage_rows.append(
            {
                "split": split,
                "interval": f"{nominal:.0%}",
                "coverage": interval_coverage(actual, preds[low_key], preds[high_key]),
                "target": nominal,
            }
        )
    return pd.DataFrame(pinball_rows), pd.DataFrame(coverage_rows)


def quantile_calibration(y_true, preds: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Share of outcomes at or below each predicted quantile."""
    actual = np.asarray(y_true, dtype=float)
    rows = []
    for key, pred in preds.items():
        alpha = _alpha(key)
        empirical = float(np.mean(actual <= np.asarray(pred, dtype=float)))
        rows.append(
            {
                "quantile": alpha,
                "target": alpha,
                "empirical": empirical,
                "delta": empirical - alpha,
            }
        )
    return pd.DataFrame(rows).sort_values("quantile").reset_index(drop=True)


def quantile_crossing(
    preds: Mapping[str, np.ndarray],
) -> tuple[int, int, pd.DataFrame]:
    """Count rows whose predicted quantiles are not increasing."""
    keys = sorted(preds, key=_alpha)
    grid = np.column_stack([np.asarray(preds[key], dtype=float) for key in keys])
    crossed = np.any(np.diff(grid, axis=1) < 0, axis=1)
    n_rows = int(len(crossed))
    n_crossed = int(crossed.sum())
    pair_rows = []
    for left, right in zip(keys, keys[1:]):
        pair_rows.append(
            {
                "lower": left,
                "upper": right,
                "crossing_rate": float(
                    np.mean(
                        np.asarray(preds[left], dtype=float)
                        > np.asarray(preds[right], dtype=float)
                    )
                ),
            }
        )
    return n_crossed, n_rows, pd.DataFrame(pair_rows)


def predicted_minute_tiers(
    y_true,
    preds: Mapping[str, np.ndarray],
    tiers: Mapping[str, Callable],
) -> pd.DataFrame:
    """Holdout pinball, coverage, and width inside predicted-q50 tiers."""
    predicted = np.asarray(preds["q_0.50"], dtype=float)
    actual = np.asarray(y_true, dtype=float)
    low_80 = np.asarray(preds["q_0.10"], dtype=float)
    high_80 = np.asarray(preds["q_0.90"], dtype=float)
    low_90 = np.asarray(preds["q_0.05"], dtype=float)
    high_90 = np.asarray(preds["q_0.95"], dtype=float)
    width_80 = high_80 - low_80
    width_90 = high_90 - low_90
    rows = []
    for name, rule in tiers.items():
        mask = np.asarray(rule(predicted), dtype=bool)
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append(
            {
                "tier": name,
                "n": n,
                "share": n / len(predicted),
                "pinball_q50": pinball_loss(actual[mask], predicted[mask], 0.50),
                "empirical_q50": float(np.mean(actual[mask] <= predicted[mask])),
                "coverage_80": interval_coverage(
                    actual[mask], low_80[mask], high_80[mask]
                ),
                "coverage_90": interval_coverage(
                    actual[mask], low_90[mask], high_90[mask]
                ),
                "mean_width_80": float(np.mean(width_80[mask])),
                "mean_width_90": float(np.mean(width_90[mask])),
            }
        )
    return pd.DataFrame(rows)


def holdout_point_distribution(name: str, y, preds: Mapping[str, np.ndarray]) -> dict:
    """q50 RMSE and CRPS from the trained quantile knots.

    CRPS is twice the mean pinball across those knots.
    """
    actual = np.asarray(y, dtype=float)
    levels = sorted(_alpha(key) for key in preds)
    grid = np.column_stack(
        [np.asarray(preds[f"q_{level:.2f}"], dtype=float) for level in levels]
    )
    q50 = np.asarray(preds["q_0.50"], dtype=float)
    return {
        "model": name,
        "rmse": float(np.sqrt(mean_squared_error(actual, q50))),
        "crps": float(np.mean(row_crps(actual, grid, np.asarray(levels)))),
    }


def tail_calibration_rows(name: str, y, preds: Mapping[str, np.ndarray]) -> list[dict]:
    """Lower tail is outcomes at or below the knot. Upper tail is above it."""
    actual = np.asarray(y, dtype=float)
    rows = []
    for side, level in TAIL_KNOTS:
        knot = np.asarray(preds[f"q_{level:.2f}"], dtype=float)
        if side == "lower":
            nominal = level
            empirical = float(np.mean(actual <= knot))
        else:
            nominal = 1.0 - level
            empirical = float(np.mean(actual > knot))
        rows.append(
            {
                "model": name,
                "side": side,
                "quantile": level,
                "nominal": nominal,
                "empirical": empirical,
                "delta": empirical - nominal,
            }
        )
    return rows


def interval_sharpness(y_true, preds: Mapping[str, np.ndarray]) -> pd.DataFrame:
    actual = np.asarray(y_true, dtype=float)
    rows = []
    for low, high, nominal in ((0.10, 0.90, 0.80), (0.05, 0.95, 0.90)):
        low_key, high_key = f"q_{low:.2f}", f"q_{high:.2f}"
        width = np.asarray(preds[high_key], dtype=float) - np.asarray(
            preds[low_key], dtype=float
        )
        rows.append(
            {
                "interval": f"{nominal:.0%}",
                "coverage": interval_coverage(actual, preds[low_key], preds[high_key]),
                "target": nominal,
                "mean_width": float(np.mean(width)),
                "median_width": float(np.median(width)),
            }
        )
    return pd.DataFrame(rows)


def interval_score(y, lower, upper, alpha: float) -> np.ndarray:
    """Gneiting interval score. ``alpha`` is the probability outside the band."""
    actual = np.asarray(y, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    below = actual < lo
    above = actual > hi
    return (
        width
        + (2.0 / alpha) * (lo - actual) * below
        + (2.0 / alpha) * (actual - hi) * above
    )


def wis_values(y, qmap: Mapping[str, np.ndarray]) -> np.ndarray:
    """Weighted interval score using the trained knots that are present."""
    actual = np.asarray(y, dtype=float)
    present = [
        (alpha, qmap[low], qmap[high])
        for alpha, low, high in WIS_INTERVALS
        if low in qmap and high in qmap
    ]
    total = 0.5 * np.abs(actual - np.asarray(qmap["q_0.50"], dtype=float))
    for alpha, lower, upper in present:
        total = total + (alpha / 2.0) * interval_score(actual, lower, upper, alpha)
    return total / (len(present) + 0.5)


def interval_stats(y, qmap: Mapping[str, np.ndarray], low: float, high: float) -> dict:
    low_key, high_key = f"q_{low:.2f}", f"q_{high:.2f}"
    if low_key not in qmap or high_key not in qmap:
        return {"cov": np.nan, "width_mean": np.nan, "width_median": np.nan}
    width = np.asarray(qmap[high_key], dtype=float) - np.asarray(
        qmap[low_key], dtype=float
    )
    return {
        "cov": interval_coverage(y, qmap[low_key], qmap[high_key]),
        "width_mean": float(np.mean(width)),
        "width_median": float(np.median(width)),
    }


def _column_values_match(name: str, left: pd.Series, right: pd.Series) -> bool:
    if name == "game_date":
        left_dates = pd.to_datetime(left).astype("datetime64[ns]")
        right_dates = pd.to_datetime(right).astype("datetime64[ns]")
        return bool(left_dates.equals(right_dates))
    return np.array_equal(
        left.to_numpy(dtype=float),
        right.to_numpy(dtype=float),
        equal_nan=True,
    )


def align_holdout_features(reference, source, feature_names) -> pd.DataFrame:
    """Attach source features to reference player-games without imputing.

    The result keeps the reference row order. ``starting`` and ``min_lag_1``
    are required alongside ``feature_names``. A missing player-game, or a
    different ``game_date`` or ``minutes`` value, raises.
    """
    requested = list(dict.fromkeys([*feature_names, "starting", "min_lag_1"]))
    absent = [name for name in requested if name not in source.columns]
    if absent:
        raise ValueError(f"missing {', '.join(absent)}")
    keys = ("game_id", "player_id")
    checks = ("game_date", "minutes")
    for label, frame in (("reference", reference), ("source", source)):
        missing = [name for name in (*keys, *checks) if name not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing {', '.join(missing)}")
    bring = [*keys, *checks]
    bring.extend(name for name in requested if name not in bring)
    aligned = reference.merge(
        source.loc[:, bring],
        on=list(keys),
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("", "_source"),
    )
    if not bool(aligned["_merge"].eq("both").all()):
        raise ValueError("missing reference key")
    for name in checks:
        if not _column_values_match(name, aligned[name], aligned[f"{name}_source"]):
            raise ValueError(f"{name} differs")
    output = reference.copy()
    for name in requested:
        if name in keys:
            continue
        column = f"{name}_source" if name in reference.columns else name
        output[name] = aligned[column].to_numpy()
    return output


def _finite_vector(values, name: str, n: int) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.shape[0] != n or not np.isfinite(vector).all():
        raise ValueError(name)
    return vector


def _forecast_columns(
    preds: Mapping[str, np.ndarray],
    n: int,
    label: str,
) -> dict[str, np.ndarray]:
    if not isinstance(preds, Mapping):
        raise ValueError(f"{label} quantiles")
    missing = [column for column in QUANTILE_COLUMNS if column not in preds]
    if missing:
        raise ValueError(f"{label} missing {', '.join(missing)}")
    return {
        column: _finite_vector(preds[column], f"{label} {column}", n)
        for column in QUANTILE_COLUMNS
    }


def _q50_pinball(actual: np.ndarray, preds: Mapping[str, np.ndarray]) -> np.ndarray:
    """Row q50 pinball from the shared grid pinball helper."""
    median = np.asarray(preds["q_0.50"], dtype=float).reshape(-1, 1)
    return row_mean_pinball(actual, median, np.asarray([0.50]))


def _slice_metrics(slice_name: str, model_name: str, actual, preds) -> dict:
    if len(actual) == 0:
        return {"slice": slice_name, "model": model_name, "n": 0}
    pinball, coverage = score_predictions(actual, preds, slice_name)
    point = holdout_point_distribution(model_name, actual, preds)
    sharpness = interval_sharpness(actual, preds)
    row = {
        "slice": slice_name,
        "model": model_name,
        "n": int(len(actual)),
    }
    for item in pinball.itertuples(index=False):
        level = int(round(float(item.quantile) * 100))
        row[f"pinball_q{level:02d}"] = float(item.pinball)
    row["rmse"] = point["rmse"]
    row["crps"] = point["crps"]
    row["wis"] = float(np.mean(wis_values(actual, preds)))
    covered = {
        str(item.interval): float(item.coverage)
        for item in coverage.itertuples(index=False)
    }
    row["coverage_80"] = covered["80%"]
    row["coverage_90"] = covered["90%"]
    row["coverage_80_gap"] = row["coverage_80"] - 0.80
    row["coverage_90_gap"] = row["coverage_90"] - 0.90
    for item in sharpness.itertuples(index=False):
        band = "80" if item.interval == "80%" else "90"
        row[f"mean_width_{band}"] = float(item.mean_width)
        row[f"median_width_{band}"] = float(item.median_width)
    return row


def _bootstrap_table(
    actual,
    dates,
    left,
    right,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    scores = (
        ("pinball_q50", _q50_pinball(actual, left), _q50_pinball(actual, right)),
        ("wis", wis_values(actual, left), wis_values(actual, right)),
    )
    rows = []
    for metric, score_a, score_b in scores:
        interval = paired_date_bootstrap(
            score_a,
            score_b,
            dates,
            n_boot=n_boot,
            seed=seed,
        )
        rows.append({"metric": metric, **interval})
    return pd.DataFrame(rows)


def compare_calibrated_forecasts(
    y,
    dates,
    starting,
    left,
    right,
    *,
    left_name: str = "left",
    right_name: str = "right",
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Compare two calibrated forecasts on the same player-games.

    Bootstrap differences are the right forecast minus the left forecast.
    Coverage gaps are each model's coverage minus the 80% or 90% target.
    """
    actual = np.asarray(y, dtype=float).reshape(-1)
    if actual.size == 0 or not np.isfinite(actual).all():
        raise ValueError("y")
    n = int(actual.shape[0])
    date_values = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    if len(date_values) != n or bool(date_values.isna().any()):
        raise ValueError("dates")
    role = np.asarray(starting).reshape(-1)
    if role.shape[0] != n:
        raise ValueError("starting")
    left_map = _forecast_columns(left, n, "left")
    right_map = _forecast_columns(right, n, "right")
    rows = []
    for slice_name, role_value in (
        ("Overall", None),
        ("Starters", 1),
        ("Bench", 0),
    ):
        mask = np.ones(n, dtype=bool) if role_value is None else role == role_value
        for model_name, preds in ((left_name, left_map), (right_name, right_map)):
            part = {key: values[mask] for key, values in preds.items()}
            rows.append(_slice_metrics(slice_name, model_name, actual[mask], part))
    return {
        "metrics": pd.DataFrame(rows),
        "bootstrap": _bootstrap_table(
            actual,
            date_values,
            left_map,
            right_map,
            int(n_boot),
            int(seed),
        ),
    }
