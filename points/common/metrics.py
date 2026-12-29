"""Scoring metrics for comparable points-model runs.

MAE, bias, and RMSE can be sliced by season, month, or lagged minutes
group. Paired MAE differences use a date-resampled 95% interval.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RUNS_COLUMNS = (
    "run_id",
    "created_at",
    "model",
    "fold_id",
    "test_season",
    "split",
    "slice_type",
    "slice_value",
    "n",
    "mae",
    "bias",
    "rmse",
    "baseline_model",
    "mae_diff",
    "mae_diff_ci_low",
    "mae_diff_ci_high",
    "notes",
)
MINUTES_GROUP_CUTS = (20.0, 30.0)


def score_predictions(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float | int]:
    """MAE, bias, and RMSE for one aligned prediction vector."""
    actual_v = pd.to_numeric(actual, errors="coerce")
    pred_v = pd.to_numeric(predicted, errors="coerce")
    mask = actual_v.notna() & pred_v.notna()
    err = pred_v.loc[mask] - actual_v.loc[mask]
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "mae": np.nan, "bias": np.nan, "rmse": np.nan}
    return {
        "n": n,
        "mae": float(err.abs().mean()),
        "bias": float(err.mean()),
        "rmse": float(np.sqrt((err**2).mean())),
    }


def minutes_group(season_minutes: pd.Series) -> pd.Series:
    """Lagged season-minute groups. Actual minutes are not used."""
    values = pd.to_numeric(season_minutes, errors="coerce")
    group = pd.Series(pd.NA, index=values.index, dtype="string")
    group = group.mask(values < MINUTES_GROUP_CUTS[0], "under_20")
    group = group.mask(
        values.ge(MINUTES_GROUP_CUTS[0]) & values.lt(MINUTES_GROUP_CUTS[1]),
        "20_to_30",
    )
    group = group.mask(values.ge(MINUTES_GROUP_CUTS[1]), "30_plus")
    return group


def _with_slice_columns(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    work["month"] = work["game_date"].dt.strftime("%Y-%m")
    if "season_minutes" in work.columns:
        work["minutes_group"] = minutes_group(work["season_minutes"])
    return work


def metrics_by_group(
    frame: pd.DataFrame,
    pred_col: str,
    group: str,
    actual_col: str = "pts",
) -> pd.DataFrame:
    """Score one prediction column inside each slice."""
    work = _with_slice_columns(frame)
    if group not in work.columns:
        raise ValueError(f"unknown metric group: {group}")
    rows = []
    for value, slice_ in work.groupby(group, dropna=False, sort=True):
        scored = score_predictions(slice_[actual_col], slice_[pred_col])
        rows.append({"group": value, **scored})
    return pd.DataFrame(rows)


def paired_mae_difference(
    frame: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    actual_col: str = "pts",
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, float | int]:
    """MAE(a) minus MAE(b), with a 95% interval resampled by game date."""
    work = frame.loc[
        :,
        ["game_date", actual_col, pred_a, pred_b],
    ].copy()
    work["game_date"] = pd.to_datetime(work["game_date"])
    work["abs_a"] = (work[pred_a] - work[actual_col]).abs()
    work["abs_b"] = (work[pred_b] - work[actual_col]).abs()
    grouped = work.groupby("game_date", as_index=False).agg(
        sum_a=("abs_a", "sum"),
        sum_b=("abs_b", "sum"),
        n=("abs_a", "size"),
    )
    mae_a = float(work["abs_a"].mean())
    mae_b = float(work["abs_b"].mean())
    dates = grouped["game_date"].to_numpy()
    sum_a = grouped["sum_a"].to_numpy()
    sum_b = grouped["sum_b"].to_numpy()
    counts = grouped["n"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = np.full(n_boot, np.nan)
    if len(dates):
        draws = rng.integers(0, len(dates), size=(n_boot, len(dates)))
        for i, picked in enumerate(draws):
            n = counts[picked].sum()
            diffs[i] = (sum_a[picked].sum() - sum_b[picked].sum()) / n
    finite = diffs[np.isfinite(diffs)]
    if finite.size:
        low, high = np.quantile(finite, [0.025, 0.975])
    else:
        low, high = np.nan, np.nan
    return {
        "n": int(len(work)),
        "n_dates": int(len(dates)),
        "mae_a": mae_a,
        "mae_b": mae_b,
        "mae_diff": mae_a - mae_b,
        "ci_low": float(low),
        "ci_high": float(high),
    }


def empty_runs_table() -> pd.DataFrame:
    return pd.DataFrame(columns=list(RUNS_COLUMNS))


def save_runs_table(frame: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = [column for column in RUNS_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("runs table missing columns: " + ", ".join(missing))
    frame.loc[:, list(RUNS_COLUMNS)].to_csv(path, index=False)
    return path


RUN_KEY = (
    "model",
    "fold_id",
    "test_season",
    "split",
    "slice_type",
    "slice_value",
    "baseline_model",
)


def upsert_runs(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Replace rows with the same model, fold, and slice. Keep other runs."""
    left = existing.copy() if not existing.empty else empty_runs_table()
    right = incoming.copy()
    for frame in (left, right):
        missing = [column for column in RUNS_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError("runs table missing columns: " + ", ".join(missing))
        frame["baseline_model"] = frame["baseline_model"].fillna("").astype(str)
    if left.empty:
        return right.loc[:, list(RUNS_COLUMNS)].reset_index(drop=True)
    left_key = left.loc[:, list(RUN_KEY)].astype(str).agg("|".join, axis=1)
    right_key = set(right.loc[:, list(RUN_KEY)].astype(str).agg("|".join, axis=1))
    kept = left.loc[~left_key.isin(right_key)]
    combined = pd.concat([kept, right], ignore_index=True)
    return combined.loc[:, list(RUNS_COLUMNS)].reset_index(drop=True)
