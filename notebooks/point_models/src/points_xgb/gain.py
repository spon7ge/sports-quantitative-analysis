"""Kalman-gain summaries for the points state layer."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

_TIER_LABELS = ("0-9", "10-29", "30-59", "60+")


def _validate_trace(
    trace: pd.DataFrame,
    *,
    caller: str,
    numeric: Iterable[str] = (),
    other: Iterable[str] = (),
) -> None:
    required = set(numeric) | set(other)
    missing = required - set(trace.columns)
    if missing:
        raise ValueError(f"missing {caller} columns: {sorted(missing)}")
    if trace.empty:
        raise ValueError(f"{caller} trace must not be empty")
    for column in numeric:
        if not pd.api.types.is_numeric_dtype(trace[column]):
            raise ValueError(f"{caller} column {column!r} must be numeric")
        values = trace[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{caller} column {column!r} must contain finite values")
    for column in other:
        if trace[column].isna().any():
            raise ValueError(f"{caller} column {column!r} must not contain null values")


def _validate_boolean(trace: pd.DataFrame, column: str, *, caller: str) -> None:
    if not pd.api.types.is_bool_dtype(trace[column]):
        raise ValueError(f"{caller} column {column!r} must be boolean")


def _sample_sd(values: pd.Series | np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.std(array, ddof=1)) if len(array) > 1 else float("nan")


def _standard_error(sd: float, n: int) -> float:
    return sd / np.sqrt(n) if n > 1 else float("nan")


def games_played_tier(games: pd.Series) -> pd.Categorical:
    """Assign pregame experience counts to deployment-reporting tiers."""
    numeric = pd.to_numeric(games, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.equal(values, np.floor(values)).all()
    ):
        raise ValueError("games must contain finite non-negative integers")
    return pd.cut(
        numeric,
        bins=[-1, 9, 29, 59, np.inf],
        labels=_TIER_LABELS,
    )


def _group_records(
    frame: pd.DataFrame,
    group_column: str,
    metric_column: str,
    metric_name: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for group, subset in frame.groupby(group_column, observed=True, sort=True):
        values = subset[metric_column].to_numpy(dtype=float)
        sd = _sample_sd(values)
        records.append(
            {
                group_column: group,
                "n": len(subset),
                metric_name: float(np.mean(values)),
                f"{metric_name}_sd": sd,
                f"{metric_name}_se": _standard_error(sd, len(subset)),
            }
        )
    return records


def _gain_frame(
    frame: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    records = _group_records(
        frame,
        group_column,
        "kalman_gain",
        "mean_gain",
    )
    result = pd.DataFrame.from_records(records)
    return result.rename(
        columns={
            "mean_gain_sd": "gain_sd",
            "mean_gain_se": "gain_se",
        }
    )


def gain_summary(
    trace: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize Kalman gain and flag unexplained non-boundary jumps."""
    caller = "gain_summary"
    _validate_trace(
        trace,
        caller=caller,
        numeric=("games_in_model_before", "kalman_gain"),
        other=("season_boundary",),
    )
    if ((trace["kalman_gain"] < 0) | (trace["kalman_gain"] > 1)).any():
        raise ValueError(f"{caller} kalman_gain must be in [0, 1]")
    _validate_boolean(trace, "season_boundary", caller=caller)

    frame = trace.copy()
    frame["games_tier"] = games_played_tier(frame["games_in_model_before"])
    by_tier = _gain_frame(frame, "games_tier")

    frame["games_quantile"] = pd.qcut(
        frame["games_in_model_before"],
        q=20,
        labels=False,
        duplicates="drop",
    )
    if frame["games_quantile"].isna().any():
        raise ValueError("gain_summary cannot form games quantiles")
    fine_records: list[dict[str, object]] = []
    for quantile, subset in frame.groupby(
        "games_quantile",
        observed=True,
        sort=True,
    ):
        non_boundary = subset.loc[~subset["season_boundary"]]
        gain_sd = _sample_sd(subset["kalman_gain"])
        non_boundary_sd = _sample_sd(non_boundary["kalman_gain"])
        fine_records.append(
            {
                "games_quantile": int(quantile),
                "n": len(subset),
                "games_min": int(subset["games_in_model_before"].min()),
                "games_max": int(subset["games_in_model_before"].max()),
                "mean_gain": float(subset["kalman_gain"].mean()),
                "gain_sd": gain_sd,
                "gain_se": _standard_error(gain_sd, len(subset)),
                "season_boundary_n": int(subset["season_boundary"].sum()),
                "non_boundary_n": len(non_boundary),
                "non_boundary_mean_gain": (
                    float(non_boundary["kalman_gain"].mean())
                    if not non_boundary.empty
                    else float("nan")
                ),
                "non_boundary_gain_se": _standard_error(
                    non_boundary_sd,
                    len(non_boundary),
                ),
            }
        )
    by_games = pd.DataFrame.from_records(fine_records)
    by_games["gain_jump"] = by_games["non_boundary_mean_gain"].diff()
    previous_se = by_games["non_boundary_gain_se"].shift()
    by_games["gain_jump_se"] = np.sqrt(
        by_games["non_boundary_gain_se"] ** 2 + previous_se**2
    )
    by_games["unexplained_jump_flag"] = (
        by_games["gain_jump"] > 2.0 * by_games["gain_jump_se"]
    )
    by_boundary = _gain_frame(frame, "season_boundary")
    return by_tier, by_games, by_boundary
