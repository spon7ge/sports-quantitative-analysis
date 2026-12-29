"""Unfitted points baselines from earlier games only."""

from __future__ import annotations

import pandas as pd

BASELINE_MODELS = (
    "season_pts_mean",
    "pts_mean_10",
    "season_min_x_ppm",
    "last5_min_x_ppm",
)
BASELINE_LABELS = {
    "season_pts_mean": "Season average points",
    "pts_mean_10": "Last-10 average points",
    "season_min_x_ppm": "Season minutes x season points per minute",
    "last5_min_x_ppm": "Last-5 minutes x season points per minute",
}


def add_baseline_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the four lagged point forecasts. Actual minutes are unused."""
    result = frame.copy()
    result["season_min_x_ppm"] = result["season_minutes"] * result["season_ppm"]
    result["last5_min_x_ppm"] = result["minutes_last5_mean"] * result["season_ppm"]
    return result


def diagnostic_actual_minutes(frame: pd.DataFrame) -> pd.DataFrame:
    """Minutes error and an actual-minutes rescore. Not a logged model."""
    result = pd.DataFrame(index=frame.index)
    result["minutes_error_season"] = frame["season_minutes"] - frame["minutes"]
    result["minutes_error_last5"] = frame["minutes_last5_mean"] - frame["minutes"]
    result["actual_min_x_ppm"] = frame["minutes"] * frame["season_ppm"]
    return result


def baseline_to_beat(score_table: pd.DataFrame) -> str:
    """Return the model with the lowest MAE."""
    ordered = score_table.sort_values(["mae", "model"], kind="mergesort")
    return str(ordered.iloc[0]["model"])
