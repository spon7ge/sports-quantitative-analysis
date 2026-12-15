from collections.abc import Iterable

import numpy as np
import pandas as pd


def finite_number(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def unique_labels(labels: pd.Index, name: str) -> None:
    if not labels.is_unique or labels.hasnans:
        raise ValueError(f"{name} labels must be unique and nonmissing")


def positions_frame(positions: pd.DataFrame, columns: Iterable[str]) -> None:
    if not isinstance(positions, pd.DataFrame) or positions.empty:
        raise ValueError("positions must be a nonempty pandas DataFrame")
    unique_labels(positions.index, "positions")
    missing = [column for column in columns if column not in positions.columns]
    if missing:
        raise ValueError(f"positions is missing columns: {', '.join(missing)}")


def float_column(
    positions: pd.DataFrame, column: str, *, allow_missing: bool = False
) -> pd.Series:
    try:
        values = pd.to_numeric(positions[column], errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{column} must contain real numbers") from error
    present = values.dropna() if allow_missing else values
    if not np.isfinite(present.to_numpy()).all():
        raise ValueError(f"{column} must contain finite real numbers")
    return values


def label_column(positions: pd.DataFrame, column: str) -> pd.Series:
    if positions[column].isna().any():
        raise ValueError(f"{column} must be set on every position")
    return positions[column]
