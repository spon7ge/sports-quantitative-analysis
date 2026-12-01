"""Boundary checks shared by snapshots and the proxy line."""

from __future__ import annotations

import math


def is_missing(value: object) -> bool:
    """True for None, pandas NA, and NaN. False for ordinary numbers."""
    if value is None or type(value).__name__ == "NAType":
        return True
    if isinstance(value, bool) or isinstance(value, str):
        return False
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isnan(number)


def require_finite(value: object, name: str) -> float:
    if is_missing(value) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number
