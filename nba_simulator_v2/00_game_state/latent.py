"""Independent normal shocks. The scales are not calibrated in this stage."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models import MarketTargets


def sample_latent(
    targets: MarketTargets,
    n: int,
    seed: int,
    tempo_scale: float = 1.0,
    home_shock_scale: float = 1.0,
    away_shock_scale: float = 1.0,
) -> pd.DataFrame:
    """Draw tempo, home_shock, and away_shock as independent N(0, scale) columns.

    The generator is ``np.random.Generator(np.random.PCG64(seed))``. Column
    order of the draws is tempo, then home_shock, then away_shock. Stage 3
    calibrates the scales; values on ``targets`` do not.
    """
    if not isinstance(targets, MarketTargets):
        raise TypeError("targets must be MarketTargets")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    tempo_sd = _scale(tempo_scale, "tempo_scale")
    home_sd = _scale(home_shock_scale, "home_shock_scale")
    away_sd = _scale(away_shock_scale, "away_shock_scale")
    generator = np.random.Generator(np.random.PCG64(seed))
    return pd.DataFrame(
        {
            "draw_id": np.arange(n, dtype=int),
            "tempo": generator.normal(0.0, tempo_sd, size=n),
            "home_shock": generator.normal(0.0, home_sd, size=n),
            "away_shock": generator.normal(0.0, away_sd, size=n),
        }
    )


def _scale(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number
