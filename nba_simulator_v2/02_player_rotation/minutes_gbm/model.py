"""One LightGBM quantile regressor per level, sorted so the levels never cross."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from minutes_gbm.config import LGB_PARAMS, MAX_MINUTES, QUANTILES


def fit_quantiles(features: np.ndarray, minutes: np.ndarray, params: dict | None = None) -> list[LGBMRegressor]:
    if len(features) != len(minutes):
        raise ValueError(f"{len(features)} feature rows for {len(minutes)} targets")
    if len(features) < 100:
        raise ValueError(f"quantile fit needs at least 100 rows, found {len(features)}")
    settings = {**LGB_PARAMS, **(params or {})}
    models = []
    for level in QUANTILES:
        model = LGBMRegressor(objective="quantile", alpha=level, **settings)
        model.fit(features, minutes)
        models.append(model)
    return models


def predict_quantiles(models: list[LGBMRegressor], features: np.ndarray) -> np.ndarray:
    raw = np.column_stack([model.predict(features) for model in models])
    return np.sort(np.clip(raw, 0.0, MAX_MINUTES), axis=1)
