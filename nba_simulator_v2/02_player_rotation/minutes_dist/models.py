"""Played-minutes quantiles plus the two probabilities that wrap them."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, QuantileRegressor

from minutes_dist.config import LGB_PARAMS, LINEAR_MAX_ROWS, MAX_MINUTES, QUANTILES, SEED
from minutes_dist.distribution import mixture_quantiles
from minutes_dist.features import MODEL_FEATURES, load_registry


def assert_feature_registry(features: tuple[str, ...] = MODEL_FEATURES) -> None:
    allowed = {row["name"] for row in load_registry() if row["allowed"]}
    blocked = [feature for feature in features if feature not in allowed]
    if blocked:
        raise ValueError(f"model features are not marked allowed in the registry: {blocked}")


def _matrix(frame: pd.DataFrame, medians: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    values = frame.loc[:, list(MODEL_FEATURES)].to_numpy(dtype=float)
    if medians is None:
        medians = np.nanmedian(values, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
    missing = np.isnan(values)
    if missing.any():
        values = values.copy()
        values[missing] = np.take(medians, np.where(missing)[1])
    return values, np.asarray(medians, dtype=float)


def _scale_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = values.mean(axis=0)
    spread = values.std(axis=0)
    spread = np.where(spread < 1e-6, 1.0, spread)
    return (values - center) / spread, center, spread


def _fit_probability(values: np.ndarray, target: np.ndarray) -> dict:
    if len(values) < 20:
        raise ValueError(f"probability model needs at least 20 rows, found {len(values)}")
    if np.unique(target).size < 2:
        return {"kind": "constant", "value": float(np.mean(target))}
    scaled, center, spread = _scale_fit(values)
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    model.fit(scaled, target.astype(int))
    return {"kind": "logit", "model": model, "center": center, "spread": spread}


def _predict_probability(bundle: dict, values: np.ndarray) -> np.ndarray:
    if bundle["kind"] == "constant":
        return np.full(len(values), bundle["value"], dtype=float)
    scaled = (values - bundle["center"]) / bundle["spread"]
    return bundle["model"].predict_proba(scaled)[:, 1]


def fit_bundle(train: pd.DataFrame, family: str) -> dict:
    """Fit P(plays), P(short | plays), and conditional minute quantiles on `train` only."""
    assert_feature_registry()
    if family not in {"lightgbm", "linear"}:
        raise ValueError(f"unknown family {family}")
    ordered = train.sort_values(["game_date", "game_id", "player_id"], kind="mergesort")
    features, medians = _matrix(ordered)
    played = ordered["minutes"].to_numpy(dtype=float) > 0
    plays = _fit_probability(features, played.astype(float))
    if int(played.sum()) < 50:
        raise ValueError(f"{family} quantile fit has only {int(played.sum())} played rows")
    short_target = ordered["minutes"].to_numpy(dtype=float) <= ordered["short_threshold"].to_numpy(dtype=float)
    short = _fit_probability(features[played], short_target[played].astype(float))
    quantile_models = _fit_quantiles(ordered.loc[played], features[played], family)
    return {
        "family": family,
        "medians": medians,
        "plays": plays,
        "short": short,
        "quantiles": quantile_models,
    }


class _ScaledLinear:
    """QuantileRegressor on standardized inputs. Predictions stay in minutes."""

    def __init__(self, model: QuantileRegressor, center: np.ndarray, spread: np.ndarray) -> None:
        self.model = model
        self.center = center
        self.spread = spread

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict((features - self.center) / self.spread)


def _fit_quantiles(played_frame: pd.DataFrame, features: np.ndarray, family: str) -> list:
    target = played_frame["minutes"].to_numpy(dtype=float)
    if family == "linear" and len(played_frame) > LINEAR_MAX_ROWS:
        features = features[-LINEAR_MAX_ROWS:]
        target = target[-LINEAR_MAX_ROWS:]
    design = features
    center = spread = None
    if family == "linear":
        design, center, spread = _scale_fit(features)
    models = []
    for level in QUANTILES:
        if family == "lightgbm":
            model = LGBMRegressor(objective="quantile", alpha=level, **LGB_PARAMS)
            model.fit(features, target)
            models.append(model)
        else:
            model = QuantileRegressor(quantile=level, alpha=1e-4, solver="highs")
            model.fit(design, target)
            models.append(_ScaledLinear(model, center, spread))
    return models


def predict_mixture(bundle: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    features, _ = _matrix(frame, bundle["medians"])
    p_plays = np.clip(_predict_probability(bundle["plays"], features), 0.0, 1.0)
    p_short = np.clip(_predict_probability(bundle["short"], features), 0.0, 1.0)
    conditional = np.column_stack([model.predict(features) for model in bundle["quantiles"]])
    conditional = np.sort(np.clip(conditional, 0.0, MAX_MINUTES), axis=1)
    quantiles = mixture_quantiles(
        p0=1.0 - p_plays,
        p_short_given_plays=p_short,
        threshold=frame["short_threshold"].to_numpy(dtype=float),
        conditional_quantiles=conditional,
    )
    return {
        "p_plays": p_plays,
        "p0": 1.0 - p_plays,
        "p_short_given_plays": p_short,
        "p_low": p_plays * p_short,
        "conditional": conditional,
        "quantiles": quantiles,
    }


def calibrate_probabilities(
    p0_cal: np.ndarray,
    played_cal: np.ndarray,
    p_short_cal: np.ndarray,
    short_cal: np.ndarray,
    p0_target: np.ndarray,
    p_short_target: np.ndarray,
    p_plays_target: np.ndarray,
) -> dict[str, np.ndarray]:
    """Isotonic maps fit on the calibration window. Too-small samples are left unchanged."""
    p0 = _isotonic(p0_cal, 1.0 - played_cal, p0_target)
    p_short = _isotonic(p_short_cal, short_cal, p_short_target)
    p0 = np.clip(p0, 0.0, 1.0)
    p_short = np.clip(p_short, 0.0, 1.0)
    p_plays = np.clip(1.0 - p0, 0.0, 1.0)
    # Keep the played probability consistent with the calibrated atom at zero.
    del p_plays_target
    return {"p0": p0, "p_plays": p_plays, "p_short_given_plays": p_short, "p_low": p_plays * p_short}


def _isotonic(pred_cal: np.ndarray, outcome_cal: np.ndarray, pred_target: np.ndarray) -> np.ndarray:
    pred_cal = np.asarray(pred_cal, dtype=float)
    outcome_cal = np.asarray(outcome_cal, dtype=float)
    pred_target = np.asarray(pred_target, dtype=float)
    if len(pred_cal) < 40 or np.unique(outcome_cal).size < 2 or np.unique(np.round(pred_cal, 5)).size < 3:
        return pred_target
    model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    model.fit(pred_cal, outcome_cal)
    return model.predict(pred_target)
