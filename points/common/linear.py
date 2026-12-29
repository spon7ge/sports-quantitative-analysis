"""Walk-forward linear models for minutes, scoring rate, and points.

Clip bounds, fill values, and scalers are fit on training rows only.
Ridge, LASSO, and Elastic Net pick alpha on the last training season.
Holdout seasons stay closed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from points.common.data import assert_dev_only
from points.common.splits import assert_train_before_test

LINEAR_ESTIMATORS = ("ols", "ridge", "lasso", "elastic_net")
POINTS_BASELINE = "last5_min_x_ppm"
MINUTES_BASELINE = "minutes_last5_mean"
CLIP_QUANTILES = (0.01, 0.99)
DEFAULT_ALPHAS = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
DEFAULT_L1_RATIOS = (0.2, 0.5, 0.8)
MISSING_SUFFIX = "_missing"
MAX_ITER = 20_000


def last_training_season(train_seasons: Sequence[str]) -> str:
    """Return the latest training season, used only to pick alpha."""
    seasons = [str(season) for season in train_seasons]
    if not seasons:
        raise ValueError("training seasons are required")
    return max(seasons)


def missing_flag_name(feature: str) -> str:
    return f"{feature}{MISSING_SUFFIX}"


class TrainPreprocessor:
    """Impute, clip, and standardize from one training slice."""

    def __init__(
        self,
        features: Sequence[str],
        clip_quantiles: tuple[float, float] = CLIP_QUANTILES,
    ) -> None:
        self.features = tuple(features)
        self.clip_quantiles = clip_quantiles
        self.fill_values: dict[str, float] = {}
        self.clip_low: dict[str, float] = {}
        self.clip_high: dict[str, float] = {}
        self.center: dict[str, float] = {}
        self.scale: dict[str, float] = {}
        self.output_features: tuple[str, ...] = ()

    def fit(self, frame: pd.DataFrame) -> TrainPreprocessor:
        missing = [name for name in self.features if name not in frame.columns]
        if missing:
            raise ValueError("preprocessor missing columns: " + ", ".join(missing))
        filled = self._raw_numeric(frame)
        flags = self._missing_flags(frame)
        self.fill_values = {}
        self.clip_low = {}
        self.clip_high = {}
        self.center = {}
        self.scale = {}
        low_q, high_q = self.clip_quantiles
        for name in self.features:
            values = filled[name]
            median = float(values.median()) if values.notna().any() else 0.0
            self.fill_values[name] = median
            imputed = values.fillna(median)
            self.clip_low[name] = float(imputed.quantile(low_q))
            self.clip_high[name] = float(imputed.quantile(high_q))
            clipped = imputed.clip(self.clip_low[name], self.clip_high[name])
            self.center[name] = float(clipped.mean())
            std = float(clipped.std(ddof=0))
            self.scale[name] = std if std > 0 else 1.0
        for name in flags.columns:
            values = flags[name]
            self.center[name] = float(values.mean())
            std = float(values.std(ddof=0))
            self.scale[name] = std if std > 0 else 1.0
        self.output_features = (*self.features, *tuple(flags.columns))
        return self

    def impute(self, frame: pd.DataFrame) -> pd.DataFrame:
        self._require_fit()
        filled = self._raw_numeric(frame)
        out = pd.DataFrame(index=frame.index)
        for name in self.features:
            out[name] = filled[name].fillna(self.fill_values[name])
            out[missing_flag_name(name)] = filled[name].isna().astype(float)
        return out

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        imputed = self.impute(frame)
        out = pd.DataFrame(index=frame.index)
        for name in self.features:
            clipped = imputed[name].clip(self.clip_low[name], self.clip_high[name])
            out[name] = (clipped - self.center[name]) / self.scale[name]
        for name in self.features:
            flag = missing_flag_name(name)
            out[flag] = (imputed[flag] - self.center[flag]) / self.scale[flag]
        return out.loc[:, list(self.output_features)]

    def _raw_numeric(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [name for name in self.features if name not in frame.columns]
        if missing:
            raise ValueError("preprocessor missing columns: " + ", ".join(missing))
        return frame.loc[:, list(self.features)].apply(
            pd.to_numeric,
            errors="coerce",
        )

    def _missing_flags(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw_numeric(frame)
        flags = pd.DataFrame(index=frame.index)
        for name in self.features:
            flags[missing_flag_name(name)] = raw[name].isna().astype(float)
        return flags

    def _require_fit(self) -> None:
        if not self.fill_values:
            raise ValueError("preprocessor has not been fit")


def _make_estimator(
    estimator: str,
    alpha: float | None = None,
    l1_ratio: float | None = None,
):
    if estimator not in LINEAR_ESTIMATORS:
        raise ValueError(f"unknown linear estimator: {estimator}")
    if estimator == "ols":
        return LinearRegression()
    if alpha is None:
        raise ValueError(f"{estimator} needs an alpha")
    if estimator == "ridge":
        return Ridge(alpha=float(alpha))
    if estimator == "lasso":
        return Lasso(alpha=float(alpha), max_iter=MAX_ITER)
    return ElasticNet(
        alpha=float(alpha),
        l1_ratio=0.5 if l1_ratio is None else float(l1_ratio),
        max_iter=MAX_ITER,
    )


def _weights(frame: pd.DataFrame, sample_weight_col: str | None) -> np.ndarray | None:
    if sample_weight_col is None:
        return None
    if sample_weight_col not in frame.columns:
        raise ValueError(f"missing sample weight column: {sample_weight_col}")
    weights = pd.to_numeric(frame[sample_weight_col], errors="coerce").to_numpy()
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("sample weights must be finite and non-negative")
    if float(weights.sum()) <= 0:
        raise ValueError("sample weights must sum to a positive value")
    return weights


def _mae(
    actual: pd.Series,
    predicted: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    err = np.abs(np.asarray(predicted, dtype=float) - actual.to_numpy(dtype=float))
    if weights is None:
        return float(err.mean())
    return float(np.average(err, weights=weights))


def _fit_predict(
    train: pd.DataFrame,
    apply: pd.DataFrame,
    features: Sequence[str],
    target: str,
    estimator: str,
    alpha: float | None,
    l1_ratio: float | None,
    sample_weight_col: str | None,
) -> tuple[TrainPreprocessor, object, np.ndarray]:
    prep = TrainPreprocessor(features).fit(train)
    model = _make_estimator(estimator, alpha=alpha, l1_ratio=l1_ratio)
    x_train = prep.transform(train)
    y_train = pd.to_numeric(train[target], errors="coerce")
    if y_train.isna().any():
        raise ValueError(f"training target {target} has missing values")
    weights = _weights(train, sample_weight_col)
    model.fit(x_train, y_train, sample_weight=weights)
    predicted = np.asarray(model.predict(prep.transform(apply)), dtype=float)
    return prep, model, predicted


def _candidate_params(
    estimator: str,
    alphas: Sequence[float],
    l1_ratios: Sequence[float],
) -> list[tuple[float | None, float | None]]:
    if estimator == "ols":
        return [(None, None)]
    if estimator == "elastic_net":
        return [(float(alpha), float(ratio)) for alpha in alphas for ratio in l1_ratios]
    return [(float(alpha), None) for alpha in alphas]


def select_hyperparameters(
    train: pd.DataFrame,
    features: Sequence[str],
    target: str,
    estimator: str,
    sample_weight_col: str | None = None,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    l1_ratios: Sequence[float] = DEFAULT_L1_RATIOS,
) -> dict[str, float | str | None]:
    """Pick alpha on the last training season. Earlier seasons fit the model."""
    assert_dev_only(train)
    val_season = last_training_season(train["season_year"].astype(str))
    seasons = train["season_year"].astype(str)
    fit = train.loc[~seasons.eq(val_season)]
    val = train.loc[seasons.eq(val_season)]
    if fit.empty or val.empty:
        raise ValueError(
            "alpha selection needs earlier training seasons and a last season"
        )
    best: dict[str, float | str | None] | None = None
    for alpha, l1_ratio in _candidate_params(estimator, alphas, l1_ratios):
        _, _, predicted = _fit_predict(
            fit,
            val,
            features,
            target,
            estimator,
            alpha,
            l1_ratio,
            sample_weight_col,
        )
        score = _mae(
            pd.to_numeric(val[target], errors="coerce"),
            predicted,
            _weights(val, sample_weight_col),
        )
        candidate = {
            "val_season": val_season,
            "alpha": alpha,
            "l1_ratio": l1_ratio,
            "val_mae": score,
        }
        if best is None or score < float(best["val_mae"]) - 1e-15:
            best = candidate
        elif abs(score - float(best["val_mae"])) <= 1e-15:
            best_alpha = best["alpha"]
            if alpha is not None and (
                best_alpha is None or float(alpha) < float(best_alpha)
            ):
                best = candidate
    if best is None:
        raise ValueError("hyperparameter search found no candidate")
    return best


def fit_linear_fold(
    fold_frame: pd.DataFrame,
    features: Sequence[str],
    target: str,
    estimator: str,
    sample_weight_col: str | None = None,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    l1_ratios: Sequence[float] = DEFAULT_L1_RATIOS,
) -> dict[str, object]:
    """Fit one fold: tune on the last training season, then score test rows."""
    assert_dev_only(fold_frame)
    assert_train_before_test(fold_frame)
    if target not in fold_frame.columns:
        raise ValueError(f"missing target: {target}")
    train = fold_frame.loc[fold_frame["split"].eq("train")].copy()
    test = fold_frame.loc[fold_frame["split"].eq("test")].copy()
    chosen = select_hyperparameters(
        train,
        features=features,
        target=target,
        estimator=estimator,
        sample_weight_col=sample_weight_col,
        alphas=alphas,
        l1_ratios=l1_ratios,
    )
    prep, model, predicted = _fit_predict(
        train,
        test,
        features,
        target,
        estimator,
        chosen["alpha"] if isinstance(chosen["alpha"], float) else None,
        chosen["l1_ratio"] if isinstance(chosen["l1_ratio"], float) else None,
        sample_weight_col,
    )
    coefs = {"intercept": float(model.intercept_)}
    for name, value in zip(prep.output_features, model.coef_, strict=True):
        coefs[name] = float(value)
    return {
        "estimator": estimator,
        "target": target,
        "val_season": chosen["val_season"],
        "alpha": chosen["alpha"],
        "l1_ratio": chosen["l1_ratio"],
        "val_mae": chosen["val_mae"],
        "predictions": pd.Series(predicted, index=test.index, name="prediction"),
        "coefficients": coefs,
        "preprocessor": prep,
    }


def fit_walk_forward(
    assigned: pd.DataFrame,
    features: Sequence[str],
    target: str,
    estimator: str,
    sample_weight_col: str | None = None,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    l1_ratios: Sequence[float] = DEFAULT_L1_RATIOS,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Fit every expanding fold and collect test predictions and coefficients."""
    assert_dev_only(assigned)
    pred_pieces = []
    coef_rows = []
    param_rows = []
    for fold_id, fold in assigned.groupby("fold_id", sort=True):
        fitted = fit_linear_fold(
            fold,
            features=features,
            target=target,
            estimator=estimator,
            sample_weight_col=sample_weight_col,
            alphas=alphas,
            l1_ratios=l1_ratios,
        )
        test = fold.loc[fold["split"].eq("test")]
        piece = test.loc[:, ["fold_id", "season_year", "game_date", "player_id"]].copy()
        piece["prediction"] = fitted["predictions"].to_numpy()
        pred_pieces.append(piece)
        coefficients = fitted["coefficients"]
        if not isinstance(coefficients, dict):
            raise TypeError("fold coefficients must be a dictionary")
        coef_rows.append(
            {
                "fold_id": fold_id,
                "estimator": estimator,
                "target": target,
                **coefficients,
            }
        )
        param_rows.append(
            {
                "fold_id": fold_id,
                "estimator": estimator,
                "target": target,
                "val_season": fitted["val_season"],
                "alpha": fitted["alpha"],
                "l1_ratio": fitted["l1_ratio"],
                "val_mae": fitted["val_mae"],
            }
        )
    predictions = pd.concat(pred_pieces).sort_index()
    return {
        "predictions": predictions["prediction"],
        "coefficients": pd.DataFrame(coef_rows),
        "params": pd.DataFrame(param_rows),
    }


def product_points(minutes: pd.Series, rate: pd.Series) -> pd.Series:
    """Points forecast as predicted minutes times predicted rate."""
    minutes_v = pd.to_numeric(minutes, errors="coerce")
    rate_v = pd.to_numeric(rate, errors="coerce")
    return minutes_v * rate_v


def swap_minutes_rate(
    model_minutes: pd.Series,
    model_rate: pd.Series,
    baseline_minutes: pd.Series,
    baseline_rate: pd.Series,
) -> pd.DataFrame:
    """Replace one factor at a time against the last-5 minutes and season rate."""
    return pd.DataFrame(
        {
            "model_min_x_season_ppm": product_points(model_minutes, baseline_rate),
            "last5_min_x_model_rate": product_points(baseline_minutes, model_rate),
        },
        index=model_minutes.index,
    )
