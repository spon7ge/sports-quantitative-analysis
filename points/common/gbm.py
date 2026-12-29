"""Walk-forward squared-error XGBoost for minutes and scoring rate.

Each fold searches a small tree grid, early-stops on the last training
season, then refits on every training season with that tree count.
Missing values stay missing; XGBoost handles them. Holdout seasons
stay closed. Models are not written to disk.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from points.common.availability import AVAIL_ALL_FEATURES
from points.common.data import assert_dev_only
from points.common.features import RATE_FEATURES
from points.common.linear import last_training_season
from points.common.splits import assert_train_before_test

GBM_OBJECTIVE = "reg:squarederror"
GBM_SEED = 42
DEFAULT_N_ESTIMATORS = 400
DEFAULT_EARLY_STOPPING_ROUNDS = 40
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
N_JOBS = 1
MINUTES_FEATURES_GBM = AVAIL_ALL_FEATURES
RATE_FEATURES_GBM = RATE_FEATURES
TREE_GRID = tuple(
    {
        "max_depth": depth,
        "learning_rate": rate,
        "min_child_weight": weight,
    }
    for depth in (3, 4, 5)
    for rate in (0.05, 0.1)
    for weight in (1.0, 5.0)
)


def _numeric_features(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError("missing GBM features: " + ", ".join(missing))
    return frame.loc[:, list(features)].apply(pd.to_numeric, errors="coerce")


def _target_values(frame: pd.DataFrame, target: str) -> pd.Series:
    if target not in frame.columns:
        raise ValueError(f"missing target: {target}")
    values = pd.to_numeric(frame[target], errors="coerce")
    if values.isna().any():
        raise ValueError(f"target {target} has missing values")
    return values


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


def _make_regressor(
    params: Mapping[str, float | int],
    n_estimators: int,
    early_stopping_rounds: int | None,
) -> XGBRegressor:
    kwargs: dict[str, object] = {
        "objective": GBM_OBJECTIVE,
        "n_estimators": int(n_estimators),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "min_child_weight": float(params["min_child_weight"]),
        "subsample": SUBSAMPLE,
        "colsample_bytree": COLSAMPLE_BYTREE,
        "random_state": GBM_SEED,
        "n_jobs": N_JOBS,
        "tree_method": "hist",
    }
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
    return XGBRegressor(**kwargs)


def _tree_count(model: XGBRegressor, fallback: int) -> int:
    best = getattr(model, "best_iteration", None)
    if best is None:
        return int(fallback)
    return int(best) + 1


def _gain_rows(
    model: XGBRegressor,
    features: Sequence[str],
    fold_id: str,
    target: str,
) -> list[dict[str, object]]:
    scores = model.get_booster().get_score(importance_type="gain")
    return [
        {
            "fold_id": fold_id,
            "target": target,
            "feature": name,
            "gain": float(scores.get(name, 0.0)),
        }
        for name in features
    ]


def mean_gain_importance(importance: pd.DataFrame) -> pd.DataFrame:
    """Average gain across folds. Unused features stay at zero."""
    if importance.empty:
        raise ValueError("importance table is empty")
    return (
        importance.groupby("feature", as_index=False)["gain"]
        .mean()
        .sort_values(["gain", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def _select_params(
    train: pd.DataFrame,
    features: Sequence[str],
    target: str,
    param_grid: Sequence[Mapping[str, float | int]],
    n_estimators: int,
    early_stopping_rounds: int,
    sample_weight_col: str | None,
) -> dict[str, object]:
    if not param_grid:
        raise ValueError("parameter grid is empty")
    val_season = last_training_season(train["season_year"].astype(str))
    seasons = train["season_year"].astype(str)
    fit = train.loc[~seasons.eq(val_season)]
    val = train.loc[seasons.eq(val_season)]
    if fit.empty or val.empty:
        raise ValueError(
            "tree search needs earlier training seasons and a last season"
        )
    x_fit = _numeric_features(fit, features)
    y_fit = _target_values(fit, target)
    x_val = _numeric_features(val, features)
    y_val = _target_values(val, target)
    w_fit = _weights(fit, sample_weight_col)
    w_val = _weights(val, sample_weight_col)
    best: dict[str, object] | None = None
    for params in param_grid:
        model = _make_regressor(params, n_estimators, early_stopping_rounds)
        fit_kwargs: dict[str, object] = {
            "eval_set": [(x_val, y_val)],
            "verbose": False,
        }
        if w_fit is not None:
            fit_kwargs["sample_weight"] = w_fit
            fit_kwargs["sample_weight_eval_set"] = [w_val]
        model.fit(x_fit, y_fit, **fit_kwargs)
        predicted = np.asarray(model.predict(x_val), dtype=float)
        score = _mae(y_val, predicted, w_val)
        candidate = {
            "val_season": val_season,
            "max_depth": int(params["max_depth"]),
            "learning_rate": float(params["learning_rate"]),
            "min_child_weight": float(params["min_child_weight"]),
            "n_estimators": _tree_count(model, n_estimators),
            "val_mae": score,
            "early_stop_fit_seasons": tuple(
                sorted(fit["season_year"].astype(str).unique())
            ),
        }
        if best is None or score < float(best["val_mae"]) - 1e-15:
            best = candidate
    if best is None:
        raise ValueError("tree search found no candidate")
    return best


def fit_gbm_fold(
    fold_frame: pd.DataFrame,
    features: Sequence[str],
    target: str,
    param_grid: Sequence[Mapping[str, float | int]] = TREE_GRID,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
    sample_weight_col: str | None = None,
) -> dict[str, object]:
    """Tune on the last training season, then refit every training season."""
    assert_dev_only(fold_frame)
    assert_train_before_test(fold_frame)
    leaked = [
        name
        for name in features
        if name in {target, "minutes", "pts", "pts_per_min"}
    ]
    if leaked:
        raise ValueError(
            "same-game outcomes cannot be GBM features: " + ", ".join(leaked)
        )
    train = fold_frame.loc[fold_frame["split"].eq("train")].copy()
    test = fold_frame.loc[fold_frame["split"].eq("test")].copy()
    chosen = _select_params(
        train,
        features=features,
        target=target,
        param_grid=param_grid,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        sample_weight_col=sample_weight_col,
    )
    x_train = _numeric_features(train, features)
    y_train = _target_values(train, target)
    weights = _weights(train, sample_weight_col)
    model = _make_regressor(chosen, int(chosen["n_estimators"]), None)
    fit_kwargs: dict[str, object] = {"verbose": False}
    if weights is not None:
        fit_kwargs["sample_weight"] = weights
    model.fit(x_train, y_train, **fit_kwargs)
    predicted = np.asarray(
        model.predict(_numeric_features(test, features)),
        dtype=float,
    )
    fold_id = (
        str(fold_frame["fold_id"].iloc[0])
        if "fold_id" in fold_frame.columns
        else ""
    )
    return {
        "objective": GBM_OBJECTIVE,
        "target": target,
        "val_season": chosen["val_season"],
        "max_depth": chosen["max_depth"],
        "learning_rate": chosen["learning_rate"],
        "min_child_weight": chosen["min_child_weight"],
        "n_estimators": chosen["n_estimators"],
        "val_mae": chosen["val_mae"],
        "early_stop_fit_seasons": chosen["early_stop_fit_seasons"],
        "refit_seasons": tuple(sorted(train["season_year"].astype(str).unique())),
        "predictions": pd.Series(predicted, index=test.index, name="prediction"),
        "importance": pd.DataFrame(_gain_rows(model, features, fold_id, target)),
        "model": model,
    }


def fit_gbm_walk_forward(
    assigned: pd.DataFrame,
    features: Sequence[str],
    target: str,
    param_grid: Sequence[Mapping[str, float | int]] = TREE_GRID,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
    sample_weight_col: str | None = None,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Fit every expanding fold and collect test predictions and gain."""
    assert_dev_only(assigned)
    pred_pieces = []
    param_rows = []
    importance_pieces = []
    for fold_id, fold in assigned.groupby("fold_id", sort=True):
        fitted = fit_gbm_fold(
            fold,
            features=features,
            target=target,
            param_grid=param_grid,
            n_estimators=n_estimators,
            early_stopping_rounds=early_stopping_rounds,
            sample_weight_col=sample_weight_col,
        )
        test = fold.loc[fold["split"].eq("test")]
        piece = test.loc[:, ["fold_id", "season_year", "game_date", "player_id"]].copy()
        piece["prediction"] = fitted["predictions"].to_numpy()
        pred_pieces.append(piece)
        param_rows.append(
            {
                "fold_id": fold_id,
                "target": target,
                "objective": fitted["objective"],
                "val_season": fitted["val_season"],
                "max_depth": fitted["max_depth"],
                "learning_rate": fitted["learning_rate"],
                "min_child_weight": fitted["min_child_weight"],
                "n_estimators": fitted["n_estimators"],
                "val_mae": fitted["val_mae"],
            }
        )
        importance = fitted["importance"]
        if not isinstance(importance, pd.DataFrame):
            raise TypeError("fold importance must be a table")
        importance_pieces.append(importance.assign(fold_id=fold_id))
    predictions = pd.concat(pred_pieces).sort_index()
    return {
        "predictions": predictions["prediction"],
        "params": pd.DataFrame(param_rows),
        "importance": pd.concat(importance_pieces, ignore_index=True),
    }
