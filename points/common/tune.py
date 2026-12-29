"""Random-search tuning for walk-forward XGBoost minutes.

Each outer fold scores configs on the last two training seasons only.
Early stopping happens on those validation seasons. The chosen tree
count is the median of those early-stopped counts. Test scores never
choose settings. Holdout seasons stay closed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from points.common.data import assert_dev_only
from points.common.gbm import (
    COLSAMPLE_BYTREE,
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_N_ESTIMATORS,
    GBM_OBJECTIVE,
    GBM_SEED,
    SUBSAMPLE,
    TREE_GRID,
)
from points.common.splits import assert_train_before_test

SEARCH_N = 60
SEARCH_SEED = GBM_SEED
KEEP_POINTS_GAIN = 0.01
SEARCH_BOUNDS = {
    "max_depth": (2, 7),
    "learning_rate": (0.01, 0.1),
    "min_child_weight": (1.0, 50.0),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "reg_lambda": (0.1, 20.0),
    "reg_alpha": (0.0, 5.0),
}
REFERENCE_DEFAULTS = {
    "subsample": SUBSAMPLE,
    "colsample_bytree": COLSAMPLE_BYTREE,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
}
TUNE_PARAM_NAMES = (
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
)


def _config_key(config: Mapping[str, float | int]) -> tuple[object, ...]:
    return tuple(config[name] for name in TUNE_PARAM_NAMES)


def reference_configs() -> tuple[dict[str, float | int], ...]:
    """08's depth, learning-rate, and child-weight grid, with 08's other defaults."""
    rows = []
    for item in TREE_GRID:
        rows.append(
            {
                "max_depth": int(item["max_depth"]),
                "learning_rate": float(item["learning_rate"]),
                "min_child_weight": float(item["min_child_weight"]),
                **REFERENCE_DEFAULTS,
            }
        )
    return tuple(rows)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def random_search_configs(
    n_configs: int = SEARCH_N,
    seed: int = SEARCH_SEED,
) -> tuple[dict[str, float | int], ...]:
    """Return 08 reference configs plus random draws, totaling n_configs."""
    if n_configs < len(TREE_GRID):
        raise ValueError("search needs room for 08's reference grid")
    rng = np.random.default_rng(seed)
    configs = [dict(item) for item in reference_configs()]
    seen = {_config_key(item) for item in configs}
    while len(configs) < n_configs:
        depth_low, depth_high = SEARCH_BOUNDS["max_depth"]
        candidate = {
            "max_depth": int(rng.integers(int(depth_low), int(depth_high) + 1)),
            "learning_rate": _log_uniform(rng, *SEARCH_BOUNDS["learning_rate"]),
            "min_child_weight": _log_uniform(rng, *SEARCH_BOUNDS["min_child_weight"]),
            "subsample": float(rng.uniform(*SEARCH_BOUNDS["subsample"])),
            "colsample_bytree": float(rng.uniform(*SEARCH_BOUNDS["colsample_bytree"])),
            "reg_lambda": _log_uniform(rng, *SEARCH_BOUNDS["reg_lambda"]),
            "reg_alpha": float(rng.uniform(*SEARCH_BOUNDS["reg_alpha"])),
        }
        key = _config_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        configs.append(candidate)
    return tuple(configs)


def validation_seasons(train_seasons: Sequence[str]) -> tuple[str, ...]:
    """Last two training seasons, or the last one if only one split is possible."""
    seasons = tuple(sorted(str(season) for season in train_seasons))
    if len(seasons) < 2:
        raise ValueError("tuning needs at least two training seasons")
    if len(seasons) == 2:
        return (seasons[-1],)
    return seasons[-2:]


def edge_hits(config: Mapping[str, float | int]) -> tuple[str, ...]:
    """Names of chosen settings that sit on a search bound."""
    hits = []
    for name, (low, high) in SEARCH_BOUNDS.items():
        value = config[name]
        if name == "max_depth":
            if int(value) in {int(low), int(high)}:
                hits.append(name)
            continue
        close_low = np.isclose(float(value), float(low))
        close_high = np.isclose(float(value), float(high))
        if close_low or close_high:
            hits.append(name)
    return tuple(hits)


def keep_tuned_minutes(
    tuned_points_mae: float,
    baseline_points_mae: float,
    ci_low: float,
    ci_high: float,
) -> bool:
    """Keep the tuned model only with a 0.01 points gain and an interval below zero."""
    gain = float(baseline_points_mae) - float(tuned_points_mae)
    interval_below_zero = float(ci_high) < 0.0
    return gain + 1e-12 >= KEEP_POINTS_GAIN and interval_below_zero


def _numeric_features(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError("missing tune features: " + ", ".join(missing))
    return frame.loc[:, list(features)].apply(pd.to_numeric, errors="coerce")


def _target_values(frame: pd.DataFrame, target: str) -> pd.Series:
    if target not in frame.columns:
        raise ValueError(f"missing target: {target}")
    values = pd.to_numeric(frame[target], errors="coerce")
    if values.isna().any():
        raise ValueError(f"target {target} has missing values")
    return values


def _mae(actual: pd.Series, predicted: np.ndarray) -> float:
    err = np.abs(np.asarray(predicted, dtype=float) - actual.to_numpy(dtype=float))
    return float(err.mean())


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
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_lambda": float(params["reg_lambda"]),
        "reg_alpha": float(params["reg_alpha"]),
        "random_state": GBM_SEED,
        "n_jobs": 1,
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


def _score_config_on_season(
    train: pd.DataFrame,
    val_season: str,
    features: Sequence[str],
    target: str,
    config: Mapping[str, float | int],
    n_estimators: int,
    early_stopping_rounds: int,
) -> tuple[float, int]:
    seasons = train["season_year"].astype(str)
    fit = train.loc[seasons.lt(val_season)]
    val = train.loc[seasons.eq(val_season)]
    if fit.empty or val.empty:
        raise ValueError(f"validation season {val_season} needs earlier training rows")
    model = _make_regressor(config, n_estimators, early_stopping_rounds)
    model.fit(
        _numeric_features(fit, features),
        _target_values(fit, target),
        eval_set=[(_numeric_features(val, features), _target_values(val, target))],
        verbose=False,
    )
    predicted = np.asarray(
        model.predict(_numeric_features(val, features)),
        dtype=float,
    )
    return _mae(_target_values(val, target), predicted), _tree_count(
        model,
        n_estimators,
    )


def _select_config(
    train: pd.DataFrame,
    features: Sequence[str],
    target: str,
    configs: Sequence[Mapping[str, float | int]],
    n_estimators: int,
    early_stopping_rounds: int,
) -> dict[str, object]:
    if not configs:
        raise ValueError("tuning configs are empty")
    val_seasons = validation_seasons(tuple(train["season_year"].astype(str).unique()))
    best: dict[str, object] | None = None
    for config in configs:
        maes = []
        trees = []
        for season in val_seasons:
            mae, n_trees = _score_config_on_season(
                train,
                season,
                features,
                target,
                config,
                n_estimators,
                early_stopping_rounds,
            )
            maes.append(mae)
            trees.append(n_trees)
        score = float(np.mean(maes))
        candidate = {
            **{name: config[name] for name in TUNE_PARAM_NAMES},
            "val_seasons": val_seasons,
            "val_mae": score,
            "n_estimators": int(round(float(np.median(trees)))),
            "val_tree_counts": tuple(trees),
        }
        if best is None or score < float(best["val_mae"]) - 1e-15:
            best = candidate
    if best is None:
        raise ValueError("tuning found no candidate")
    best["edge_hits"] = edge_hits(best)
    return best


def fit_tuned_minutes_fold(
    fold_frame: pd.DataFrame,
    features: Sequence[str],
    target: str = "minutes",
    configs: Sequence[Mapping[str, float | int]] | None = None,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
) -> dict[str, object]:
    """Tune on training seasons only, then refit every training season."""
    assert_dev_only(fold_frame)
    assert_train_before_test(fold_frame)
    leaked = [
        name
        for name in features
        if name in {target, "minutes", "pts", "pts_per_min"}
    ]
    if leaked:
        raise ValueError(
            "same-game outcomes cannot be tune features: " + ", ".join(leaked)
        )
    train = fold_frame.loc[fold_frame["split"].eq("train")].copy()
    test = fold_frame.loc[fold_frame["split"].eq("test")].copy()
    chosen = _select_config(
        train,
        features=features,
        target=target,
        configs=random_search_configs() if configs is None else configs,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
    )
    model = _make_regressor(chosen, int(chosen["n_estimators"]), None)
    model.fit(
        _numeric_features(train, features),
        _target_values(train, target),
        verbose=False,
    )
    predicted = np.asarray(
        model.predict(_numeric_features(test, features)),
        dtype=float,
    )
    return {
        "objective": GBM_OBJECTIVE,
        "target": target,
        "val_seasons": chosen["val_seasons"],
        "max_depth": int(chosen["max_depth"]),
        "learning_rate": float(chosen["learning_rate"]),
        "min_child_weight": float(chosen["min_child_weight"]),
        "subsample": float(chosen["subsample"]),
        "colsample_bytree": float(chosen["colsample_bytree"]),
        "reg_lambda": float(chosen["reg_lambda"]),
        "reg_alpha": float(chosen["reg_alpha"]),
        "n_estimators": int(chosen["n_estimators"]),
        "val_mae": float(chosen["val_mae"]),
        "val_tree_counts": chosen["val_tree_counts"],
        "edge_hits": chosen["edge_hits"],
        "refit_seasons": tuple(sorted(train["season_year"].astype(str).unique())),
        "predictions": pd.Series(predicted, index=test.index, name="prediction"),
        "model": model,
    }


def fit_tuned_minutes_walk_forward(
    assigned: pd.DataFrame,
    features: Sequence[str],
    configs: Sequence[Mapping[str, float | int]] | None = None,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Fit every expanding fold and collect test minutes predictions."""
    assert_dev_only(assigned)
    pred_pieces = []
    param_rows = []
    search = random_search_configs() if configs is None else configs
    for fold_id, fold in assigned.groupby("fold_id", sort=True):
        fitted = fit_tuned_minutes_fold(
            fold,
            features=features,
            configs=search,
            n_estimators=n_estimators,
            early_stopping_rounds=early_stopping_rounds,
        )
        test = fold.loc[fold["split"].eq("test")]
        piece = test.loc[:, ["fold_id", "season_year", "game_date", "player_id"]].copy()
        piece["prediction"] = fitted["predictions"].to_numpy()
        pred_pieces.append(piece)
        param_rows.append(
            {
                "fold_id": fold_id,
                "val_seasons": ",".join(fitted["val_seasons"]),
                "max_depth": fitted["max_depth"],
                "learning_rate": fitted["learning_rate"],
                "min_child_weight": fitted["min_child_weight"],
                "subsample": fitted["subsample"],
                "colsample_bytree": fitted["colsample_bytree"],
                "reg_lambda": fitted["reg_lambda"],
                "reg_alpha": fitted["reg_alpha"],
                "n_estimators": fitted["n_estimators"],
                "val_mae": fitted["val_mae"],
                "edge_hits": (
                    ",".join(fitted["edge_hits"]) if fitted["edge_hits"] else ""
                ),
            }
        )
    predictions = pd.concat(pred_pieces).sort_index()
    return {
        "predictions": predictions["prediction"],
        "params": pd.DataFrame(param_rows),
    }
