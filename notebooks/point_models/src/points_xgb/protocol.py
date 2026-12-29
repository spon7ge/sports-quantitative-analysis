"""Season walk-forward protocol for the NBA points XGBoost model.

Decision time is before tip-off. Development folds walk forward by
season through 2024-25. The 2025-26 holdout is scored once, after
development. Splits follow game date. Each training period is compared
on all history and on the last three seasons. Settings are chosen
inside that training period only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

HOLDOUT_SEASON = "2025-26"
LAST_DEV_TEST_SEASON = "2024-25"
MIN_TRAIN_SEASONS = 2
RECENT_WINDOW_SEASONS = 3
SEED = 42
TARGET_COL = "pts"
SEASON_COL = "season_year"
DATE_COL = "game_date"
SEASON_BASELINE = "season_pts_mean"
LAST10_BASELINE = "pts_mean_10"
WINDOWS = ("all", "recent")

# Same-game box-score fields. Pregame injury and lineup news is allowed
# only when it was known before tip-off.
SAME_GAME_OUTCOMES = frozenset(
    {
        "pts",
        "minutes",
        "min",
        "min_sec",
        "fgm",
        "fga",
        "fg3_m",
        "fg3_a",
        "ftm",
        "fta",
        "oreb",
        "dreb",
        "reb",
        "ast",
        "tov",
        "stl",
        "blk",
        "plus_minus",
        "start_position",
        "wl",
        "usg_pct",
    }
)

DEFAULT_PARAMS = {
    "objective": "reg:absoluteerror",
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": 1,
    "random_state": SEED,
}


def assert_pregame_features(features: Sequence[str]) -> None:
    """Refuse same-game outcomes in the model feature list."""
    leaked = SAME_GAME_OUTCOMES.intersection(features)
    if leaked:
        raise AssertionError(
            "Same-game outcomes leaked into features: "
            f"{sorted(leaked)}. Features must be known before tip-off."
        )


def require_development_only(frame: pd.DataFrame) -> None:
    """Reject a frame that still contains the locked holdout season."""
    seasons = set(frame[SEASON_COL].astype(str))
    if HOLDOUT_SEASON in seasons:
        raise ValueError(
            f"{HOLDOUT_SEASON} is the locked holdout and cannot be used "
            "during development"
        )


def train_seasons_for_window(
    train_seasons: Sequence[str],
    *,
    window: str,
) -> tuple[str, ...]:
    """Keep every prior season, or only the latest ``RECENT_WINDOW_SEASONS``."""
    seasons = tuple(str(season) for season in train_seasons)
    if window == "all":
        return seasons
    if window == "recent":
        return seasons[-RECENT_WINDOW_SEASONS:]
    raise ValueError(f"unknown window {window!r}")


def development_folds(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Expanding season folds through ``LAST_DEV_TEST_SEASON``.

    The first fold trains on the earliest ``MIN_TRAIN_SEASONS`` loaded
    seasons. Later seasons, including the holdout, stay out of these folds.
    """
    prepared = _prepare_frame(frame)
    seasons = _development_seasons(prepared)
    if len(seasons) <= MIN_TRAIN_SEASONS:
        raise ValueError(
            "walk-forward needs at least "
            f"{MIN_TRAIN_SEASONS + 1} development seasons through "
            f"{LAST_DEV_TEST_SEASON}; loaded {list(seasons)}"
        )
    labels = prepared[SEASON_COL].astype(str)
    folds: list[dict[str, Any]] = []
    for fold_id, test_season in enumerate(seasons[MIN_TRAIN_SEASONS:], start=1):
        train_seasons = tuple(season for season in seasons if season < test_season)
        train_mask = labels.isin(train_seasons).to_numpy()
        test_mask = labels.eq(test_season).to_numpy()
        _assert_date_isolation(prepared, train_mask, test_mask)
        folds.append(
            {
                "fold": fold_id,
                "train_seasons": train_seasons,
                "test_season": test_season,
                "train_mask": train_mask,
                "test_mask": test_mask,
                "label": f"{train_seasons[0]}..{train_seasons[-1]} -> {test_season}",
            }
        )
    return folds


def inner_date_folds(
    frame: pd.DataFrame,
    *,
    n_folds: int = 3,
) -> list[dict[str, Any]]:
    """Walk-forward folds split on unique game dates inside one training period."""
    if int(n_folds) < 1:
        raise ValueError("n_folds")
    prepared = frame.sort_values(
        [DATE_COL, "game_id", "player_id"], kind="mergesort"
    ).reset_index(drop=True)
    dates = np.sort(pd.to_datetime(prepared[DATE_COL]).unique())
    n_dates = len(dates)
    if n_dates < int(n_folds) + 1:
        raise ValueError(
            f"need at least {int(n_folds) + 1} training dates, got {n_dates}"
        )
    val_size = max(1, n_dates // (int(n_folds) + 1))
    min_train = n_dates - int(n_folds) * val_size
    if min_train < 1:
        min_train = 1
        val_size = max(1, (n_dates - 1) // int(n_folds))
    date_values = pd.to_datetime(prepared[DATE_COL])
    folds: list[dict[str, Any]] = []
    for fold_id in range(int(n_folds)):
        val_start = min_train + fold_id * val_size
        val_end = n_dates if fold_id == int(n_folds) - 1 else val_start + val_size
        if val_start >= n_dates or val_start >= val_end:
            break
        train_dates = dates[:val_start]
        val_dates = dates[val_start:val_end]
        train_mask = date_values.isin(train_dates).to_numpy()
        val_mask = date_values.isin(val_dates).to_numpy()
        if not bool(train_mask.any()) or not bool(val_mask.any()):
            raise ValueError("empty inner train or validation window")
        if pd.Timestamp(train_dates[-1]) >= pd.Timestamp(val_dates[0]):
            raise ValueError("inner fold dates are not strictly walk-forward")
        folds.append(
            {
                "fold": fold_id + 1,
                "train_mask": train_mask,
                "val_mask": val_mask,
                "train_dates": train_dates,
                "val_dates": val_dates,
            }
        )
    if len(folds) != int(n_folds):
        raise ValueError(f"could not build {n_folds} inner date folds")
    return folds


def point_scores(actual, predicted) -> dict[str, float | int]:
    """MAE and mean bias. Bias is actual minus prediction."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    if y.shape != yhat.shape:
        raise ValueError("actual and predicted lengths differ")
    ok = np.isfinite(y) & np.isfinite(yhat)
    n_dropped = int((~ok).sum())
    if n_dropped:
        print(f"Dropped {n_dropped} rows with a missing point or prediction")
    if not bool(ok.any()):
        raise ValueError("no finite rows to score")
    error = y[ok] - yhat[ok]
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def score_table(
    frame: pd.DataFrame,
    pred,
    *,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Score XGBoost against the season average and the last-10 average."""
    needed = (target_col, SEASON_BASELINE, LAST10_BASELINE)
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise KeyError(f"score table needs {missing}")
    y = frame[target_col].to_numpy(dtype=float)
    yhat = np.asarray(pred, dtype=float)
    season = frame[SEASON_BASELINE].to_numpy(dtype=float)
    last_10 = frame[LAST10_BASELINE].to_numpy(dtype=float)
    paired = (
        np.isfinite(y)
        & np.isfinite(yhat)
        & np.isfinite(season)
        & np.isfinite(last_10)
    )
    n_dropped = int((~paired).sum())
    if n_dropped:
        print(
            "Dropped "
            f"{n_dropped} rows missing the target, a prediction, "
            "the season average, or the last-10 average"
        )
    if not bool(paired.any()):
        raise ValueError("no paired rows to score")
    rows = []
    for name, values in (
        ("xgboost", yhat),
        ("season_average", season),
        ("last_10", last_10),
    ):
        scores = point_scores(y[paired], values[paired])
        rows.append({"model": name, **scores})
    return pd.DataFrame(rows)


def run_development(
    frame: pd.DataFrame,
    *,
    features: Sequence[str],
    param_grid: Sequence[Mapping[str, Any]] | None = None,
    n_inner_folds: int = 3,
) -> dict[str, Any]:
    """Walk-forward development scores. The holdout season is not used."""
    feature_list = list(features)
    assert_pregame_features(feature_list)
    prepared = _prepare_frame(frame)
    grid = [dict(params) for params in (param_grid or ({},))]
    windows: dict[str, Any] = {}
    oof_parts: list[pd.DataFrame] = []
    for window in WINDOWS:
        fold_rows: list[dict[str, Any]] = []
        window_oof: list[pd.DataFrame] = []
        for fold in development_folds(prepared):
            train_seasons = train_seasons_for_window(
                fold["train_seasons"], window=window
            )
            train = prepared.loc[
                prepared[SEASON_COL].astype(str).isin(train_seasons)
            ].copy()
            test = prepared.loc[fold["test_mask"]].copy()
            require_development_only(train)
            require_development_only(test)
            chosen = _tune_on_train(
                train,
                features=feature_list,
                param_grid=grid,
                n_inner_folds=n_inner_folds,
            )
            model = _fit_model(train, feature_list, chosen)
            pred = _predict(model, test, feature_list)
            scored = test.loc[
                :,
                [SEASON_COL, DATE_COL, "game_id", "player_id", TARGET_COL,
                 SEASON_BASELINE, LAST10_BASELINE],
            ].copy()
            scored["prediction"] = pred
            scored["window"] = window
            scored["test_season"] = fold["test_season"]
            window_oof.append(scored)
            fold_rows.append(
                {
                    "fold": fold["fold"],
                    "label": fold["label"],
                    "window": window,
                    "train_seasons": train_seasons,
                    "test_season": fold["test_season"],
                    "tuned_on_seasons": train_seasons,
                    "params": chosen,
                    "scores": score_table(test, pred),
                }
            )
        oof = pd.concat(window_oof, ignore_index=True)
        windows[window] = {
            "folds": fold_rows,
            "oof": oof,
            "scores": score_table(oof, oof["prediction"]),
        }
        oof_parts.append(oof)
    return {
        "windows": windows,
        "oof": pd.concat(oof_parts, ignore_index=True),
        "features": feature_list,
        "holdout_scored": False,
    }


def score_holdout_once(
    frame: pd.DataFrame,
    *,
    features: Sequence[str],
    development: dict[str, Any],
    param_grid: Sequence[Mapping[str, Any]] | None = None,
    n_inner_folds: int = 3,
) -> dict[str, Any]:
    """Score 2025-26 once, after development has chosen the protocol."""
    if development.get("holdout_scored"):
        raise ValueError("the holdout is scored once")
    feature_list = list(features)
    assert_pregame_features(feature_list)
    prepared = _prepare_frame(frame)
    holdout = prepared.loc[
        prepared[SEASON_COL].astype(str).eq(HOLDOUT_SEASON)
    ].copy()
    if holdout.empty:
        raise ValueError(f"holdout season {HOLDOUT_SEASON} is missing")
    development_frame = prepared.loc[
        prepared[SEASON_COL].astype(str).ne(HOLDOUT_SEASON)
        & prepared[SEASON_COL].astype(str).le(LAST_DEV_TEST_SEASON)
    ].copy()
    require_development_only(development_frame)
    grid = [dict(params) for params in (param_grid or ({},))]
    scores: dict[str, pd.DataFrame] = {}
    predictions: dict[str, np.ndarray] = {}
    chosen_params: dict[str, dict[str, Any]] = {}
    dev_seasons = _development_seasons(development_frame)
    for window in WINDOWS:
        train_seasons = train_seasons_for_window(dev_seasons, window=window)
        train = development_frame.loc[
            development_frame[SEASON_COL].astype(str).isin(train_seasons)
        ].copy()
        chosen = _tune_on_train(
            train,
            features=feature_list,
            param_grid=grid,
            n_inner_folds=n_inner_folds,
        )
        model = _fit_model(train, feature_list, chosen)
        pred = _predict(model, holdout, feature_list)
        scores[window] = score_table(holdout, pred)
        predictions[window] = pred
        chosen_params[window] = chosen
    development["holdout_scored"] = True
    return {
        "frame": holdout,
        "scores": scores,
        "predictions": predictions,
        "params": chosen_params,
    }


def _development_seasons(frame: pd.DataFrame) -> tuple[str, ...]:
    seasons = sorted(frame[SEASON_COL].astype(str).unique())
    return tuple(
        season
        for season in seasons
        if season < HOLDOUT_SEASON and season <= LAST_DEV_TEST_SEASON
    )


def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    needed = (
        SEASON_COL,
        DATE_COL,
        "game_id",
        "player_id",
        TARGET_COL,
        SEASON_BASELINE,
        LAST10_BASELINE,
    )
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise KeyError(f"protocol frame needs {missing}")
    prepared = frame.copy()
    prepared[DATE_COL] = pd.to_datetime(prepared[DATE_COL])
    prepared[SEASON_COL] = prepared[SEASON_COL].astype(str)
    if "season_type" in prepared.columns:
        before = len(prepared)
        prepared = prepared.loc[
            prepared["season_type"].astype("string").str.strip().eq("Regular Season")
        ]
        dropped = before - len(prepared)
        if dropped:
            print(f"Dropped {dropped} non-regular-season rows")
    before = len(prepared)
    prepared = prepared.loc[np.isfinite(prepared[TARGET_COL].to_numpy(dtype=float))]
    dropped = before - len(prepared)
    if dropped:
        print(f"Dropped {dropped} rows with missing points")
    if "minutes" in prepared.columns:
        before = len(prepared)
        prepared = prepared.loc[prepared["minutes"] > 0]
        dropped = before - len(prepared)
        if dropped:
            print(f"Dropped {dropped} zero-minute rows")
    return prepared.sort_values(
        [DATE_COL, "game_id", "player_id"], kind="mergesort"
    ).reset_index(drop=True)


def _assert_date_isolation(
    frame: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> None:
    if bool(np.any(train_mask & test_mask)):
        raise ValueError("a row landed in both train and test")
    train_dates = pd.to_datetime(frame.loc[train_mask, DATE_COL])
    test_dates = pd.to_datetime(frame.loc[test_mask, DATE_COL])
    if train_dates.empty or test_dates.empty:
        raise ValueError("empty train or test window")
    shared = set(train_dates).intersection(set(test_dates))
    if shared:
        raise ValueError("a game date landed on both sides of the split")
    if train_dates.max() >= test_dates.min():
        raise ValueError("train dates must all fall before test dates")


def _tune_on_train(
    train: pd.DataFrame,
    *,
    features: Sequence[str],
    param_grid: Sequence[Mapping[str, Any]],
    n_inner_folds: int,
) -> dict[str, Any]:
    require_development_only(train)
    folds = inner_date_folds(train, n_folds=n_inner_folds)
    best_params: dict[str, Any] | None = None
    best_mae = np.inf
    for candidate in param_grid:
        maes = []
        for fold in folds:
            fit_rows = train.loc[fold["train_mask"]]
            val_rows = train.loc[fold["val_mask"]]
            model = _fit_model(fit_rows, features, candidate)
            pred = _predict(model, val_rows, features)
            maes.append(point_scores(val_rows[TARGET_COL], pred)["mae"])
        mean_mae = float(np.mean(maes))
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_params = dict(candidate)
    if best_params is None:
        raise RuntimeError("tuning produced no settings")
    return best_params


def _fit_model(
    frame: pd.DataFrame,
    features: Sequence[str],
    params: Mapping[str, Any],
) -> XGBRegressor:
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise KeyError(f"missing features: {missing}")
    y = frame[TARGET_COL].to_numpy(dtype=float)
    if not bool(np.isfinite(y).all()):
        raise ValueError("training target has NaN or Inf")
    model = XGBRegressor(**{**DEFAULT_PARAMS, **dict(params)})
    model.fit(frame.loc[:, list(features)], y, verbose=False)
    return model


def _predict(
    model: XGBRegressor,
    frame: pd.DataFrame,
    features: Sequence[str],
) -> np.ndarray:
    pred = np.asarray(model.predict(frame.loc[:, list(features)]), dtype=float)
    if not bool(np.isfinite(pred).all()):
        raise ValueError("model produced a NaN or Inf prediction")
    return np.clip(pred, 0.0, None)
