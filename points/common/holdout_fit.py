"""Fit the locked 08 x 05d model on seasons the development guards close.

Notebooks 03-09 and their modules still refuse holdout seasons. These
helpers reuse the same grid, seed, early stopping, and OLS rate fit.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from points.common.availability import AVAIL_ALL_FEATURES
from points.common.data import (
    ALL_SEASONS,
    DEV_SEASONS,
    build_clean_frame,
    load_regular_season_logs,
    repo_root,
)
from points.common.features import (
    MODEL_FEATURES,
    add_lagged_features,
    add_linear_features,
    add_starter_features,
    apply_minute_universe,
    assert_model_features,
    started_from_position,
)
from points.common.gbm import (
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_N_ESTIMATORS,
    TREE_GRID,
    _make_regressor,
    _numeric_features,
    _select_params,
    _target_values,
    _weights,
)
from points.common.linear import _fit_predict, product_points
from points.common.probability import LAST10_GAMES, add_proxy_line_features
from points.common.rate import RATE_ALL_FEATURES
from points.common.splits import TEST_SEASONS
from points.common.starter_only import add_starter_only_features

MINUTES_FEATURES = AVAIL_ALL_FEATURES
RATE_FEATURES = RATE_ALL_FEATURES
RATE_FEATURE_COLS = tuple(
    name
    for name in RATE_ALL_FEATURES
    if name
    not in ("season_ppm", "last5_ppm", "form_ppm", "opp_pts_allowed", "opp_pace", "is_home")
)
STARTER_COLS = (
    "started_last_game",
    "start_share_last5",
    "season_start_share",
    "started_tonight",
    "tonight_start_x_new",
    "main_starters_out",
)
FINAL_TRAIN_SEASONS = (
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
)
HOLDOUT_SEASON = "2026-27"
RESIDUAL_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")


def load_clean_seasons(
    root: Path | None = None,
    seasons: Sequence[str] = ALL_SEASONS,
) -> pd.DataFrame:
    """Build the appearance log from silver gamelogs. Sources stay unchanged."""
    base = repo_root() if root is None else Path(root)
    raw = load_regular_season_logs(base, seasons=tuple(seasons))
    return build_clean_frame(raw)


def modeling_frame_any(frame: pd.DataFrame) -> pd.DataFrame:
    """Notebook 03 universe and missing-feature rule, including holdout seasons."""
    assert_model_features(MODEL_FEATURES)
    featured = add_lagged_features(frame)
    ready = apply_minute_universe(featured)
    complete = ready.dropna(subset=list(MODEL_FEATURES)).copy()
    return complete.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def attach_starter_only_model_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Rebuild 09's model rows with starter-only tonight features."""
    locked = modeling_frame_any(clean)
    history = add_starter_only_features(
        add_starter_features(add_linear_features(clean))
    )
    history = add_proxy_line_features_any(history)
    ready = add_linear_features(locked)
    attach = [
        name
        for name in dict.fromkeys(
            (
                *MINUTES_FEATURES,
                *STARTER_COLS,
                *RATE_FEATURE_COLS,
                "last10_median",
                "proxy_line",
                *[f"pts_lag_{step}" for step in range(1, LAST10_GAMES + 1)],
            )
        )
        if name not in ready.columns
    ]
    ready = ready.merge(
        history.loc[:, ["game_id", "player_id", *attach]],
        on=["game_id", "player_id"],
        how="left",
    )
    ready["started_tonight"] = started_from_position(ready["start_position"])
    ready["pts_per_min"] = pd.to_numeric(ready["pts"], errors="coerce") / pd.to_numeric(
        ready["minutes"], errors="coerce"
    )
    return ready.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def add_proxy_line_features_any(frame: pd.DataFrame) -> pd.DataFrame:
    """Last-10 proxy line without the development-only guard."""
    work = frame.copy()
    if "season_year" in work.columns:
        work = work.drop(columns=["season_year"])
        restored = frame.loc[:, ["season_year"]].copy()
    else:
        restored = None
    lined = add_proxy_line_features(work)
    if restored is not None:
        lined["season_year"] = restored["season_year"].to_numpy()
    return lined


def development_fold_assignments(frame: pd.DataFrame) -> pd.DataFrame:
    """Expanding development folds. Holdout seasons must already be gone."""
    seasons = frame["season_year"].astype(str)
    if set(seasons) - set(DEV_SEASONS):
        raise ValueError("development folds cannot include holdout seasons")
    pieces = []
    for test_season in TEST_SEASONS:
        train_seasons = {season for season in DEV_SEASONS if season < test_season}
        in_fold = frame.loc[seasons.isin(train_seasons | {test_season})].copy()
        in_fold["fold_id"] = test_season
        in_fold["split"] = "train"
        in_fold.loc[in_fold["season_year"].astype(str).eq(test_season), "split"] = (
            "test"
        )
        pieces.append(in_fold)
    assigned = pd.concat(pieces, ignore_index=True)
    return assigned.sort_values(
        ["fold_id", "game_date", "game_id", "player_id"]
    ).reset_index(drop=True)


def fit_minutes_open(
    train: pd.DataFrame,
    apply: pd.DataFrame,
    features: Sequence[str] = MINUTES_FEATURES,
) -> dict[str, object]:
    """Locked 08 tree search on train, then predict apply rows."""
    if train.empty or apply.empty:
        raise ValueError("minutes fit needs train and apply rows")
    fold = pd.concat(
        [
            train.assign(split="train"),
            apply.assign(split="test"),
        ],
        ignore_index=True,
    )
    fold["game_date"] = pd.to_datetime(fold["game_date"])
    if train["game_date"].max() >= apply["game_date"].min():
        raise ValueError("training dates overlap or follow test dates")
    leaked = [
        name
        for name in features
        if name in {"minutes", "pts", "pts_per_min"}
    ]
    if leaked:
        raise ValueError(
            "same-game outcomes cannot be GBM features: " + ", ".join(leaked)
        )
    chosen = _select_params(
        train,
        features=features,
        target="minutes",
        param_grid=TREE_GRID,
        n_estimators=DEFAULT_N_ESTIMATORS,
        early_stopping_rounds=DEFAULT_EARLY_STOPPING_ROUNDS,
        sample_weight_col=None,
    )
    model = _make_regressor(chosen, int(chosen["n_estimators"]), None)
    model.fit(
        _numeric_features(train, features),
        _target_values(train, "minutes"),
        verbose=False,
    )
    predicted = np.asarray(
        model.predict(_numeric_features(apply, features)),
        dtype=float,
    )
    return {
        "model": model,
        "params": chosen,
        "predictions": pd.Series(predicted, index=apply.index, name="pred_min"),
    }


def fit_rate_open(
    train: pd.DataFrame,
    apply: pd.DataFrame,
    features: Sequence[str] = RATE_FEATURES,
) -> dict[str, object]:
    """Locked 05d minutes-weighted OLS rate, then predict apply rows."""
    prep, model, predicted = _fit_predict(
        train,
        apply,
        features,
        "pts_per_min",
        "ols",
        None,
        None,
        "minutes",
    )
    return {
        "preprocessor": prep,
        "model": model,
        "predictions": pd.Series(predicted, index=apply.index, name="pred_rate"),
    }


def walk_forward_starter_only(
    ready: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Development walk-forward minutes x rate with starter-only features."""
    assigned = development_fold_assignments(ready)
    pieces = []
    param_rows = []
    for fold_id, fold in assigned.groupby("fold_id", sort=True):
        train = fold.loc[fold["split"].eq("train")].copy()
        test = fold.loc[fold["split"].eq("test")].copy()
        minutes = fit_minutes_open(train, test)
        rate = fit_rate_open(train, test)
        piece = test.copy()
        piece["pred_min"] = minutes["predictions"].to_numpy()
        piece["pred_rate"] = rate["predictions"].to_numpy()
        piece["pred_pts"] = product_points(piece["pred_min"], piece["pred_rate"])
        pieces.append(piece)
        params = dict(minutes["params"])
        params["fold_id"] = fold_id
        param_rows.append(params)
    scored = pd.concat(pieces, ignore_index=True)
    scored.attrs.clear()
    return scored, pd.DataFrame(param_rows)


def fit_final_model(
    ready: pd.DataFrame,
) -> dict[str, object]:
    """Fit minutes and rate through 2025-26 and predict 2026-27 only."""
    seasons = ready["season_year"].astype(str)
    train = ready.loc[seasons.isin(FINAL_TRAIN_SEASONS)].copy()
    holdout = ready.loc[seasons.eq(HOLDOUT_SEASON)].copy()
    if train.empty or holdout.empty:
        raise ValueError("final fit needs training rows and 2026-27 rows")
    if train["game_date"].max() >= holdout["game_date"].min():
        raise ValueError("training dates must end before 2026-27")
    minutes = fit_minutes_open(train, holdout)
    rate = fit_rate_open(train, holdout)
    pred = holdout.copy()
    pred["pred_min"] = minutes["predictions"].to_numpy()
    pred["pred_rate"] = rate["predictions"].to_numpy()
    pred["pred_pts"] = product_points(pred["pred_min"], pred["pred_rate"])
    return {
        "minutes_model": minutes["model"],
        "minutes_params": minutes["params"],
        "rate_preprocessor": rate["preprocessor"],
        "rate_model": rate["model"],
        "predictions": pred,
        "train_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
    }
