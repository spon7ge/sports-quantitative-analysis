"""Squared-error XGBoost keeps 03's folds and leaves earlier notebooks alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from points.common.availability import AVAIL_ALL_FEATURES
from points.common.data import HOLDOUT_SEASONS
from points.common.features import RATE_FEATURES, add_linear_features
from points.common.gbm import (
    GBM_OBJECTIVE,
    GBM_SEED,
    MINUTES_FEATURES_GBM,
    RATE_FEATURES_GBM,
    TREE_GRID,
    fit_gbm_fold,
    fit_gbm_walk_forward,
    mean_gain_importance,
)
from points.common.linear import fit_walk_forward, product_points
from points.common.splits import fold_assignments, modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "08_gbm.ipynb"
EARLIER_NOTEBOOKS = (
    Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb",
)
TINY_GRID = (
    {"max_depth": 2, "learning_rate": 0.3, "min_child_weight": 1.0},
    {"max_depth": 3, "learning_rate": 0.3, "min_child_weight": 1.0},
)


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season_year": "2023-24",
        "player_id": 1,
        "player_name": "Test Player",
        "team_id": 10,
        "opp_team_id": 20,
        "game_id": "g000",
        "game_date": "2023-10-24",
        "matchup": "BOS vs. NYK",
        "minutes": 20.0,
        "pts": 10,
        "fga": 10,
        "fg3_a": 4,
        "fta": 2,
        "usg_pct": 0.20,
        "team_pts": 110,
        "opp_pts": 100,
        "team_pace": 100.0,
        "opp_pace": 99.0,
        "is_home": 1,
        "is_holdout": False,
        "player_team_spread": -4.5,
        "start_position": "G",
    }
    base.update(overrides)
    return base


def _season_slate(season: str, start: str, n_games: int = 14) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    specs = (
        (1, 10, 20, 1, 22.0, 10, "BOS vs. NYK", "G"),
        (2, 10, 20, 1, 18.0, 12, "BOS vs. NYK", "F"),
        (3, 20, 10, 0, 16.0, 8, "NYK @ BOS", "C"),
        (4, 20, 10, 0, 24.0, 16, "NYK @ BOS", ""),
    )
    for index, date in enumerate(dates):
        game_id = f"{season}-{index:03d}"
        for player_id, team_id, opp_id, is_home, mins, pts, matchup, start_pos in specs:
            rows.append(
                _row(
                    season_year=season,
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=team_id,
                    opp_team_id=opp_id,
                    game_id=game_id,
                    game_date=str(date.date()),
                    matchup=matchup,
                    minutes=mins + 0.1 * index + 0.3 * player_id,
                    pts=pts + (index % 3),
                    is_home=is_home,
                    start_position=start_pos,
                    team_pts=110 if team_id == 10 else 100,
                    opp_pts=100 if team_id == 10 else 110,
                    team_pace=100.0 if team_id == 10 else 98.0,
                )
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def _multi_season_frame() -> pd.DataFrame:
    starts = {
        "2018-19": "2018-10-16",
        "2019-20": "2019-10-22",
        "2020-21": "2020-12-22",
        "2021-22": "2021-10-19",
        "2022-23": "2022-10-18",
        "2023-24": "2023-10-24",
        "2024-25": "2024-10-22",
    }
    pieces = [
        _season_slate(season, start, n_games=14) for season, start in starts.items()
    ]
    return pd.concat(pieces, ignore_index=True)


def _ready_fold() -> pd.DataFrame:
    ready = add_linear_features(modeling_frame(_multi_season_frame()))
    ready["pts_per_min"] = ready["pts"] / ready["minutes"]
    assigned = fold_assignments(ready)
    return assigned.loc[assigned["fold_id"].eq("2021-22")].copy()


def test_gbm_uses_squarederror_and_05c_features() -> None:
    assert GBM_OBJECTIVE == "reg:squarederror"
    assert GBM_SEED == 42
    assert MINUTES_FEATURES_GBM == AVAIL_ALL_FEATURES
    assert RATE_FEATURES_GBM == RATE_FEATURES
    assert TREE_GRID
    keys = {(item["max_depth"], item["learning_rate"], item["min_child_weight"]) for item in TREE_GRID}
    assert len(keys) == len(TREE_GRID)
    for item in TREE_GRID:
        assert set(item) == {"max_depth", "learning_rate", "min_child_weight"}


def test_early_stopping_uses_last_training_season_only() -> None:
    fold = _ready_fold()
    result = fit_gbm_fold(
        fold,
        features=("season_minutes", "minutes_last5_mean", "is_home"),
        target="minutes",
        param_grid=TINY_GRID,
        n_estimators=40,
        early_stopping_rounds=5,
    )
    assert result["val_season"] == "2020-21"
    assert result["objective"] == "reg:squarederror"
    assert result["n_estimators"] >= 1
    test_index = fold.loc[fold["split"].eq("test")].index
    assert result["predictions"].index.equals(test_index)
    leaked = fold.copy()
    leaked.loc[leaked["split"].eq("test"), "minutes"] = 0.0
    leaked_result = fit_gbm_fold(
        leaked,
        features=("season_minutes", "minutes_last5_mean", "is_home"),
        target="minutes",
        param_grid=TINY_GRID,
        n_estimators=40,
        early_stopping_rounds=5,
    )
    assert leaked_result["max_depth"] == result["max_depth"]
    assert leaked_result["learning_rate"] == result["learning_rate"]
    assert leaked_result["min_child_weight"] == result["min_child_weight"]
    assert leaked_result["n_estimators"] == result["n_estimators"]
    pd.testing.assert_series_equal(
        leaked_result["predictions"],
        result["predictions"],
        check_names=False,
    )


def test_refit_uses_every_training_season() -> None:
    fold = _ready_fold()
    result = fit_gbm_fold(
        fold,
        features=("season_minutes", "minutes_last5_mean"),
        target="minutes",
        param_grid=TINY_GRID[:1],
        n_estimators=30,
        early_stopping_rounds=4,
    )
    train_seasons = set(
        fold.loc[fold["split"].eq("train"), "season_year"].astype(str)
    )
    assert set(result["refit_seasons"]) == train_seasons
    assert result["early_stop_fit_seasons"] == tuple(
        season for season in sorted(train_seasons) if season != "2020-21"
    )


def test_rate_model_weights_training_rows_by_minutes() -> None:
    fold = _ready_fold()
    weighted = fit_gbm_fold(
        fold,
        features=RATE_FEATURES,
        target="pts_per_min",
        param_grid=TINY_GRID[:1],
        n_estimators=30,
        early_stopping_rounds=4,
        sample_weight_col="minutes",
    )
    unweighted = fit_gbm_fold(
        fold,
        features=RATE_FEATURES,
        target="pts_per_min",
        param_grid=TINY_GRID[:1],
        n_estimators=30,
        early_stopping_rounds=4,
    )
    assert not np.allclose(
        weighted["predictions"].to_numpy(),
        unweighted["predictions"].to_numpy(),
    )


def test_walk_forward_and_importance_cover_each_test_season() -> None:
    ready = add_linear_features(modeling_frame(_multi_season_frame()))
    ready["pts_per_min"] = ready["pts"] / ready["minutes"]
    assigned = fold_assignments(ready)
    fitted = fit_gbm_walk_forward(
        assigned,
        features=("season_minutes", "minutes_last5_mean", "is_home"),
        target="minutes",
        param_grid=TINY_GRID[:1],
        n_estimators=25,
        early_stopping_rounds=4,
    )
    test = assigned.loc[assigned["split"].eq("test")]
    assert fitted["predictions"].index.equals(test.index)
    assert set(fitted["params"]["fold_id"]) == set(test["fold_id"])
    importance = mean_gain_importance(fitted["importance"])
    assert set(importance["feature"]) == {
        "season_minutes",
        "minutes_last5_mean",
        "is_home",
    }
    assert importance["gain"].ge(0).all()


def test_product_points_still_multiplies_minutes_and_rate() -> None:
    product = product_points(pd.Series([30.0, 20.0]), pd.Series([0.5, 0.4]))
    assert product.tolist() == pytest.approx([15.0, 8.0])
    linear = fit_walk_forward(
        fold_assignments(
            add_linear_features(modeling_frame(_multi_season_frame())).assign(
                pts_per_min=lambda d: d["pts"] / d["minutes"]
            )
        ),
        features=("season_minutes", "minutes_last5_mean"),
        target="minutes",
        estimator="ols",
    )
    assert linear["predictions"].notna().all()


def test_holdout_rows_cannot_enter_a_gbm_fold() -> None:
    fold = _ready_fold()
    leaked = pd.concat(
        [fold, fold.head(2).assign(season_year="2025-26")],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        fit_gbm_fold(
            leaked,
            features=("season_minutes", "minutes_last5_mean"),
            target="minutes",
            param_grid=TINY_GRID[:1],
            n_estimators=10,
            early_stopping_rounds=2,
        )
    assert "2025-26" in HOLDOUT_SEASONS


def test_notebook_setup_imports_gbm_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.gbm import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.gbm")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_earlier_notebooks_are_left_unchanged() -> None:
    for path in EARLIER_NOTEBOOKS:
        text = path.read_text()
        assert "points.common.gbm" not in text
        assert "08_gbm" not in text
        assert "GBM_OBJECTIVE" not in text
