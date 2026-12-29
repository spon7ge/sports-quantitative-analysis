"""Minutes tuning stays inside training seasons and leaves earlier notebooks alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.availability import AVAIL_ALL_FEATURES
from points.common.data import HOLDOUT_SEASONS
from points.common.features import add_linear_features
from points.common.gbm import GBM_OBJECTIVE, GBM_SEED, MINUTES_FEATURES_GBM, TREE_GRID
from points.common.splits import fold_assignments, modeling_frame
from points.common.tune import (
    SEARCH_BOUNDS,
    SEARCH_N,
    SEARCH_SEED,
    edge_hits,
    fit_tuned_minutes_fold,
    keep_tuned_minutes,
    random_search_configs,
    validation_seasons,
)

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "08b_tune_minutes.ipynb"
EARLIER_NOTEBOOKS = (
    Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05d_rate.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "08_gbm.ipynb",
)
TINY_CONFIGS = (
    {
        "max_depth": 2,
        "learning_rate": 0.3,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.3,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },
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
    assigned = fold_assignments(ready)
    return assigned.loc[assigned["fold_id"].eq("2021-22")].copy()


def test_search_keeps_08_grid_and_stays_inside_bounds() -> None:
    configs = random_search_configs()
    assert SEARCH_N == 60
    assert SEARCH_SEED == GBM_SEED == 42
    assert len(configs) == 60
    keys = {
        (
            item["max_depth"],
            item["learning_rate"],
            item["min_child_weight"],
            item["subsample"],
            item["colsample_bytree"],
            item["reg_lambda"],
            item["reg_alpha"],
        )
        for item in configs
    }
    assert len(keys) == 60
    for item in TREE_GRID:
        assert any(
            config["max_depth"] == item["max_depth"]
            and config["learning_rate"] == item["learning_rate"]
            and config["min_child_weight"] == item["min_child_weight"]
            and config["subsample"] == 0.8
            and config["colsample_bytree"] == 0.8
            and config["reg_lambda"] == 1.0
            and config["reg_alpha"] == 0.0
            for config in configs
        )
    for config in configs:
        assert SEARCH_BOUNDS["max_depth"][0] <= config["max_depth"] <= SEARCH_BOUNDS["max_depth"][1]
        assert SEARCH_BOUNDS["learning_rate"][0] <= config["learning_rate"] <= SEARCH_BOUNDS["learning_rate"][1]
        assert (
            SEARCH_BOUNDS["min_child_weight"][0]
            <= config["min_child_weight"]
            <= SEARCH_BOUNDS["min_child_weight"][1]
        )
        assert SEARCH_BOUNDS["subsample"][0] <= config["subsample"] <= SEARCH_BOUNDS["subsample"][1]
        assert (
            SEARCH_BOUNDS["colsample_bytree"][0]
            <= config["colsample_bytree"]
            <= SEARCH_BOUNDS["colsample_bytree"][1]
        )
        assert SEARCH_BOUNDS["reg_lambda"][0] <= config["reg_lambda"] <= SEARCH_BOUNDS["reg_lambda"][1]
        assert SEARCH_BOUNDS["reg_alpha"][0] <= config["reg_alpha"] <= SEARCH_BOUNDS["reg_alpha"][1]
    assert MINUTES_FEATURES_GBM == AVAIL_ALL_FEATURES
    assert GBM_OBJECTIVE == "reg:squarederror"


def test_validation_uses_last_two_training_seasons() -> None:
    assert validation_seasons(("2018-19", "2019-20", "2020-21")) == ("2019-20", "2020-21")
    assert validation_seasons(("2018-19", "2019-20")) == ("2019-20",)


def test_edge_hits_flag_search_bounds() -> None:
    interior = {
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.5,
    }
    edge = dict(interior)
    edge["max_depth"] = 7
    edge["reg_alpha"] = 0.0
    assert edge_hits(interior) == ()
    assert set(edge_hits(edge)) == {"max_depth", "reg_alpha"}


def test_tuning_ignores_test_scores() -> None:
    fold = _ready_fold()
    result = fit_tuned_minutes_fold(
        fold,
        features=("season_minutes", "minutes_last5_mean", "is_home"),
        configs=TINY_CONFIGS,
        n_estimators=30,
        early_stopping_rounds=4,
    )
    assert result["val_seasons"] == ("2019-20", "2020-21")
    assert result["objective"] == "reg:squarederror"
    assert result["n_estimators"] >= 1
    leaked = fold.copy()
    leaked.loc[leaked["split"].eq("test"), "minutes"] = 0.0
    leaked_result = fit_tuned_minutes_fold(
        leaked,
        features=("season_minutes", "minutes_last5_mean", "is_home"),
        configs=TINY_CONFIGS,
        n_estimators=30,
        early_stopping_rounds=4,
    )
    for name in (
        "max_depth",
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "n_estimators",
    ):
        assert leaked_result[name] == result[name]
    pd.testing.assert_series_equal(
        leaked_result["predictions"],
        result["predictions"],
        check_names=False,
    )


def test_refit_uses_every_training_season() -> None:
    fold = _ready_fold()
    result = fit_tuned_minutes_fold(
        fold,
        features=("season_minutes", "minutes_last5_mean"),
        configs=TINY_CONFIGS[:1],
        n_estimators=20,
        early_stopping_rounds=3,
    )
    train_seasons = set(fold.loc[fold["split"].eq("train"), "season_year"].astype(str))
    assert set(result["refit_seasons"]) == train_seasons
    assert "2021-22" not in result["refit_seasons"]


def test_keep_rule_needs_one_hundredth_and_interval_below_zero() -> None:
    assert keep_tuned_minutes(4.817, 4.827, -0.015, -0.002) is True
    assert keep_tuned_minutes(4.818, 4.827, -0.012, -0.001) is False
    assert keep_tuned_minutes(4.810, 4.827, -0.020, 0.001) is False
    assert keep_tuned_minutes(4.830, 4.827, -0.001, 0.010) is False


def test_holdout_rows_cannot_enter_a_tune_fold() -> None:
    fold = _ready_fold()
    leaked = pd.concat(
        [fold, fold.head(2).assign(season_year="2025-26")],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        fit_tuned_minutes_fold(
            leaked,
            features=("season_minutes", "minutes_last5_mean"),
            configs=TINY_CONFIGS[:1],
            n_estimators=10,
            early_stopping_rounds=2,
        )
    assert "2025-26" in HOLDOUT_SEASONS


def test_notebook_setup_imports_tune_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.tune import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.tune")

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
        assert "points.common.tune" not in text
        assert "08b_tune_minutes" not in text
        assert "SEARCH_N" not in text
