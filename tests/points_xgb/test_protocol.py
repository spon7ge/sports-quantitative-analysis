"""Walk-forward protocol for the NBA points XGBoost model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from points_xgb.protocol import (
    HOLDOUT_SEASON,
    LAST_DEV_TEST_SEASON,
    MIN_TRAIN_SEASONS,
    RECENT_WINDOW_SEASONS,
    assert_pregame_features,
    development_folds,
    inner_date_folds,
    point_scores,
    require_development_only,
    run_development,
    score_holdout_once,
    score_table,
    train_seasons_for_window,
)


def _season_dates(season: str) -> list[str]:
    start_year = int(season[:4])
    return [
        f"{start_year}-10-22",
        f"{start_year}-10-22",
        f"{start_year}-10-23",
        f"{start_year + 1}-01-05",
        f"{start_year + 1}-03-01",
    ]


def _panel(seasons: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    player = 1
    for season in seasons:
        for i, date in enumerate(_season_dates(season)):
            rows.append(
                {
                    "season_year": season,
                    "game_date": pd.Timestamp(date),
                    "game_id": f"{season}-{i}",
                    "player_id": player,
                    "season_type": "Regular Season",
                    "pts": 10.0 + i,
                    "season_pts_mean": 9.0 + i,
                    "pts_mean_10": 8.5 + i,
                    "x": float(i),
                }
            )
    return pd.DataFrame(rows)


SEASONS = (
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
)


def test_expanding_folds_match_the_stated_season_walk_forward():
    frame = _panel(SEASONS)
    folds = development_folds(frame)

    assert [fold["test_season"] for fold in folds] == [
        "2022-23",
        "2023-24",
        "2024-25",
    ]
    assert folds[0]["train_seasons"] == ("2020-21", "2021-22")
    assert folds[1]["train_seasons"] == ("2020-21", "2021-22", "2022-23")
    assert folds[2]["train_seasons"] == (
        "2020-21",
        "2021-22",
        "2022-23",
        "2023-24",
    )
    assert LAST_DEV_TEST_SEASON == "2024-25"
    assert HOLDOUT_SEASON == "2025-26"
    assert MIN_TRAIN_SEASONS == 2


def test_holdout_season_never_enters_a_development_fold():
    frame = _panel(SEASONS)
    for fold in development_folds(frame):
        train = frame.loc[fold["train_mask"]]
        test = frame.loc[fold["test_mask"]]
        assert HOLDOUT_SEASON not in set(train["season_year"])
        assert HOLDOUT_SEASON not in set(test["season_year"])
        assert set(test["season_year"]) == {fold["test_season"]}


def test_splits_are_by_game_date_and_never_share_a_night():
    frame = _panel(SEASONS)
    for fold in development_folds(frame):
        train_dates = set(pd.to_datetime(frame.loc[fold["train_mask"], "game_date"]))
        test_dates = set(pd.to_datetime(frame.loc[fold["test_mask"], "game_date"]))
        assert train_dates.isdisjoint(test_dates)
        assert max(train_dates) < min(test_dates)
        night = frame["game_date"].eq(pd.Timestamp("2022-10-22"))
        sides = []
        if bool((fold["train_mask"] & night).any()):
            sides.append("train")
        if bool((fold["test_mask"] & night).any()):
            sides.append("test")
        assert len(sides) <= 1
        assert not np.any(fold["train_mask"] & fold["test_mask"])


def test_later_first_season_still_walks_forward_through_2024_25():
    frame = _panel(("2021-22", "2022-23", "2023-24", "2024-25", "2025-26"))
    folds = development_folds(frame)
    assert [fold["test_season"] for fold in folds] == ["2023-24", "2024-25"]
    assert folds[0]["train_seasons"] == ("2021-22", "2022-23")


def test_recent_window_keeps_only_the_last_three_train_seasons():
    assert RECENT_WINDOW_SEASONS == 3
    assert train_seasons_for_window(
        ("2020-21", "2021-22", "2022-23", "2023-24"),
        window="all",
    ) == ("2020-21", "2021-22", "2022-23", "2023-24")
    assert train_seasons_for_window(
        ("2020-21", "2021-22", "2022-23", "2023-24"),
        window="recent",
    ) == ("2021-22", "2022-23", "2023-24")


def test_inner_tuning_folds_stay_inside_the_training_period():
    frame = _panel(SEASONS)
    outer = development_folds(frame)[0]
    train = frame.loc[outer["train_mask"]].reset_index(drop=True)
    inner = inner_date_folds(train, n_folds=2)

    test_dates = set(pd.to_datetime(frame.loc[outer["test_mask"], "game_date"]))
    holdout_dates = set(
        pd.to_datetime(frame.loc[frame["season_year"].eq(HOLDOUT_SEASON), "game_date"])
    )
    for fold in inner:
        inner_train_dates = set(
            pd.to_datetime(train.loc[fold["train_mask"], "game_date"])
        )
        inner_val_dates = set(pd.to_datetime(train.loc[fold["val_mask"], "game_date"]))
        assert inner_train_dates.isdisjoint(inner_val_dates)
        assert max(inner_train_dates) < min(inner_val_dates)
        assert inner_train_dates.isdisjoint(test_dates)
        assert inner_val_dates.isdisjoint(test_dates)
        assert inner_val_dates.isdisjoint(holdout_dates)


def test_require_development_only_rejects_holdout_rows():
    frame = _panel(SEASONS)
    with pytest.raises(ValueError, match="2025-26"):
        require_development_only(frame)


def test_point_scores_are_mae_and_mean_bias():
    scores = point_scores([10.0, 20.0, 30.0], [12.0, 18.0, 30.0])
    assert scores["mae"] == pytest.approx(4.0 / 3.0)
    assert scores["bias"] == pytest.approx(0.0)
    assert scores["n"] == 3


def test_score_table_compares_against_season_and_last_10_averages():
    frame = pd.DataFrame(
        {
            "pts": [10.0, 20.0, 30.0],
            "season_pts_mean": [11.0, 19.0, 28.0],
            "pts_mean_10": [9.0, 18.0, 27.0],
        }
    )
    table = score_table(frame, pred=[10.0, 21.0, 29.0])
    assert list(table["model"]) == ["xgboost", "season_average", "last_10"]
    xgb = table.set_index("model").loc["xgboost"]
    season = table.set_index("model").loc["season_average"]
    last_10 = table.set_index("model").loc["last_10"]
    assert xgb["mae"] == pytest.approx(2.0 / 3.0)
    assert season["mae"] == pytest.approx(4.0 / 3.0)
    assert last_10["mae"] == pytest.approx(2.0)
    assert xgb["bias"] == pytest.approx(0.0)


def test_pregame_guard_rejects_same_game_outcomes():
    assert_pregame_features(["pts_mean_10", "season_pts_mean"])
    with pytest.raises(AssertionError, match="pts"):
        assert_pregame_features(["pts_mean_10", "pts"])
    with pytest.raises(AssertionError, match="minutes"):
        assert_pregame_features(["minutes"])


def test_development_tunes_inside_train_and_compares_both_windows(monkeypatch):
    frame = _panel(SEASONS)

    class _Fake:
        def __init__(self, **kwargs):
            self.params = kwargs

        def fit(self, X, y, eval_set=None, verbose=False):
            return self

        def predict(self, X):
            return np.full(len(X), 12.0)

    monkeypatch.setattr("points_xgb.protocol.XGBRegressor", _Fake)
    result = run_development(
        frame,
        features=["x"],
        param_grid=[{"max_depth": 2}, {"max_depth": 3}],
        n_inner_folds=2,
    )
    assert set(result["windows"]) == {"all", "recent"}
    assert "2025-26" not in set(result["oof"]["season_year"])
    for window in result["windows"].values():
        assert list(window["scores"]["model"]) == [
            "xgboost",
            "season_average",
            "last_10",
        ]
        for fold in window["folds"]:
            assert set(fold["tuned_on_seasons"]).isdisjoint({fold["test_season"]})
            assert HOLDOUT_SEASON not in fold["tuned_on_seasons"]


def test_real_xgboost_smoke_scores_a_development_fold():
    frame = _panel(SEASONS)
    result = run_development(
        frame,
        features=["x"],
        param_grid=[{"max_depth": 2, "n_estimators": 8, "learning_rate": 0.3}],
        n_inner_folds=2,
    )
    scores = result["windows"]["all"]["scores"].set_index("model")
    assert scores.loc["xgboost", "n"] > 0
    assert np.isfinite(scores.loc["xgboost", "mae"])
    assert "2025-26" not in set(result["oof"]["season_year"])


def test_holdout_is_scored_only_after_development(monkeypatch):
    frame = _panel(SEASONS)

    class _Fake:
        def __init__(self, **kwargs):
            self.params = kwargs

        def fit(self, X, y, eval_set=None, verbose=False):
            return self

        def predict(self, X):
            return np.full(len(X), 11.0)

    monkeypatch.setattr("points_xgb.protocol.XGBRegressor", _Fake)
    development = run_development(
        frame,
        features=["x"],
        param_grid=[{"max_depth": 2}],
        n_inner_folds=2,
    )
    holdout = score_holdout_once(
        frame,
        features=["x"],
        development=development,
    )
    assert set(holdout["frame"]["season_year"]) == {HOLDOUT_SEASON}
    assert list(holdout["scores"]["all"]["model"]) == [
        "xgboost",
        "season_average",
        "last_10",
    ]
    with pytest.raises(ValueError, match="once"):
        score_holdout_once(frame, features=["x"], development=development)
