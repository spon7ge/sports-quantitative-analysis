import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from game_simulation_engine.minutes.minutes_report import (
    big_miss_report, bias_report, feature_importance, score, subgroup_report,
)


def make_predictions():
    return pd.DataFrame({
        "min": [10.0, 20, 30, 36],
        "pred": [14.0, 20, 28, 33],
        "min_last_5": [12.0, 24, 30, 30],
        "min_ewm_5": [11.0, 22, 31, 34],
        "season_average": [np.nan, 21, 29, 35],
        "starting": [0, 0, 1, 1],
    })


def test_score_uses_only_games_every_baseline_can_score():
    metrics = score(make_predictions())

    assert metrics["n_player_games"] == 3
    assert metrics["mae"] == pytest.approx((0 + 2 + 3) / 3)
    assert metrics["last_5_mae"] == pytest.approx((4 + 0 + 6) / 3)
    assert metrics["ewm_5_mae"] == pytest.approx((2 + 1 + 2) / 3)
    assert metrics["season_avg_mae"] == pytest.approx((1 + 1 + 1) / 3)
    assert metrics["gap"] == pytest.approx(1 - 5 / 3)


def test_subgroup_report_splits_starters_and_bench():
    report = subgroup_report(make_predictions()).set_index("group")

    assert list(report.index) == ["all", "starters", "bench"]
    assert report.loc["starters", "n_player_games"] == 2
    assert report.loc["bench", "n_player_games"] == 1


def test_bias_report_is_mean_signed_error_by_predicted_minutes():
    report = bias_report(make_predictions()).set_index("predicted minutes")

    assert report.loc["under 15", "mean_signed_error"] == 4
    assert report.loc["15 to 25", "mean_signed_error"] == 0
    assert report.loc["25 to 30", "mean_signed_error"] == -2
    assert report.loc["30 and up", "mean_signed_error"] == -3


def make_big_misses():
    # Game 1 is a 25-point blowout; games 2 and 3 are close.
    games = {"g1": ("2025-01-01", 25), "g2": ("2025-01-03", 5), "g3": ("2025-01-05", 5)}
    plays = [
        ("g1", "A", 30, 0.0),   # listed but did not play: late scratch
        ("g1", "B", 30, 12),    # far under, then misses g2: injury exit
        ("g1", "C", 30, 15),    # far under in the blowout
        ("g2", "C", 20, 20),
        ("g2", "D", 30, 15),    # far under in a close game, plays next game: real miss
        ("g2", "E", 20, 25),    # off by 5, not a big miss
        ("g3", "B", 20, 20), ("g3", "C", 20, 20), ("g3", "D", 20, 20), ("g3", "E", 20, 20),
    ]
    return pd.DataFrame([
        {"team_id": 1, "season_year": "2024-25", "game_id": game, "game_date": pd.Timestamp(games[game][0]),
         "player_id": player, "pred": pred, "min": actual, "team_pts": 100 + games[game][1], "opp_pts": 100}
        for game, player, pred, actual in plays
    ])


def test_feature_importance_ranks_by_share_of_gain():
    signal = np.arange(40, dtype=float)
    frame = pd.DataFrame({
        "signal": signal,
        "noise": np.random.default_rng(0).normal(size=40),
        "unused": 1.0,
    })
    model = XGBRegressor(n_estimators=5, max_depth=1, random_state=0)
    model.fit(frame, signal)

    report = feature_importance(model)

    assert list(report.columns) == ["feature", "share"]
    assert report["feature"].iloc[0] == "signal"
    assert report["share"].is_monotonic_decreasing
    assert report["share"].sum() == pytest.approx(1)
    assert report.set_index("feature").loc["unused", "share"] == 0


def test_feature_importance_rejects_an_unfitted_model():
    with pytest.raises(RuntimeError, match="named features"):
        feature_importance(XGBRegressor())


def test_big_miss_report_sorts_each_miss_into_one_cause():
    report = big_miss_report(make_big_misses()).set_index("cause")

    assert report["n_player_games"].to_dict() == {
        "late scratch": 1, "early injury exit": 1, "blowout": 1, "real model miss": 1,
    }
    assert report["share_of_big_misses"].sum() == pytest.approx(1)
    assert report.loc["early injury exit", "mean_predicted"] == 30
    assert report.loc["early injury exit", "mean_actual"] == 12
    assert report.loc["late scratch", "mean_signed_error"] == 30
