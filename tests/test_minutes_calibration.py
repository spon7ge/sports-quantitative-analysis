import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.minutes.minutes_distribution import (
    MinutesDistribution,
    fit_minutes_calibration,
)


def test_default_minutes_calibration_flags_are_off():
    rows = _predictions([(True, 32.0, 26.0), (True, 32.0, 38.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)

    assert distribution.minutes_spread_scale == 1.0
    assert distribution.starter_minutes_bias == 0.0


def test_spread_scale_widens_minute_draws_without_moving_the_mean():
    rows = _predictions(
        [
            (True, 32.0, 24.0),
            (True, 32.0, 40.0),
            (False, 16.0, 8.0),
            (False, 16.0, 24.0),
        ]
    )
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = _rotation()
    base = distribution.summary(rotation, n=3_000, seed=11)

    distribution.minutes_spread_scale = 1.5
    wide = distribution.summary(rotation, n=3_000, seed=11)

    assert wide.loc[1, "sd"] > base.loc[1, "sd"] * 1.15
    assert wide["mean"].sum() == pytest.approx(240)
    np.testing.assert_allclose(wide["mean"], base["mean"], atol=0.4)


def test_starter_minutes_bias_moves_thirty_plus_starters_and_keeps_240():
    rows = _predictions([(True, 34.0, 34.0), (False, 14.0, 14.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [34.0] * 5 + [14.0] * 5,
            "starter": [True] * 5 + [False] * 5,
        },
        index=pd.Index(range(1, 11), name="player_id"),
    )
    base = distribution.summary(rotation, n=200, seed=4)

    distribution.starter_minutes_bias = -1.5
    corrected = distribution.summary(rotation, n=200, seed=4)

    # Team minutes still sum to 240, so part of the starter cut is given back.
    assert corrected.loc[1, "mean"] < base.loc[1, "mean"] - 0.5
    assert corrected.loc[6, "mean"] > base.loc[6, "mean"] + 0.5
    assert corrected["mean"].sum() == pytest.approx(240)
    sampled = distribution.sample(rotation, np.random.default_rng(4))
    assert sampled.sum() == pytest.approx(240)


def test_starter_minutes_bias_does_not_move_starters_under_thirty():
    rows = _predictions([(True, 28.0, 28.0), (False, 16.0, 16.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [28.0] * 5 + [20.0] * 5,
            "starter": [True] * 5 + [False] * 5,
        },
        index=pd.Index(range(1, 11), name="player_id"),
    )
    base = distribution.summary(rotation, n=100, seed=5)

    distribution.starter_minutes_bias = -1.5
    corrected = distribution.summary(rotation, n=100, seed=5)

    np.testing.assert_allclose(corrected["mean"], base["mean"], atol=1e-9)


def test_fit_minutes_calibration_uses_only_games_before_the_date():
    prior = _played_games(
        dates=["2026-11-01"] * 8,
        proj_min=[34.0] * 4 + [18.0] * 4,
        pred_min=[34.0] * 4 + [18.0] * 4,
        actual_min=[32.0, 32.0, 32.0, 32.0, 12.0, 24.0, 12.0, 24.0],
        sd_min=[3.0] * 8,
    )
    future = _played_games(
        dates=["2026-11-10"] * 8,
        proj_min=[34.0] * 8,
        pred_min=[34.0] * 8,
        actual_min=[20.0] * 8,
        sd_min=[4.0] * 8,
    )
    rows = pd.concat([prior, future], ignore_index=True)

    fitted = fit_minutes_calibration(rows, before="2026-11-10", min_player_games=4)

    assert fitted["n_player_games"] == 8
    assert fitted["starter_minutes_bias"] == pytest.approx(-2.0)
    assert fitted["minutes_spread_scale"] > 1.0


def test_fit_minutes_calibration_stays_off_without_enough_prior_games():
    rows = _played_games(
        dates=["2026-11-01"] * 3,
        proj_min=[34.0, 34.0, 18.0],
        pred_min=[34.0, 34.0, 18.0],
        actual_min=[32.0, 31.0, 19.0],
        sd_min=[4.0, 4.0, 4.0],
    )

    fitted = fit_minutes_calibration(rows, before="2026-11-02", min_player_games=20)

    assert fitted["minutes_spread_scale"] == 1.0
    assert fitted["starter_minutes_bias"] == 0.0
    assert fitted["n_player_games"] == 3


def _rotation():
    return pd.DataFrame(
        {
            "proj_min": [32.0] * 5 + [16.0] * 5,
            "starter": [True] * 5 + [False] * 5,
        },
        index=pd.Index(range(1, 11), name="player_id"),
    )


def _predictions(values, dates=None):
    if dates is None:
        dates = pd.date_range("2026-01-01", periods=len(values))
    return pd.DataFrame(
        {
            "starting": [int(starter) for starter, _, _ in values],
            "pred": [pred for _, pred, _ in values],
            "min": [actual for _, _, actual in values],
            "game_date": pd.to_datetime(dates),
        }
    )


def _played_games(dates, proj_min, pred_min, actual_min, sd_min):
    return pd.DataFrame(
        {
            "date": dates,
            "played": True,
            "proj_min": proj_min,
            "pred_min": pred_min,
            "actual_min": actual_min,
            "sd_min": sd_min,
        }
    )
