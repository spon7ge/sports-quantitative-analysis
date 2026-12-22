import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.minutes.minutes_distribution import MinutesDistribution


def test_errors_are_actual_minus_prediction_and_use_role_bucket():
    rows = _predictions(
        [
            (True, 32.0, 20.0),
            (False, 32.0, 38.0),
        ]
    )
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)

    starter_error = distribution.sample_error(True, 32.0, np.random.default_rng(1))
    bench_error = distribution.sample_error(False, 32.0, np.random.default_rng(1))

    assert starter_error == -12
    assert bench_error == 6


def test_sparse_exact_pool_falls_back_to_same_minutes_bucket():
    rows = _predictions(
        [
            (True, 20.0, 40.0),
            (False, 20.0, 18.0),
            (False, 21.0, 19.0),
        ]
    )
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=2)

    error = distribution.sample_error(True, 20.0, np.random.default_rng(2))

    assert error == -2


def test_sample_clips_each_draw_at_the_players_minutes_cap():
    rows = _predictions([(True, 40.0, 40.0), (False, 20.0, 44.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 5 + [20.0, 20.0],
            "starter": [True] * 5 + [False, False],
            "min_cap": [48.0] * 5 + [24.0, 48.0],
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )

    sampled = distribution.sample(rotation, np.random.default_rng(3))

    assert sampled.sum() == pytest.approx(240)
    # Bench player 6 draws 44 minutes; his cap is 24.
    assert sampled.loc[6] <= 24.0 + 1e-9


def test_sample_clips_dnp_and_rescales_team_to_240_with_physical_cap():
    rows = _predictions([(True, 40.0, 40.0), (False, 10.0, 0.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0, 40.0, 40.0, 40.0, 40.0, 10.0],
            "starter": [True, True, True, True, True, False],
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )

    sampled = distribution.sample(rotation, np.random.default_rng(3))

    assert sampled.sum() == pytest.approx(240)
    assert sampled.between(0, 48).all()
    assert sampled.loc[6] == 0


def test_player_who_draws_did_not_play_gets_zero_and_team_still_fills_240():
    rows = _predictions([(True, 30.0, 30.0), (False, 20.0, 20.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [36.0] * 5 + [30.0, 30.0],
            "starter": [True] * 5 + [False, False],
            "play_prob": [1.0] * 6 + [0.0],
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )

    sampled = distribution.sample(rotation, np.random.default_rng(4))

    assert sampled.loc[7] == 0
    assert sampled.drop(7).gt(0).all()
    assert sampled.sum() == pytest.approx(240)


def test_play_prob_sets_how_often_a_player_dresses():
    rows = _predictions([(True, 30.0, 30.0), (False, 20.0, 20.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [36.0] * 5 + [30.0, 30.0],
            "starter": [True] * 5 + [False, False],
            "play_prob": [1.0] * 6 + [0.3],
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )
    rng = np.random.default_rng(5)

    played = [distribution.sample(rotation, rng).loc[7] > 0 for _ in range(2_000)]

    assert np.mean(played) == pytest.approx(0.3, abs=0.03)


def test_five_player_floor_never_revives_a_player_who_did_not_play():
    rows = _predictions([(True, 40.0, 0.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 6,
            "starter": [True] * 6,
            "play_prob": [0.0] + [1.0] * 5,
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )

    sampled = distribution.sample(rotation, np.random.default_rng(6))

    assert sampled.loc[1] == 0
    assert sampled.drop(1).tolist() == pytest.approx([48.0] * 5)


def test_team_short_of_five_dresses_its_likeliest_scratches():
    rows = _predictions([(True, 30.0, 30.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 6,
            "starter": [True] * 6,
            "play_prob": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )
    rotation.loc[4, "play_prob"] = 1e-9
    rotation.loc[5, "play_prob"] = 2e-9

    sampled = distribution.sample(rotation, np.random.default_rng(8))

    assert sampled.gt(0).sum() == 5
    assert sampled.loc[6] == 0
    assert sampled.sum() == pytest.approx(240)


@pytest.mark.parametrize("bad", [-0.1, 1.5, np.nan])
def test_play_prob_must_be_a_probability(bad):
    rows = _predictions([(True, 30.0, 30.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 6,
            "starter": [True] * 6,
            "play_prob": [1.0] * 5 + [bad],
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )

    with pytest.raises(ValueError, match="play_prob"):
        distribution.sample(rotation, np.random.default_rng(0))


def test_summary_has_one_row_per_player_with_spread_and_dnp_chance():
    rows = _predictions(
        [
            (True, 32.0, 26.0),
            (True, 32.0, 38.0),
            (False, 20.0, 14.0),
            (False, 20.0, 26.0),
        ]
    )
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [36.0] * 5 + [30.0, 30.0],
            "starter": [True] * 5 + [False, False],
            "play_prob": [1.0] * 6 + [0.25],
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )

    summary = distribution.summary(rotation, n=4_000, seed=1)

    assert list(summary.index) == list(range(1, 8))
    assert list(summary.columns) == [
        "proj_min",
        "mean",
        "sd",
        "p10",
        "p50",
        "p90",
        "p_dnp",
    ]
    assert (summary["p10"] <= summary["p50"]).all()
    assert (summary["p50"] <= summary["p90"]).all()
    assert summary.loc[1, "sd"] > 0
    assert summary.loc[1, "p_dnp"] == 0
    assert summary.loc[7, "p_dnp"] == pytest.approx(0.75, abs=0.03)
    assert summary["mean"].sum() == pytest.approx(240)


def test_summary_matches_projection_when_every_error_is_zero():
    rows = _predictions([(True, 40.0, 40.0), (False, 20.0, 20.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {"proj_min": [40.0] * 5 + [20.0, 20.0], "starter": [True] * 5 + [False] * 2},
        index=pd.Index(range(1, 8), name="player_id"),
    )

    summary = distribution.summary(rotation, n=50, seed=2)

    np.testing.assert_allclose(summary["mean"], rotation["proj_min"])
    np.testing.assert_allclose(summary["sd"], 0, atol=1e-9)


def test_summary_reports_chance_of_clearing_each_minute_line():
    rows = _predictions([(True, 30.0, 25.0), (True, 30.0, 35.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {"proj_min": [30.0] * 8, "starter": [True] * 8},
        index=pd.Index(range(1, 9), name="player_id"),
    )

    summary = distribution.summary(rotation, n=2_000, seed=3, over=[0.5, 29.5, 47.5])

    assert summary["p_over_0.5"].eq(1).all()
    assert summary["p_over_47.5"].eq(0).all()
    assert summary["p_over_29.5"].between(0.3, 0.7).all()


def test_summary_is_reproducible_for_the_same_seed():
    rows = _predictions([(True, 30.0, 25.0), (True, 30.0, 35.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {"proj_min": [30.0] * 8, "starter": [True] * 8},
        index=pd.Index(range(1, 9), name="player_id"),
    )

    first = distribution.summary(rotation, n=200, seed=9)
    second = distribution.summary(rotation, n=200, seed=9)

    pd.testing.assert_frame_equal(first, second)


def test_summary_needs_at_least_one_draw():
    rows = _predictions([(True, 30.0, 30.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {"proj_min": [48.0] * 5, "starter": [True] * 5},
        index=pd.Index(range(1, 6), name="player_id"),
    )

    with pytest.raises(ValueError, match="n"):
        distribution.summary(rotation, n=0)


def test_sampling_is_reproducible_for_the_same_seed():
    rows = _predictions(
        [
            (True, 32.0, 25.0),
            (True, 32.0, 38.0),
            (False, 18.0, 0.0),
            (False, 18.0, 25.0),
        ]
    )
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    rotation = pd.DataFrame(
        {
            "proj_min": [32.0] * 5 + [18.0, 18.0],
            "starter": [True] * 5 + [False, False],
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )

    first = distribution.sample(rotation, np.random.default_rng(7))
    second = distribution.sample(rotation, np.random.default_rng(7))

    pd.testing.assert_series_equal(first, second)


def test_distribution_round_trips_with_window_metadata(tmp_path):
    rows = _predictions(
        [(True, 30.0, 28.0), (False, 12.0, 0.0)],
        dates=["2026-03-01", "2026-04-01"],
    )
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    path = tmp_path / "minutes_errors.joblib"

    written = distribution.save(path)
    loaded = MinutesDistribution.load(path)

    assert written == path
    assert loaded.n_player_games == 2
    assert loaded.as_of == pd.Timestamp("2026-04-01")
    assert loaded.pool_counts == distribution.pool_counts


def test_load_accepts_artifact_saved_under_the_old_simulator_package(tmp_path):
    import sys
    import types

    rows = _predictions([(True, 30.0, 28.0)])
    distribution = MinutesDistribution.from_predictions(rows, min_pool_size=1)
    path = tmp_path / "legacy_minutes_errors.joblib"
    legacy = "simulator.minutes.minutes_distribution"
    original = MinutesDistribution.__module__
    parents = {
        name: sys.modules.get(name) for name in ("simulator", "simulator.minutes")
    }
    for name in parents:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules[legacy] = sys.modules[original]
    MinutesDistribution.__module__ = legacy
    try:
        distribution.save(path)
    finally:
        MinutesDistribution.__module__ = original
        sys.modules.pop(legacy, None)
        for name, previous in parents.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    loaded = MinutesDistribution.load(path)

    assert isinstance(loaded, MinutesDistribution)
    assert loaded.n_player_games == 1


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
