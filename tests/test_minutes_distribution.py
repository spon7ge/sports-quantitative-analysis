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
