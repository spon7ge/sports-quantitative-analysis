"""Uncalibrated latent shocks. Stage 3 owns the scale fit."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from latent import sample_latent

from models import MarketTargets


def _targets() -> MarketTargets:
    ts = datetime(2026, 1, 15, 18, 0, tzinfo=UTC)
    return MarketTargets(
        game_id="G1",
        decision_ts=ts,
        snapshot_ts=ts,
        line_source="pinnacle",
        spread_home=-3.5,
        total_line=220.5,
        mean_margin_home=3.5,
        mean_total=220.5,
        p_home_cover=0.5,
        p_away_cover=0.5,
        p_over=0.5,
        p_under=0.5,
        devig_method="proportional",
        margin_sd=12.5,
        total_sd=18.0,
        margin_shifted=False,
        total_shifted=False,
    )


def test_same_seed_is_identical_and_uses_pcg64_column_order() -> None:
    # Contract: one Generator(PCG64(seed)), then vectorized normals in the
    # order tempo, home_shock, away_shock. Scales are the Normal sds.
    targets = _targets()
    first = sample_latent(
        targets,
        6,
        seed=11,
        tempo_scale=2.5,
        home_shock_scale=0.5,
        away_shock_scale=3.0,
    )
    second = sample_latent(
        targets,
        6,
        seed=11,
        tempo_scale=2.5,
        home_shock_scale=0.5,
        away_shock_scale=3.0,
    )
    pd_equals = first.equals(second)
    assert pd_equals
    assert list(first.columns) == ["draw_id", "tempo", "home_shock", "away_shock"]
    assert first["draw_id"].tolist() == list(range(6))
    rng = np.random.Generator(np.random.PCG64(11))
    expected_tempo = rng.normal(0.0, 2.5, size=6)
    expected_home = rng.normal(0.0, 0.5, size=6)
    expected_away = rng.normal(0.0, 3.0, size=6)
    np.testing.assert_array_equal(first["tempo"].to_numpy(), expected_tempo)
    np.testing.assert_array_equal(first["home_shock"].to_numpy(), expected_home)
    np.testing.assert_array_equal(first["away_shock"].to_numpy(), expected_away)


def test_different_seed_changes_the_frame_and_defaults_are_unit_scale() -> None:
    targets = _targets()
    base = sample_latent(targets, 8, seed=3)
    other = sample_latent(targets, 8, seed=4)
    assert not base.equals(other)
    rng = np.random.Generator(np.random.PCG64(3))
    np.testing.assert_array_equal(
        base["tempo"].to_numpy(), rng.normal(0.0, 1.0, size=8)
    )
    np.testing.assert_array_equal(
        base["home_shock"].to_numpy(), rng.normal(0.0, 1.0, size=8)
    )
    np.testing.assert_array_equal(
        base["away_shock"].to_numpy(), rng.normal(0.0, 1.0, size=8)
    )


def test_scales_are_not_taken_from_the_target() -> None:
    # Two targets with different margin_sd still share draws when the seed and
    # scale arguments match. Those scales are not calibrated in this stage.
    left = _targets()
    right = MarketTargets(
        game_id="G2",
        decision_ts=left.decision_ts,
        snapshot_ts=left.snapshot_ts,
        line_source="proxy_line",
        spread_home=0.0,
        total_line=224.0,
        mean_margin_home=0.0,
        mean_total=224.0,
        p_home_cover=0.5,
        p_away_cover=0.5,
        p_over=0.5,
        p_under=0.5,
        devig_method="proportional",
        margin_sd=99.0,
        total_sd=99.0,
        margin_shifted=False,
        total_shifted=False,
    )
    assert sample_latent(left, 5, seed=9).equals(sample_latent(right, 5, seed=9))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 0},
        {"n": -2},
        {"n": 1.5},
        {"n": True},
        {"tempo_scale": 0},
        {"home_shock_scale": -1},
        {"away_shock_scale": 0},
    ],
)
def test_bad_latent_arguments_raise(kwargs: dict) -> None:
    params = {"n": 4, "seed": 1}
    params.update(kwargs)
    extras = {k: v for k, v in params.items() if k not in {"n", "seed"}}
    with pytest.raises(ValueError):
        sample_latent(_targets(), params["n"], params["seed"], **extras)


def test_non_target_raises() -> None:
    with pytest.raises(TypeError):
        sample_latent(object(), 4, seed=1)  # type: ignore[arg-type]
