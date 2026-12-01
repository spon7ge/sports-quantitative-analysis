"""Shock-scale and mean-shift calibration on the tiny model only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.live_config import LiveSimConfig
from src.live_game import (
    apply_mean_shift,
    calibrate_shock_scales,
    simulate_targeted_game,
)


def _rosters() -> dict:
    return {
        "home_roster": list(range(101, 109)),
        "away_roster": list(range(201, 209)),
        "home_starters": list(range(101, 106)),
        "away_starters": list(range(201, 206)),
    }


def test_too_narrow_shock_scales_come_back_larger_and_do_not_mutate_config():
    # The tiny model's shot noise already has a floor near the NBA prior sds.
    # Targets of 80 sit above that floor, so a 0.1 scale is too narrow by construction.
    cfg = LiveSimConfig(
        home_shock_scale=0.1,
        away_shock_scale=0.1,
        calibration_draws=40,
        calibration_steps=1,
        include_overtime=False,
        foul_per_chance=0.0,
    )
    out = calibrate_shock_scales(seed=0, target_margin_sd=80.0, target_total_sd=80.0, config=cfg)
    assert out["home_shock_scale"] > 0.1
    assert out["away_shock_scale"] > 0.1
    assert cfg.home_shock_scale == 0.1
    assert cfg.away_shock_scale == 0.1
    assert out["target_margin_sd"] == 80.0
    assert out["target_total_sd"] == 80.0

    wide = LiveSimConfig(
        home_shock_scale=4.0,
        away_shock_scale=4.0,
        calibration_draws=40,
        calibration_steps=1,
        include_overtime=False,
        foul_per_chance=0.0,
    )
    shrunk = calibrate_shock_scales(seed=1, target_margin_sd=1.0, target_total_sd=1.0, config=wide)
    assert shrunk["home_shock_scale"] < 4.0
    assert wide.home_shock_scale == 4.0


def test_apply_mean_shift_moves_a_linear_pilot_onto_the_targets():
    rng = np.random.default_rng(0)
    home_shock = rng.normal(size=400)
    away_shock = rng.normal(size=400)
    margin = 4.0 + 3.0 * home_shock - 2.0 * away_shock
    total = 200.0 + 1.5 * home_shock + 1.5 * away_shock
    pilot = pd.DataFrame(
        {
            "home_shock": home_shock,
            "away_shock": away_shock,
            "home_pts": (total + margin) / 2.0,
            "away_pts": (total - margin) / 2.0,
        }
    )
    target_margin = 1.0
    target_total = 220.0
    out = apply_mean_shift(pilot, target_margin, target_total)
    pred_margin = margin.mean() + 3.0 * out["home_shock_mean_shift"] - 2.0 * out["away_shock_mean_shift"]
    pred_total = total.mean() + 1.5 * out["home_shock_mean_shift"] + 1.5 * out["away_shock_mean_shift"]
    assert pred_margin == pytest_approx(target_margin)
    assert pred_total == pytest_approx(target_total)
    assert out["predicted_mean_margin"] == pytest_approx(target_margin)
    assert out["predicted_mean_total"] == pytest_approx(target_total)


def pytest_approx(value: float):
    import pytest

    return pytest.approx(value)


def test_targeted_game_reports_priors_scales_and_leaves_the_dataclass_default():
    cfg = LiveSimConfig(
        calibration_draws=24,
        calibration_steps=1,
        include_overtime=False,
        foul_per_chance=0.0,
    )
    n_draws = 16
    rng = np.random.default_rng(6)
    frame, info = simulate_targeted_game(
        game_id="targeted",
        n_draws=n_draws,
        seed=6,
        tempos=np.ones(n_draws),
        home_shocks=rng.normal(size=n_draws),
        away_shocks=rng.normal(size=n_draws),
        mean_margin_home=0.0,
        mean_total=210.0,
        config=cfg,
        pilot_draws=20,
        echo=False,
        **_rosters(),
    )
    assert cfg.home_shock_scale == 1.0
    assert cfg.away_shock_scale == 1.0
    assert LiveSimConfig().home_shock_scale == 1.0
    assert info["margin_sd_prior"] == 12.5
    assert info["total_sd_prior"] == 18.0
    assert info["seed"] == 6
    assert info["include_overtime"] is False
    assert info["pilot_draws"] == 20
    assert "home_shock_scale" in info
    assert "away_shock_scale" in info
    assert "home_shock_mean_shift" in info
    assert "away_shock_mean_shift" in info
    assert "full_mean_margin" in info and "full_sd_margin" in info
    assert "full_mean_total" in info and "full_sd_total" in info
    assert "target_mean_margin" in info and "target_margin_sd" in info
    assert len(frame) == n_draws * 16
    assert frame.attrs["calibration"]["seed"] == 6
