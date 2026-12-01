"""Declared rules for the live loop: handler shares, pulls, shock link, fouls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.live_config import LiveSimConfig, fit_foul_per_chance
from src.live_game import (
    apply_efficiency_shock,
    offense_is_intentionally_fouled,
    on_court_handler_probs,
)
from src.live_subs import players_to_pull, replace_pulled


def test_on_court_handler_shares_are_equal_and_sum_to_one():
    probs = on_court_handler_probs()
    assert probs.shape == (5,)
    assert np.allclose(probs, 0.2)
    assert probs.sum() == pytest.approx(1.0)


def test_positive_shock_raises_make_prob_and_lowers_turnover_prob():
    make = apply_efficiency_shock(0.48, 1.0, kind="make")
    turnover = apply_efficiency_shock(0.14, 1.0, kind="turnover")
    assert make > 0.48
    assert turnover < 0.14
    assert apply_efficiency_shock(0.48, 0.0, kind="make") == pytest.approx(0.48)


def test_declared_defaults_are_the_printed_priors_and_foul_knobs():
    cfg = LiveSimConfig()
    assert cfg.margin_sd == 12.5
    assert cfg.total_sd == 18.0
    assert cfg.home_shock_scale == 1.0
    assert cfg.away_shock_scale == 1.0
    assert cfg.pilot_draws == 1000
    assert cfg.full_draws_live == 10000
    assert cfg.full_draws_backtest == 2000
    assert cfg.include_overtime is True
    assert cfg.foul_per_chance == pytest.approx(0.08)
    assert cfg.shooting_foul_share == pytest.approx(0.45)
    assert cfg.ft_make_prob == pytest.approx(0.78)
    assert cfg.make_prob == pytest.approx(0.48)
    assert cfg.intentional_foul_margin == 5
    assert cfg.intentional_foul_seconds == 120
    assert cfg.intentional_foul_period == 4
    assert cfg.blowout_margin == 20
    assert cfg.blowout_late_margin == 15
    assert cfg.blowout_late_seconds == 300
    assert cfg.max_chances_per_possession == 8
    assert cfg.max_overtimes == 4
    assert cfg.possessions_per_team_mean == 100
    assert cfg.n_periods * cfg.period_seconds == 2880


def test_blowout_pulls_only_leading_starters_on_court():
    starters = [1, 2, 3, 4, 5]
    on_court = [1, 2, 3, 6, 7]
    fouls = {pid: 0 for pid in range(1, 9)}
    pulled = players_to_pull(on_court, starters, 25, 600, 4, fouls)
    assert pulled == [1, 2, 3]
    late = players_to_pull(on_court, starters, 15, 300, 4, fouls)
    assert late == [1, 2, 3]
    assert players_to_pull(on_court, starters, 15, 301, 4, fouls) == []
    assert players_to_pull(on_court, starters, 14, 100, 4, fouls) == []
    assert players_to_pull(on_court, starters, 30, 100, 3, fouls) == []
    # Period >= 4 includes overtime. Trailing starters stay.
    assert players_to_pull(starters, starters, 25, 200, 5, fouls) == starters
    assert players_to_pull(starters, starters, -25, 200, 4, fouls) == []


def test_foul_trouble_pulls_at_five_or_four_in_the_first_three_periods():
    starters = [1, 2, 3, 4, 5]
    on_court = [1, 2, 3, 4, 5]
    base = {pid: 0 for pid in starters}
    early = dict(base)
    early[2] = 4
    assert players_to_pull(on_court, starters, 0, 700, 1, early) == [2]
    assert players_to_pull(on_court, starters, 0, 700, 3, early) == [2]
    assert players_to_pull(on_court, starters, -8, 400, 4, early) == []
    late = dict(base)
    late[2] = 5
    assert players_to_pull(on_court, starters, -8, 400, 4, late) == [2]
    # Blowout and foul trouble return the player once, sorted.
    both = dict(base)
    both[1] = 5
    pulled = players_to_pull(on_court, starters, 22, 400, 4, both)
    assert pulled == [1, 2, 3, 4, 5]
    assert pulled.count(1) == 1


def test_replace_pulled_uses_roster_order_and_keeps_five():
    roster = [1, 2, 3, 4, 5, 6, 7, 8]
    on_court = [1, 2, 3, 4, 5]
    assert replace_pulled(on_court, roster, [1, 4]) == [6, 2, 3, 7, 5]
    stuck = replace_pulled(on_court, roster, [1, 2, 3, 4, 5], unavailable={6, 7, 8})
    assert stuck == on_court
    assert len(stuck) == 5
    skipped = replace_pulled(on_court, roster, [1], unavailable={6, 7})
    assert skipped == [8, 2, 3, 4, 5]


def test_intentional_foul_fires_only_for_a_trailing_defense_late():
    cfg = LiveSimConfig()
    assert offense_is_intentionally_fouled(4, 90, 3, cfg)
    assert offense_is_intentionally_fouled(4, 120, 5, cfg)
    assert offense_is_intentionally_fouled(5, 30, 1, cfg)
    assert not offense_is_intentionally_fouled(4, 90, 0, cfg)
    assert not offense_is_intentionally_fouled(4, 90, 6, cfg)
    assert not offense_is_intentionally_fouled(4, 121, 3, cfg)
    assert not offense_is_intentionally_fouled(3, 90, 3, cfg)


def test_live_modules_do_not_import_other_layers():
    import sys

    import src.live_game  # noqa: F401
    import src.live_subs  # noqa: F401

    names = list(sys.modules)
    assert not any(name == "minutes_gbm" or name.startswith("minutes_gbm.") for name in names)
    assert not any(name == "l1env" or name.startswith("l1env.") for name in names)


def test_fit_foul_per_chance_uses_a_synthetic_table_only():
    table = pd.DataFrame({"foul": [0, 1, 1, 0]})
    assert fit_foul_per_chance(table) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        fit_foul_per_chance(pd.DataFrame({"foul": []}))


def test_readme_records_the_open_decisions_and_the_copied_pull_rule():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text()
    assert "02_player_rotation/minutes_gbm/ingame_subs.py" in text
    assert "logit" in text.lower()
    assert "0.08" in text
    assert "0.45" in text
    assert "0.78" in text
    assert "overtime" in text.lower()
    assert "not refit" in text.lower() or "was not refit" in text.lower()
    assert "not imported" in text.lower() or "do not import" in text.lower()
