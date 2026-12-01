"""Score-blind rotation: the bench plays, and possessions follow the lineup."""

from __future__ import annotations

import numpy as np
import pytest

from src.live_config import HOME_TEAM_ID, LiveSimConfig
from src.live_game import simulate_live_game
from src.live_rotation import STARTER_MINUTE_PRIOR, build_regulation_schedule


STARTERS = [101, 102, 103, 104, 105]
BENCH = [106, 107, 108]
ROSTER = STARTERS + BENCH


def test_default_rotation_gives_the_bench_minutes_and_starts_and_closes_with_the_five():
    schedule, minutes = build_regulation_schedule(ROSTER, STARTERS, None)
    assert schedule.shape == (4, 12, 5)
    assert sum(minutes.values()) == 240
    for player in STARTERS:
        assert minutes[player] == int(STARTER_MINUTE_PRIOR)
    bench_minutes = [minutes[player] for player in BENCH]
    assert sum(bench_minutes) == 240 - 5 * int(STARTER_MINUTE_PRIOR)
    assert min(bench_minutes) > 0
    starter_slots = {ROSTER.index(player) for player in STARTERS}
    assert set(schedule[0, 0].tolist()) == starter_slots
    assert set(schedule[3, -1].tolist()) == starter_slots
    used = set(schedule.reshape(-1).tolist())
    assert {ROSTER.index(player) for player in BENCH} <= used


def test_zero_weight_bench_stays_off_the_floor():
    weights = {player: 36.0 for player in STARTERS}
    weights.update({player: 0.0 for player in BENCH})
    schedule, minutes = build_regulation_schedule(ROSTER, STARTERS, weights)
    assert all(minutes[player] == 48 for player in STARTERS)
    assert all(minutes[player] == 0 for player in BENCH)
    assert set(schedule.reshape(-1).tolist()) == {ROSTER.index(player) for player in STARTERS}


def test_custom_weights_are_the_minutes_up_to_a_full_game():
    weights = {
        101: 40,
        102: 36,
        103: 30,
        104: 28,
        105: 26,
        106: 40,
        107: 24,
        108: 16,
    }
    _schedule, minutes = build_regulation_schedule(ROSTER, STARTERS, weights)
    assert sum(minutes.values()) == 240
    assert minutes[106] > minutes[108]
    assert minutes[101] > minutes[105]
    assert all(0 <= minutes[player] <= 48 for player in ROSTER)


def test_weights_reject_a_player_who_is_not_on_the_roster():
    with pytest.raises(ValueError, match="not on the roster"):
        build_regulation_schedule(ROSTER, STARTERS, {101: 10, 999: 10})


def test_simulated_bench_takes_minutes_and_possessions():
    n_draws = 4
    cfg = LiveSimConfig(include_overtime=False, foul_per_chance=0.0)
    rng = np.random.default_rng(3)
    frame = simulate_live_game(
        game_id="rotation",
        home_roster=ROSTER,
        away_roster=list(range(201, 209)),
        home_starters=STARTERS,
        away_starters=list(range(201, 206)),
        n_draws=n_draws,
        seed=3,
        tempos=np.ones(n_draws),
        home_shocks=rng.normal(size=n_draws),
        away_shocks=rng.normal(size=n_draws),
        mean_margin_home=0.0,
        mean_total=210.0,
        config=cfg,
        chance_script="turnover",
        echo=False,
    )
    home = frame[frame["team_id"].eq(HOME_TEAM_ID)]
    means = home.groupby("player_id")[["MIN", "TOV"]].mean()
    assert means.loc[BENCH, "MIN"].min() > 15
    assert means.loc[STARTERS, "MIN"].max() < 40
    assert means.loc[BENCH, "TOV"].sum() > 0
    sums = frame.groupby(["draw_id", "team_id"])["MIN"].sum()
    assert np.allclose(sums.to_numpy(), 240.0)
