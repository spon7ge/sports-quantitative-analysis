"""In-game pull rules. They do not edit a rotation template."""

from __future__ import annotations

import pytest

from minutes_gbm.config import GARBAGE_LATE_MARGIN, GARBAGE_LATE_SECONDS, GARBAGE_MARGIN
from minutes_gbm.ingame_subs import InGameSubConfig, players_to_pull
from pregame_config import BLOWOUT_THRESHOLD_NOTE, BLOWOUT_THRESHOLDS_REFIT, DEFAULT_SUB_CONFIG

STARTERS = [10, 20, 30, 40, 50]
ON_COURT = [10, 20, 30, 40, 50, 60]


def _pull(**overrides) -> list[int]:
    args = {
        "on_court": ON_COURT,
        "starters": STARTERS,
        "margin": 0.0,
        "seconds_remaining": 400.0,
        "period": 4,
        "personal_fouls": {},
        "config": InGameSubConfig(),
    }
    args.update(overrides)
    return players_to_pull(**args)


def test_defaults_match_the_declared_garbage_constants_and_were_not_refit():
    assert InGameSubConfig().blowout_margin == float(GARBAGE_MARGIN)
    assert InGameSubConfig().blowout_late_margin == float(GARBAGE_LATE_MARGIN)
    assert InGameSubConfig().blowout_late_seconds == float(GARBAGE_LATE_SECONDS)
    assert DEFAULT_SUB_CONFIG == InGameSubConfig()
    assert BLOWOUT_THRESHOLDS_REFIT is False
    assert "not refit" in BLOWOUT_THRESHOLD_NOTE.lower()
    assert "stage 3" in players_to_pull.__doc__.lower()
    assert "override" in players_to_pull.__doc__.lower()


def test_twenty_five_point_lead_with_time_left_pulls_leading_starters_only():
    pulled = _pull(margin=25.0, seconds_remaining=400.0, period=4)
    assert pulled == [10, 20, 30, 40, 50]


def test_trailing_team_keeps_its_starters_in_the_same_blowout():
    assert _pull(margin=-25.0, seconds_remaining=400.0, period=4) == []


def test_four_point_game_pulls_nobody_for_blowout():
    assert _pull(margin=4.0, seconds_remaining=10.0, period=4) == []
    assert _pull(margin=-4.0, seconds_remaining=400.0, period=4) == []


def test_blowout_does_not_fire_before_the_fourth_period():
    assert _pull(margin=25.0, seconds_remaining=30.0, period=3) == []


def test_overtime_uses_the_same_blowout_rule_as_period_four_or_later():
    assert _pull(margin=25.0, seconds_remaining=200.0, period=5) == [10, 20, 30, 40, 50]
    assert _pull(margin=2.0, seconds_remaining=200.0, period=5, personal_fouls={60: 4}) == []


def test_late_margin_boundary():
    assert _pull(margin=15.0, seconds_remaining=300.0, period=4) == [10, 20, 30, 40, 50]
    assert _pull(margin=15.0, seconds_remaining=300.01, period=4) == []
    assert _pull(margin=14.99, seconds_remaining=100.0, period=4) == []
    assert _pull(margin=20.0, seconds_remaining=400.0, period=4) == [10, 20, 30, 40, 50]
    assert _pull(margin=19.99, seconds_remaining=400.0, period=4) == []


def test_starter_already_off_the_court_is_not_pulled():
    pulled = _pull(on_court=[10, 20, 60, 70, 80], margin=25.0, seconds_remaining=400.0, period=4)
    assert pulled == [10, 20]


@pytest.mark.parametrize("period", [1, 2, 3])
def test_four_fouls_early_pulls_that_player(period):
    assert _pull(margin=2.0, seconds_remaining=600.0, period=period, personal_fouls={60: 4}) == [60]


def test_four_fouls_in_the_fourth_does_not_pull_unless_the_player_has_five():
    assert _pull(margin=2.0, seconds_remaining=400.0, period=4, personal_fouls={60: 4}) == []
    assert _pull(margin=2.0, seconds_remaining=400.0, period=4, personal_fouls={30: 5}) == [30]


def test_rules_return_sorted_unique_ids_when_both_match():
    pulled = _pull(
        margin=25.0,
        seconds_remaining=400.0,
        period=4,
        personal_fouls={60: 5, 10: 6},
        on_court=[60, 10, 10, 20],
    )
    assert pulled == [10, 20, 60]


def test_trailing_foul_trouble_still_pulls_that_player():
    assert _pull(margin=-25.0, seconds_remaining=100.0, period=4, personal_fouls={20: 5}) == [20]


def test_custom_config_is_what_the_rule_reads():
    config = InGameSubConfig(blowout_margin=10.0, foul_trouble_early_periods=(4,), foul_trouble_early_pf=4)
    assert _pull(margin=12.0, seconds_remaining=400.0, period=4, config=config) == [10, 20, 30, 40, 50]
    assert _pull(margin=2.0, period=4, personal_fouls={60: 4}, config=config) == [60]
