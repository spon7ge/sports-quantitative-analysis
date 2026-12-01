"""A coach plays ten: the five starters and the five highest remaining targets."""

from __future__ import annotations

import pandas as pd
import pytest
from minutes_gbm.evaluate import Q_COLUMNS
from minutes_gbm.retarget import coach_rotation, retarget_rotation, team_targets
from src.simulate import period_length_cs

STARTERS = [1, 2, 3, 4, 5]


def test_starters_and_five_highest_bench_targets_stay():
    minutes = {player: 30.0 for player in STARTERS}
    minutes.update({6: 20.0, 7: 16.0, 8: 12.0, 9: 8.0, 10: 4.0, 11: 3.0, 12: 1.0})
    kept = coach_rotation(minutes, STARTERS)
    assert set(kept) == set(minutes)
    assert all(kept[player] == 30.0 for player in STARTERS)
    assert [kept[player] for player in (6, 7, 8, 9, 10)] == [20.0, 16.0, 12.0, 8.0, 4.0]
    assert kept[11] == 0.0
    assert kept[12] == 0.0


def test_a_low_minute_starter_is_not_the_player_who_sits():
    minutes = {1: 1.0, 2: 28.0, 3: 28.0, 4: 28.0, 5: 28.0}
    minutes.update({player: float(20 - player) for player in range(6, 12)})
    kept = coach_rotation(minutes, STARTERS)
    assert kept[1] == 1.0
    assert kept[11] == 0.0
    assert kept[6] > 0.0


def test_equal_bench_targets_keep_the_smaller_player_id():
    minutes = {player: 20.0 for player in STARTERS}
    minutes[6] = 5.0
    minutes[9] = 5.0
    minutes.update({7: 9.0, 8: 8.0, 10: 7.0, 11: 6.0})
    kept = coach_rotation(minutes, STARTERS)
    assert kept[6] == 5.0
    assert kept[9] == 0.0


def test_a_short_available_list_is_not_padded_or_cut():
    minutes = {player: 20.0 for player in [*STARTERS, 6, 7, 8]}
    assert coach_rotation(minutes, STARTERS) == minutes


def test_missing_starter_is_rejected():
    minutes = {player: 20.0 for player in [1, 2, 3, 4, 6, 7, 8, 9, 10, 11]}
    with pytest.raises(ValueError, match="starters"):
        coach_rotation(minutes, STARTERS)


def test_cut_players_take_none_of_the_240():
    minutes = {player: 30.0 for player in STARTERS}
    minutes.update({6: 18.0, 7: 14.0, 8: 10.0, 9: 8.0, 10: 6.0, 11: 4.0, 12: 2.0})
    kept = coach_rotation(minutes, STARTERS)
    targets = team_targets(kept, total_seconds=5 * 48 * 60, cap_seconds=48 * 60)
    assert targets[11] == 0
    assert targets[12] == 0
    assert sum(targets.values()) / 6000 == pytest.approx(240)
    assert sum(targets[player] for player in [*STARTERS, 6, 7, 8, 9, 10]) / 6000 == pytest.approx(240)


def _record(available: list[int]) -> dict:
    length = period_length_cs(1)
    segments = [
        {"period": period, "start_s": 0.0, "end_s": length / 100, "lineup": list(STARTERS)}
        for period in range(1, 5)
    ]
    return {
        "status": "supported",
        "available_player_ids": available,
        "starting_five": list(STARTERS),
        "n_overtime_periods": 0,
        "segments": segments,
        "minutes": {player: 48.0 if player in STARTERS else 0.0 for player in available},
    }


def _quantiles(minutes: dict[int, float]) -> pd.DataFrame:
    rows = []
    for player, amount in minutes.items():
        rows.append({"player_id": player, **{column: amount for column in Q_COLUMNS}})
    return pd.DataFrame(rows)


def test_retarget_sits_the_eleventh_man_before_scaling():
    minutes = {player: 32.0 for player in STARTERS}
    minutes.update({6: 16.0, 7: 16.0, 8: 16.0, 9: 16.0, 10: 16.0, 11: 12.0})
    edited = retarget_rotation(_record(sorted(minutes)), _quantiles(minutes), mode="median")
    assert edited["minutes"][11] == 0.0
    assert 11 in edited["minutes_source"]["coach_cut"]
    assert sum(edited["minutes"].values()) == pytest.approx(240)
    assert all(edited["minutes"][player] > 0 for player in [*STARTERS, 6, 7, 8, 9, 10])
