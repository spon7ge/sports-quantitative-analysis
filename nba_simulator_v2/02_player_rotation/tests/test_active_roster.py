"""Tonight's minute pool is the active roster minus Rotowire Out and OFS."""

from __future__ import annotations

import pandas as pd
import pytest
from minutes_gbm.retarget import team_targets
from src.active_roster import fetch_active_roster, minute_role_ranks
from src.pregame_roster import rotation_inputs

PULLED_AT = "2026-11-29T17:00:00-08:00"


def _index() -> pd.DataFrame:
    rows = [
        (1, 10, "Tyrese", "Maxey", "Active"),
        (2, 10, "Joel", "Embiid", "Active"),
        (4, 10, "LeBron", "James", "Active"),
        (5, 10, "Jabari", "Walker", "Active"),
        (9, 10, "Someone", "Questionable", "Active"),
        (12, 10, "Never", "Played", "Active"),
        (8, 10, "Sat", "Three", "Inactive"),
        (99, 0, "Free", "Agent", "Active"),
        (3, 20, "Other", "Team", "Active"),
    ]
    return pd.DataFrame(
        rows,
        columns=["PERSON_ID", "TEAM_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME", "ROSTER_STATUS"],
    )


def _history() -> pd.DataFrame:
    rows = []
    for player_id, name, minutes in (
        (1, "Tyrese Maxey", 36.0),
        (2, "Joel Embiid", 32.0),
        (4, "LeBron James", 34.0),
        (5, "Jabari Walker", 22.0),
        (50, "Old Regular", 28.0),
    ):
        rows.append(
            {
                "player_id": player_id,
                "player_name": name,
                "team_id": 10,
                "game_date": "2026-11-20",
                "minutes": minutes,
            }
        )
    return pd.DataFrame(rows)


def _side() -> dict:
    return {
        "status": "projected",
        "lineup": [
            {"name": "Tyrese Maxey", "position": "PG"},
            {"name": "LeBron James", "position": "SF"},
            {"name": "Jabari Walker", "position": "PF"},
            {"name": "Someone Questionable", "position": "SG"},
            {"name": "Never Played", "position": "C"},
        ],
        "may_not_play": [
            {"name": "Joel Embiid", "badge": "Out"},
            {"name": "Someone Questionable", "badge": "Ques"},
            {"name": "Not On Roster", "badge": "OFS"},
        ],
    }


def test_fetch_keeps_one_teams_active_players():
    frame = fetch_active_roster("2025-26", getter=lambda season: _index())
    team = frame[frame["team_id"].eq(10)]
    assert set(team["player_id"]) == {1, 2, 4, 5, 9, 12}
    assert set(team["player_name"]) >= {"Joel Embiid", "Never Played"}
    assert 8 not in set(frame["player_id"])
    assert 99 not in set(frame["player_id"])
    assert set(frame.loc[frame["team_id"].eq(20), "player_id"]) == {3}


def test_active_roster_minus_outs_is_who_can_play():
    roster = rotation_inputs(
        _side(),
        _history(),
        team_id=10,
        pulled_at=PULLED_AT,
        as_of="2026-11-29",
        active_roster=fetch_active_roster("2025-26", getter=lambda season: _index()),
    )
    assert roster["available_player_ids"] == [1, 4, 5, 9, 12]
    assert roster["starting_five"] == [1, 4, 5, 9, 12]
    assert roster["scratches"] == [{"player_id": 2, "name": "Joel Embiid", "badge": "Out"}]
    assert roster["unmatched_scratches"] == ["Not On Roster"]
    assert 50 not in roster["available_player_ids"]
    assert roster["input_provenance"]["roster_source"] == "active_roster"


def test_minute_targets_sum_to_240_on_that_list_only():
    roster = rotation_inputs(
        _side(),
        _history(),
        team_id=10,
        pulled_at=PULLED_AT,
        as_of="2026-11-29",
        active_roster=fetch_active_roster("2025-26", getter=lambda season: _index()),
    )
    eligible = roster["available_player_ids"]
    targets = team_targets(
        {player: 20.0 for player in eligible},
        total_seconds=5 * 48 * 60,
        cap_seconds=48 * 60,
    )
    assert set(targets) == set(eligible)
    assert 2 not in targets
    assert 50 not in targets
    assert sum(targets.values()) / 6000 == pytest.approx(240)


def test_never_played_active_sorts_behind_a_regular():
    ranks = minute_role_ranks([1, 12], _history())
    assert ranks[1] < ranks[12]


def test_starter_missing_from_the_active_roster_is_rejected():
    side = _side()
    side["lineup"][0] = {"name": "Old Regular", "position": "PG"}
    with pytest.raises(ValueError, match="active roster"):
        rotation_inputs(
            side,
            _history(),
            team_id=10,
            pulled_at=PULLED_AT,
            as_of="2026-11-29",
            active_roster=fetch_active_roster("2025-26", getter=lambda season: _index()),
        )


def test_numeric_roster_status_keeps_active_and_drops_inactive():
    frame = _index().astype({"ROSTER_STATUS": object})
    frame.loc[frame["PERSON_ID"].eq(1), "ROSTER_STATUS"] = 1.0
    frame.loc[frame["PERSON_ID"].eq(2), "ROSTER_STATUS"] = 0.0
    roster = fetch_active_roster("2025-26", getter=lambda season: frame)
    ids = set(roster.loc[roster["team_id"].eq(10), "player_id"])
    assert 1 in ids
    assert 2 not in ids


def test_fetch_rejects_a_bad_season():
    with pytest.raises(ValueError, match="season"):
        fetch_active_roster("2025", getter=lambda season: _index())
