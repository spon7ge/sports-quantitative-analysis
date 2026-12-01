"""Pregame roster from a Rotowire snapshot, not from the game's box score."""

from __future__ import annotations

import pandas as pd
import pytest
from src.pregame_roster import name_key, rotation_inputs

PULLED_AT = "2026-11-25T15:30:00-08:00"


def _history() -> pd.DataFrame:
    names = {
        1: "Tyrese Maxey",
        2: "Joel Embiid",
        3: "VJ Edgecombe",
        4: "LeBron James",
        5: "Jabari Walker",
        6: "Jaylen Brown",
        7: "Adem Bona",
    }
    rows = []
    for player_id, name in names.items():
        rows.append(
            {
                "player_id": player_id,
                "player_name": name,
                "team_id": 1,
                "game_date": "2026-11-23",
                "minutes": 20.0,
            }
        )
    rows.append(
        {
            "player_id": 2,
            "player_name": "Joel Embiid",
            "team_id": 1,
            "game_date": "2026-11-25",
            "minutes": 30.0,
        }
    )
    rows.append(
        {
            "player_id": 10,
            "player_name": "Game Night Only",
            "team_id": 1,
            "game_date": "2026-11-25",
            "minutes": 15.0,
        }
    )
    rows.append(
        {
            "player_id": 8,
            "player_name": "Cameo",
            "team_id": 1,
            "game_date": "2026-11-20",
            "minutes": 0.0,
        }
    )
    return pd.DataFrame(rows)


def _side(**overrides) -> dict:
    side = {
        "team": "PHI",
        "status": "confirmed",
        "lineup": [
            {"name": "Tyrese Maxey", "position": "PG"},
            {"name": "VJ Edgecombe", "position": "SG"},
            {"name": "Jaylen Brown", "position": "SF"},
            {"name": "LeBron James", "position": "PF"},
            {"name": "Jabari Walker", "position": "C"},
        ],
        "may_not_play": [
            {"name": "Joel Embiid", "position": "C", "badge": "Out"},
            {"name": "Ariel Hukporti", "position": "C", "badge": "OFS"},
            {"name": "Someone Questionable", "position": "F", "badge": "Ques"},
        ],
    }
    side.update(overrides)
    return side


def test_out_player_leaves_the_available_list_and_the_pull_time_is_kept():
    roster = rotation_inputs(
        _side(),
        _history(),
        team_id=1,
        pulled_at=PULLED_AT,
        as_of="2026-11-25",
    )
    assert 2 not in roster["available_player_ids"]
    assert roster["starting_five"] == [1, 3, 6, 4, 5]
    assert roster["scratches"] == [
        {"player_id": 2, "name": "Joel Embiid", "badge": "Out"}
    ]
    assert roster["unmatched_scratches"] == ["Ariel Hukporti"]
    assert 7 in roster["available_player_ids"]
    assert 8 not in roster["available_player_ids"]
    assert 10 not in roster["available_player_ids"]
    assert roster["input_provenance"] == {
        "setting": "pregame",
        "source": "rotowire",
        "pulled_at": PULLED_AT,
        "lineup_status": "confirmed",
    }


def test_questionable_player_stays_available():
    history = _history()
    history = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    {
                        "player_id": 9,
                        "player_name": "Someone Questionable",
                        "team_id": 1,
                        "game_date": "2026-11-22",
                        "minutes": 12.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    roster = rotation_inputs(
        _side(),
        history,
        team_id=1,
        pulled_at=PULLED_AT,
        as_of="2026-11-25",
    )
    assert 9 in roster["available_player_ids"]


def test_scratched_announced_starter_is_rejected():
    side = _side()
    side["may_not_play"] = [{"name": "Jaylen Brown", "position": "SF", "badge": "Out"}]
    with pytest.raises(ValueError, match="scratched"):
        rotation_inputs(
            side,
            _history(),
            team_id=1,
            pulled_at=PULLED_AT,
            as_of="2026-11-25",
        )


def test_pull_time_must_carry_a_timezone():
    with pytest.raises(ValueError, match="pulled_at"):
        rotation_inputs(
            _side(),
            _history(),
            team_id=1,
            pulled_at="2026-11-25T15:30:00",
            as_of="2026-11-25",
        )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Derrick Jones", "Derrick Jones Jr."),
        ("Derrick Jones", "Derrick Jones Jr"),
        ("Jaren Jackson", "Jaren Jackson Jr."),
        ("Jimmy Butler", "Jimmy Butler III"),
        ("Robert Williams", "Robert Williams III"),
        ("Gary Payton", "Gary Payton II"),
        ("Wendell Carter", "Wendell Carter Sr."),
    ],
)
def test_generational_suffixes_share_a_name_key(left: str, right: str):
    assert name_key(left) == name_key(right)
    assert "jr" not in name_key(right).split()
    assert name_key(right) == " ".join(name_key(left).split())


def test_suffix_is_not_stripped_from_the_front_of_a_name():
    assert name_key("Jrue Holiday") == "jrue holiday"
    assert name_key("VJ Edgecombe") == "vj edgecombe"


def test_rotowire_name_without_suffix_matches_the_box_score_jr():
    history = _history()
    history.loc[history["player_id"].eq(5), "player_name"] = "Derrick Jones Jr."
    side = _side()
    side["lineup"][4] = {"name": "Derrick Jones", "position": "C"}
    roster = rotation_inputs(
        side, history, team_id=1, pulled_at=PULLED_AT, as_of="2026-11-25"
    )
    assert roster["starting_five"][-1] == 5


def test_out_suffix_still_scratches_the_box_score_name():
    history = _history()
    history.loc[history["player_id"].eq(2), "player_name"] = "Joel Embiid III"
    roster = rotation_inputs(
        _side(),
        history,
        team_id=1,
        pulled_at=PULLED_AT,
        as_of="2026-11-25",
    )
    assert 2 not in roster["available_player_ids"]
    assert roster["scratches"][0]["player_id"] == 2


def test_two_players_who_collapse_to_one_suffix_key_are_rejected():
    history = _history()
    history = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    {
                        "player_id": 11,
                        "player_name": "Jabari Walker Jr.",
                        "team_id": 1,
                        "game_date": "2026-11-22",
                        "minutes": 18.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="two player ids"):
        rotation_inputs(
            _side(),
            history,
            team_id=1,
            pulled_at=PULLED_AT,
            as_of="2026-11-25",
        )


def test_accent_insensitive_name_match():
    history = _history()
    history.loc[history["player_id"].eq(4), "player_name"] = "LeBron Jámes"
    side = _side()
    side["lineup"][3] = {"name": "LeBron James", "position": "PF"}
    roster = rotation_inputs(
        side, history, team_id=1, pulled_at=PULLED_AT, as_of="2026-11-25"
    )
    assert 4 in roster["starting_five"]
