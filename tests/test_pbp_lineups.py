"""Lineup cleaning recovers games the feed orders badly."""

import pandas as pd
from src.pbp_cleaning import clean_pbp

HOME = ["A One", "A Two", "A Three", "A Four", "A Five", "A Six", "A Seven"]
AWAY = ["B One", "B Two", "B Three", "B Four", "B Five", "B Six"]
HOME_ID = {name: 100 + index for index, name in enumerate(HOME)}
AWAY_ID = {name: 200 + index for index, name in enumerate(AWAY)}


def _box() -> pd.DataFrame:
    rows = []
    for team, names, ids in (("HOM", HOME, HOME_ID), ("AWY", AWAY, AWAY_ID)):
        for index, name in enumerate(names):
            rows.append(
                {
                    "game_id": "0022600999",
                    "team_abbreviation": team,
                    "player_id": ids[name],
                    "player_name": name,
                    "start_position": ["G", "G", "F", "F", "C", "", ""][index]
                    if team == "HOM"
                    else ["G", "G", "F", "F", "C", ""][index],
                }
            )
    return pd.DataFrame(rows)


def _row(
    action_id, clock, team, person, action, description, period=1, sub_type=""
) -> dict:
    return {
        "gameId": "0022600999",
        "actionId": action_id,
        "period": period,
        "clock": clock,
        "teamTricode": team,
        "personId": person,
        "playerName": "",
        "actionType": action,
        "subType": sub_type,
        "description": description,
        "scoreHome": 0,
        "scoreAway": 0,
        "xLegacy": 0,
        "yLegacy": 0,
        "shotDistance": 0,
        "shotValue": 0,
    }


def _openers() -> list[dict]:
    rows = [
        _row(1, "PT12M00.00S", "", 0, "period", "Start of 1st Period", sub_type="start")
    ]
    action = 2
    for name in HOME[:5]:
        rows.append(
            _row(
                action,
                "PT11M40.00S",
                "HOM",
                HOME_ID[name],
                "Rebound",
                f"{name.split()[-1]} REBOUND",
            )
        )
        action += 1
    for name in AWAY[:5]:
        rows.append(
            _row(
                action,
                "PT11M30.00S",
                "AWY",
                AWAY_ID[name],
                "Rebound",
                f"{name.split()[-1]} REBOUND",
            )
        )
        action += 1
    return rows


def _five(cleaned: pd.DataFrame, action_id: int) -> set[str]:
    row = cleaned.loc[cleaned.actionId.eq(action_id)].iloc[0]
    return {row[f"player_{number}"] for number in range(1, 6)}


def test_rebound_before_the_same_clock_entry_sub_stays_with_the_incoming_five() -> None:
    rows = _openers()
    rows.extend(
        [
            _row(20, "PT08M00.00S", "HOM", HOME_ID["A Six"], "Rebound", "Six REBOUND"),
            _row(
                21,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Four"],
                "Substitution",
                "SUB: A Six FOR A Four",
            ),
            _row(
                22,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Five"],
                "Substitution",
                "SUB: A Seven FOR A Five",
            ),
            _row(
                23,
                "PT07M40.00S",
                "HOM",
                HOME_ID["A Six"],
                "Made Shot",
                "Six Layup (2 PTS)",
                sub_type="Layup",
            ),
        ]
    )

    cleaned = clean_pbp(pd.DataFrame(rows), _box())

    assert "A Six" in _five(cleaned, 20)
    assert "A Four" not in _five(cleaned, 20)
    assert cleaned.loc[cleaned.actionId.eq(20), "personId"].iloc[0] == HOME_ID["A Six"]


def test_turnover_after_a_sub_out_does_not_block_the_later_return() -> None:
    rows = _openers()
    rows.extend(
        [
            _row(
                20,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Five"],
                "Substitution",
                "SUB: A Six FOR A Five",
            ),
            _row(
                21,
                "PT07M57.00S",
                "HOM",
                HOME_ID["A Five"],
                "Turnover",
                "Five Lost Ball Turnover",
                sub_type="Lost Ball",
            ),
            _row(22, "PT07M40.00S", "HOM", HOME_ID["A Six"], "Rebound", "Six REBOUND"),
            _row(
                23,
                "PT06M00.00S",
                "HOM",
                HOME_ID["A Six"],
                "Substitution",
                "SUB: A Five FOR A Six",
            ),
            _row(
                24, "PT05M40.00S", "HOM", HOME_ID["A Five"], "Rebound", "Five REBOUND"
            ),
        ]
    )

    cleaned = clean_pbp(pd.DataFrame(rows), _box())

    assert "A Five" not in _five(cleaned, 21)
    assert "A Six" in _five(cleaned, 21)
    assert "A Five" in _five(cleaned, 24)


def test_late_turnover_after_a_sub_out_keeps_the_replacement_on_the_floor() -> None:
    rows = _openers()
    rows.extend(
        [
            _row(
                20,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Five"],
                "Substitution",
                "SUB: A Six FOR A Five",
            ),
            _row(
                21,
                "PT07M57.00S",
                "HOM",
                HOME_ID["A Five"],
                "Turnover",
                "Five Lost Ball Turnover",
                sub_type="Lost Ball",
            ),
            _row(
                22,
                "PT07M40.00S",
                "HOM",
                HOME_ID["A Six"],
                "Made Shot",
                "Six Layup (2 PTS)",
                sub_type="Layup",
            ),
        ]
    )

    cleaned = clean_pbp(pd.DataFrame(rows), _box())

    assert "A Five" not in _five(cleaned, 21)
    assert "A Six" in _five(cleaned, 22)


def test_player_who_returns_without_a_sub_is_put_back_on_the_floor() -> None:
    rows = _openers()
    rows.extend(
        [
            _row(
                20,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Five"],
                "Substitution",
                "SUB: A Six FOR A Five",
            ),
            _row(
                21,
                "PT07M40.00S",
                "HOM",
                HOME_ID["A Six"],
                "Made Shot",
                "Six Layup (2 PTS)",
                sub_type="Layup",
            ),
            _row(
                22, "PT04M00.00S", "HOM", HOME_ID["A Five"], "Rebound", "Five REBOUND"
            ),
            _row(
                23,
                "PT03M40.00S",
                "HOM",
                HOME_ID["A Five"],
                "Made Shot",
                "Five Layup (2 PTS)",
                sub_type="Layup",
            ),
        ]
    )

    cleaned = clean_pbp(pd.DataFrame(rows), _box())

    assert "A Five" in _five(cleaned, 22)
    assert "A Six" not in _five(cleaned, 22)
    assert "A Five" in _five(cleaned, 23)


def test_rotation_puts_an_unrecorded_return_on_the_floor_at_the_entry_clock() -> None:
    rows = _openers()
    rows.extend(
        [
            _row(
                20,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Five"],
                "Substitution",
                "SUB: A Six FOR A Five",
            ),
            _row(
                21,
                "PT07M40.00S",
                "HOM",
                HOME_ID["A Six"],
                "Made Shot",
                "Six Layup (2 PTS)",
                sub_type="Layup",
            ),
            _row(
                22,
                "PT06M00.00S",
                "HOM",
                HOME_ID["A One"],
                "Rebound",
                "One REBOUND",
            ),
            _row(
                23, "PT04M00.00S", "HOM", HOME_ID["A Five"], "Rebound", "Five REBOUND"
            ),
            _row(
                24,
                "PT03M40.00S",
                "HOM",
                HOME_ID["A Five"],
                "Made Shot",
                "Five Layup (2 PTS)",
                sub_type="Layup",
            ),
        ]
    )
    rotation = _rotation_with_return()

    cleaned = clean_pbp(pd.DataFrame(rows), _box(), rotation=rotation)

    assert "A Five" not in _five(cleaned, 21)
    assert "A Five" in _five(cleaned, 22)
    assert "A Six" not in _five(cleaned, 22)


def _rotation_with_return() -> pd.DataFrame:
    rows = []
    for team_id, names, ids in (
        (1, HOME, HOME_ID),
        (2, AWAY, AWAY_ID),
    ):
        for name in names[:5]:
            rows.append(
                {
                    "GAME_ID": "0022600999",
                    "TEAM_ID": team_id,
                    "PERSON_ID": ids[name],
                    "IN_TIME_REAL": 0,
                    "OUT_TIME_REAL": 7200,
                }
            )
    # A Five sits at 8:00 and returns at 6:00. A Six covers that gap.
    for row in rows:
        if row["PERSON_ID"] == HOME_ID["A Five"]:
            row["OUT_TIME_REAL"] = 2400
    rows.append(
        {
            "GAME_ID": "0022600999",
            "TEAM_ID": 1,
            "PERSON_ID": HOME_ID["A Five"],
            "IN_TIME_REAL": 3600,
            "OUT_TIME_REAL": 7200,
        }
    )
    rows.append(
        {
            "GAME_ID": "0022600999",
            "TEAM_ID": 1,
            "PERSON_ID": HOME_ID["A Six"],
            "IN_TIME_REAL": 2400,
            "OUT_TIME_REAL": 3600,
        }
    )
    return pd.DataFrame(rows)
