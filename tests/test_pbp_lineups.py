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


def _rotation_with_period_start_swap() -> pd.DataFrame:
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
                    "OUT_TIME_REAL": 14400,
                }
            )
    for row in rows:
        if row["PERSON_ID"] == HOME_ID["A Five"]:
            row["OUT_TIME_REAL"] = 7200
    rows.append(
        {
            "GAME_ID": "0022600999",
            "TEAM_ID": 1,
            "PERSON_ID": HOME_ID["A Six"],
            "IN_TIME_REAL": 7200,
            "OUT_TIME_REAL": 14400,
        }
    )
    return pd.DataFrame(rows)


def test_rotation_replaces_a_period_start_five_when_the_feed_omits_the_substitution() -> None:
    rows = _openers()
    rows.extend(
        [
            _row(20, "PT06M00.00S", "HOM", HOME_ID["A Five"], "Rebound", "Five REBOUND"),
            _row(
                21,
                "PT00M00.00S",
                "",
                0,
                "period",
                "End of 1st Period",
                sub_type="end",
            ),
            _row(
                22,
                "PT12M00.00S",
                "",
                0,
                "period",
                "Start of 2nd Period",
                period=2,
                sub_type="start",
            ),
            _row(
                23,
                "PT11M40.00S",
                "HOM",
                HOME_ID["A One"],
                "Rebound",
                "One REBOUND",
                period=2,
            ),
            _row(
                24,
                "PT11M20.00S",
                "AWY",
                AWAY_ID["B One"],
                "Rebound",
                "One REBOUND",
                period=2,
            ),
        ]
    )

    without_rotation = clean_pbp(pd.DataFrame(rows), _box())
    cleaned = clean_pbp(
        pd.DataFrame(rows), _box(), rotation=_rotation_with_period_start_swap()
    )

    assert "A Five" in _five(without_rotation, 23)
    assert "A Six" not in _five(without_rotation, 23)
    assert "A Six" in _five(cleaned, 23)
    assert "A Five" not in _five(cleaned, 23)
    assert "A One" in _five(cleaned, 23)


def _double_overtime_rows(game_id: str = "0021800143") -> list[dict]:
    rows = _openers()
    action = 20
    for period, end_clock in (
        (1, "PT00M00.00S"),
        (2, "PT00M00.00S"),
        (3, "PT00M00.00S"),
        (4, "PT00M00.00S"),
        (5, "PT00M00.00S"),
    ):
        start_clock = "PT12M00.00S" if period <= 4 else "PT05M00.00S"
        if period > 1:
            rows.append(
                _row(
                    action,
                    start_clock,
                    "",
                    0,
                    "period",
                    f"Start of period {period}",
                    period=period,
                    sub_type="start",
                )
            )
            action += 1
        rows.append(
            _row(
                action,
                "PT11M00.00S" if period <= 4 else "PT04M00.00S",
                "HOM",
                HOME_ID["A One"],
                "Rebound",
                "One REBOUND",
                period=period,
            )
        )
        action += 1
        rows.append(
            _row(
                action,
                "PT10M40.00S" if period <= 4 else "PT03M40.00S",
                "AWY",
                AWAY_ID["B One"],
                "Rebound",
                "One REBOUND",
                period=period,
            )
        )
        action += 1
        rows.append(
            _row(
                action,
                end_clock,
                "",
                0,
                "period",
                f"End of period {period}",
                period=period,
                sub_type="end",
            )
        )
        action += 1
    rows.extend(
        [
            _row(
                action,
                "PT05M00.00S",
                "",
                0,
                "period",
                "Start of 2nd OT",
                period=6,
                sub_type="start",
            ),
            _row(
                action + 1,
                "PT04M40.00S",
                "HOM",
                HOME_ID["A One"],
                "Rebound",
                "One REBOUND",
                period=6,
            ),
            _row(
                action + 2,
                "PT04M20.00S",
                "AWY",
                AWAY_ID["B One"],
                "Rebound",
                "One REBOUND",
                period=6,
            ),
            _row(
                action + 3,
                "PT00M00.00S",
                "",
                0,
                "period",
                "End of 2nd OT",
                period=6,
                sub_type="end",
            ),
        ]
    )
    for row in rows:
        row["gameId"] = game_id
    return rows


def _box_with_minutes(minutes: dict[str, float], game_id: str = "0021800143") -> pd.DataFrame:
    box = _box()
    box["game_id"] = game_id
    box["min"] = box["player_name"].map(minutes).fillna(0.0)
    return box


def _rotation_with_inverted_sixth_stint(game_id: str = "0021800143") -> pd.DataFrame:
    rows = []
    for team_id, names, ids in ((1, HOME, HOME_ID), (2, AWAY, AWAY_ID)):
        for name in names[:5]:
            rows.append(
                {
                    "GAME_ID": game_id,
                    "TEAM_ID": team_id,
                    "PERSON_ID": ids[name],
                    "IN_TIME_REAL": 0,
                    "OUT_TIME_REAL": 34800,
                }
            )
    for row in rows:
        if row["PERSON_ID"] == HOME_ID["A Five"]:
            row["OUT_TIME_REAL"] = 31800
    rows.append(
        {
            "GAME_ID": game_id,
            "TEAM_ID": 1,
            "PERSON_ID": HOME_ID["A Six"],
            "IN_TIME_REAL": 31800,
            "OUT_TIME_REAL": 34800,
        }
    )
    # B One acts in the second overtime, but his only stints there are inverted.
    # A raw read of GameRotation then shows four away players and skips the period.
    for row in rows:
        if row["PERSON_ID"] == AWAY_ID["B One"]:
            row["OUT_TIME_REAL"] = 31800
        if row["PERSON_ID"] == AWAY_ID["B Five"]:
            row["OUT_TIME_REAL"] = 31800
    rows.append(
        {
            "GAME_ID": game_id,
            "TEAM_ID": 2,
            "PERSON_ID": AWAY_ID["B One"],
            "IN_TIME_REAL": 33000,
            "OUT_TIME_REAL": 32000,
        }
    )
    rows.append(
        {
            "GAME_ID": game_id,
            "TEAM_ID": 2,
            "PERSON_ID": AWAY_ID["B Six"],
            "IN_TIME_REAL": 31800,
            "OUT_TIME_REAL": 34800,
        }
    )
    return pd.DataFrame(rows)


def test_second_overtime_lineup_is_repaired_only_when_events_and_minutes_agree() -> None:
    rows = _double_overtime_rows()
    # Periods 1-5 are 53 minutes. Only A Six, not A Five, plays the last overtime.
    minutes = {name: 58.0 for name in HOME[:4] + AWAY[:4]}
    minutes["A Five"] = 53.0
    minutes["A Six"] = 5.0
    minutes["B Five"] = 53.0
    minutes["B Six"] = 5.0
    box = _box_with_minutes(minutes)
    rotation = _rotation_with_inverted_sixth_stint()

    cleaned = clean_pbp(pd.DataFrame(rows), box, rotation=rotation)
    home_action = int(
        cleaned.loc[cleaned.period.eq(6) & cleaned.teamTricode.eq("HOM"), "actionId"].iloc[0]
    )
    away_action = int(
        cleaned.loc[cleaned.period.eq(6) & cleaned.teamTricode.eq("AWY"), "actionId"].iloc[0]
    )
    home = _five(cleaned, home_action)
    away = _five(cleaned, away_action)

    assert "A Six" in home
    assert "A Five" not in home
    assert "A One" in home
    assert "B Six" in away
    assert "B Five" not in away
    assert "B One" in away


def test_second_overtime_lineup_stays_when_minutes_allow_two_fives() -> None:
    rows = _double_overtime_rows()
    minutes = {name: 58.0 for name in HOME[:4] + AWAY[:4]}
    minutes["A Five"] = 53.0
    minutes["A Six"] = 5.0
    minutes["A Seven"] = 5.0
    minutes["B Five"] = 53.0
    minutes["B Six"] = 5.0
    box = _box_with_minutes(minutes)
    cleaned = clean_pbp(
        pd.DataFrame(rows), box, rotation=_rotation_with_inverted_sixth_stint()
    )
    action = int(cleaned.loc[cleaned.period.eq(6) & cleaned.teamTricode.eq("HOM"), "actionId"].iloc[0])
    five = _five(cleaned, action)

    assert "A Five" in five
    assert "A Six" not in five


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
