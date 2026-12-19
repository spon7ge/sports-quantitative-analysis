import pandas as pd
import pytest
from game_simulation_engine.data.loaders_helpers import current_nba_season
from game_simulation_engine.minutes.rotations_helper import (
    build_stints,
    load_built_stints,
    load_rotowire,
    recent_minutes_cap,
    redistribute_vacated,
    scale_to_total,
    stints_from_built,
)
from src.scrapers.snapshot_io import write_snapshot

STINT_COLUMNS = ["game_id", "team_id", "period", "lineup", "min", "plus_minus"]


def test_rotations_imports_with_the_rest_of_the_package():
    from game_simulation_engine.minutes.rotations import Rotations

    assert Rotations.__name__ == "Rotations"


def test_scale_to_total_sums_to_240_without_passing_the_cap():
    minutes = pd.Series({1: 48, 2: 40, 3: 30, 4: 25, 5: 20, 6: 15, 7: 10, 8: 8})

    scaled = scale_to_total(minutes)

    assert scaled.sum() == pytest.approx(240)
    assert (scaled <= 42).all()
    assert scaled.loc[1] == pytest.approx(42)


def test_scale_to_total_keeps_each_player_under_his_own_cap():
    minutes = pd.Series({1: 40.0, 2: 30, 3: 30, 4: 30, 5: 25, 6: 20, 7: 15, 8: 10})
    caps = pd.Series({1: 42.0, 2: 42, 3: 42, 4: 42, 5: 42, 6: 42, 7: 42, 8: 42})
    caps[1] = 28.0

    scaled = scale_to_total(minutes, cap=caps)

    assert scaled.sum() == pytest.approx(240)
    assert scaled[1] == pytest.approx(28)
    assert (scaled <= caps + 1e-9).all()


def test_scale_to_total_lifts_every_cap_evenly_when_they_cannot_reach_240():
    minutes = pd.Series({1: 30.0, 2: 30, 3: 30, 4: 30, 5: 30, 6: 30, 7: 30})
    caps = pd.Series(32.0, index=minutes.index)  # 7 x 32 = 224 < 240

    scaled = scale_to_total(minutes, cap=caps, ceiling=42.0)

    assert scaled.sum() == pytest.approx(240)
    assert scaled.max() == pytest.approx(240 / 7)


def test_recent_minutes_cap_is_the_95th_percentile_plus_a_shrinking_cushion():
    rows = [
        {"player_id": 1, "game_date": pd.Timestamp("2026-11-01") + pd.Timedelta(days=i), "min": m}
        for i, m in enumerate([22, 24, 26, 28, 25] * 4)
    ]
    rows += [{"player_id": 2, "game_date": pd.Timestamp("2026-11-01"), "min": 30.0}]
    rows += [{"player_id": 1, "game_date": pd.Timestamp("2026-10-01"), "min": 45.0}]  # older than 20
    logs = pd.DataFrame(rows)

    caps = recent_minutes_cap(logs, [1, 2, 3])

    assert caps[1] == pytest.approx(28 + 24 / 20)
    assert caps[2] == 48  # one game is too few to cap
    assert caps[3] == 48  # no games at all


def test_load_rotowire_uses_the_same_snapshot_names_as_the_lineup_loader(tmp_path):
    write_snapshot(
        tmp_path / "rotowire_nba_2026-12-13_120000.parquet", _snapshot("MIL")
    )
    # Sorts after the real snapshot. The lineup loader ignores this name.
    write_snapshot(tmp_path / "rotowire_nba_notes.parquet", _snapshot("XXX"))

    news = load_rotowire(tmp_path, "MIL")

    assert news["starters"] == {
        "karl anthony towns",
        "player two",
        "player three",
        "player four",
    }
    assert news["out"] == {"out starter"}
    assert news["questionable"] == {"maybe guy"}
    assert news["confirmed"] is True


def test_built_stints_keep_both_lineups_and_the_margin_change():
    stints = pd.DataFrame(
        {
            "stint_id": [1, 2],
            "gameId": ["g1", "g1"],
            "period": [1, 1],
            "home_team_id": [10, 10],
            "away_team_id": [20, 20],
            "home_1_id": [1, 1],
            "home_2_id": [2, 2],
            "home_3_id": [3, 3],
            "home_4_id": [4, 4],
            "home_5_id": [5, 6],
            "away_1_id": [11, 11],
            "away_2_id": [12, 12],
            "away_3_id": [13, 13],
            "away_4_id": [14, 14],
            "away_5_id": [15, 15],
            "start": [0.0, 600.0],
            "seconds": [600.0, 120.0],
            "start_margin_home": [0, 4],
        }
    )
    team_games = pd.DataFrame(
        {
            "gameId": ["g1", "g1"],
            "side": ["h", "v"],
            "pts": [110.0, 100.0],
        }
    )

    built = stints_from_built(stints, team_games)

    assert list(built.columns) == STINT_COLUMNS
    home = built[built["team_id"] == 10]
    assert home["min"].tolist() == [10.0, 2.0]
    assert home["plus_minus"].tolist() == [4.0, 6.0]
    assert home["lineup"].tolist()[1] == (1, 2, 3, 4, 6)
    away = built[built["team_id"] == 20]
    assert away["plus_minus"].tolist() == [-4.0, -6.0]
    assert away["lineup"].tolist()[0] == (11, 12, 13, 14, 15)


def test_load_built_stints_reads_s27_without_rebuilding_lineups():
    built = load_built_stints("2026-27")

    assert list(built.columns) == STINT_COLUMNS
    assert built["game_id"].nunique() > 300
    assert built["lineup"].map(len).eq(5).all()
    margins = built.groupby(["game_id", "team_id"])["plus_minus"].sum()
    assert margins.groupby("game_id").sum().abs().max() == pytest.approx(0)
    minutes = built.groupby(["game_id", "team_id"])["min"].sum()
    assert minutes.groupby("game_id").nunique().eq(1).all()


def test_build_stints_on_empty_play_by_play_is_empty():
    logs = pd.DataFrame(columns=["game_id", "team_id", "player_name", "player_id"])
    pbp = pd.DataFrame(
        columns=[
            "gameId",
            "actionId",
            "period",
            "clock",
            "teamId",
            "location",
            "scoreHome",
            "scoreAway",
            "player_1",
            "player_2",
            "player_3",
            "player_4",
            "player_5",
            "opp_player_1",
            "opp_player_2",
            "opp_player_3",
            "opp_player_4",
            "opp_player_5",
        ]
    )

    stints = build_stints(pbp, logs)

    assert list(stints.columns) == STINT_COLUMNS
    assert stints.empty


def test_build_stints_gives_each_team_the_period_and_the_final_margin():
    home = ["Home One", "Home Two", "Home Three", "Home Four", "Home Five"]
    away = ["Away One", "Away Two", "Away Three", "Away Four", "Away Five"]
    rows = [
        _pbp_row(1, "PT12M00.00S", "h", 1, home, away, 0, 0),
        _pbp_row(2, "PT12M00.00S", "v", 2, away, home, 0, 0),
        _pbp_row(3, "PT00M00.00S", "h", 1, home, away, 12, 10),
    ]
    logs = pd.DataFrame(
        [
            {"game_id": "g1", "team_id": 1, "player_id": 100 + i, "player_name": name}
            for i, name in enumerate(home, start=1)
        ]
        + [
            {"game_id": "g1", "team_id": 2, "player_id": 200 + i, "player_name": name}
            for i, name in enumerate(away, start=1)
        ]
    )

    stints = build_stints(pd.DataFrame(rows), logs)

    assert stints.groupby("team_id")["min"].sum().to_dict() == {
        1: pytest.approx(12),
        2: pytest.approx(12),
    }
    assert stints.groupby("team_id")["plus_minus"].sum().to_dict() == {
        1: pytest.approx(2),
        2: pytest.approx(-2),
    }
    assert 0 not in set().union(*stints["lineup"])


def test_build_stints_reads_a_countdown_clock() -> None:
    home = ["Home One", "Home Two", "Home Three", "Home Four", "Home Five"]
    away = ["Away One", "Away Two", "Away Three", "Away Four", "Away Five"]
    rows = [
        _pbp_row(1, "12:00", "h", 1, home, away, 0, 0),
        _pbp_row(2, "12:00", "v", 2, away, home, 0, 0),
        _pbp_row(3, "0:00", "h", 1, home, away, 12, 10),
    ]
    logs = pd.DataFrame(
        [
            {"game_id": "g1", "team_id": 1, "player_id": 100 + i, "player_name": name}
            for i, name in enumerate(home, start=1)
        ]
        + [
            {"game_id": "g1", "team_id": 2, "player_id": 200 + i, "player_name": name}
            for i, name in enumerate(away, start=1)
        ]
    )

    stints = build_stints(pd.DataFrame(rows), logs)

    assert stints.groupby("team_id")["min"].sum().to_dict() == {
        1: pytest.approx(12),
        2: pytest.approx(12),
    }


def test_project_accepts_the_gamelog_and_league_roster_already_used_in_simulator():
    from game_simulation_engine.minutes.rotations import Rotations

    logs = _logs()
    roster = pd.DataFrame(
        {
            "player_id": list(range(1, 11)) + [99],
            "team_id": [10] * 10 + [99],
            "player_name": [
                "Karl-Anthony Towns",
                "Player Two",
                "Player Three",
                "Player Four",
                "Player Five",
                "Player Six",
                "Player Seven",
                "Player Eight",
                "Player Nine",
                "Player Ten",
                "Other Team",
            ],
        }
    )
    news = {
        "starters": {
            "karl anthony towns",
            "player two",
            "player three",
            "player four",
            "player five",
        },
        "out": {"player ten"},
        "questionable": set(),
        "confirmed": True,
        "fetched_at": "2024-01-10T12:00:00",
    }
    rotation = Rotations(
        "MIL", {i: 30 for i in range(1, 10)}, logs, _empty_stints(), as_of="2024-01-05"
    )

    projected = rotation.project(news, roster=roster)

    assert rotation.season == current_nba_season()
    assert rotation.game_ids == ["g1"]
    assert 99 not in projected.index
    assert 10 not in projected.index
    assert set(range(1, 6)) <= set(projected.index)
    assert projected["proj_min"].sum() == pytest.approx(240)
    assert (projected.loc[list(range(1, 6)), "proj_min"] > 0).all()
    assert projected["lineup_status"].eq("confirmed").all()


def test_missing_starter_is_rejected():
    from game_simulation_engine.minutes.rotations import Rotations

    roster = pd.DataFrame(
        {
            "player_id": [1],
            "name": ["Player One"],
        }
    )
    news = {
        "starters": {"ghost player"},
        "out": set(),
        "questionable": set(),
        "confirmed": False,
        "fetched_at": None,
    }
    rotation = Rotations("MIL", {1: 30}, _logs(), _empty_stints(), season="2024-25")

    with pytest.raises(ValueError, match="ghost player"):
        rotation.project(news, roster=roster)


def test_vacated_minutes_go_to_the_same_position():
    minutes = pd.Series({1: 30.0, 2: 20.0, 3: 10.0, 4: 18.0})
    group = pd.Series({1: "center", 2: "center", 3: "center", 4: "guard"})
    out = pd.Series({1: True, 2: False, 3: False, 4: False})

    got = redistribute_vacated(minutes, group, out)

    assert got[2] == pytest.approx(40)
    assert got[3] == pytest.approx(20)
    assert got[4] == pytest.approx(18)
    assert got[1] == pytest.approx(30)


def test_vacated_minutes_stop_at_a_teammates_cap_and_go_to_the_rest():
    minutes = pd.Series({1: 30.0, 2: 20.0, 3: 10.0, 4: 18.0})
    group = pd.Series({1: "center", 2: "center", 3: "center", 4: "guard"})
    out = pd.Series({1: True, 2: False, 3: False, 4: False})
    cap = pd.Series({1: 48.0, 2: 26.0, 3: 48.0, 4: 48.0})

    got = redistribute_vacated(minutes, group, out, cap=cap)

    assert got[2] == pytest.approx(26)
    assert got[3] == pytest.approx(34)
    assert got[4] == pytest.approx(18)


def test_vacated_minutes_the_group_cannot_take_are_left_for_the_240_scale():
    minutes = pd.Series({1: 30.0, 2: 20.0, 3: 18.0})
    group = pd.Series({1: "center", 2: "center", 3: "guard"})
    out = pd.Series({1: True, 2: False, 3: False})
    cap = pd.Series({1: 48.0, 2: 25.0, 3: 48.0})

    got = redistribute_vacated(minutes, group, out, cap=cap)

    assert got[2] == pytest.approx(25)
    assert got[3] == pytest.approx(18)


def test_vacated_minutes_stay_put_when_that_position_has_nobody_left():
    minutes = pd.Series({1: 30.0, 2: 20.0})
    group = pd.Series({1: "center", 2: "guard"})
    out = pd.Series({1: True, 2: False})

    got = redistribute_vacated(minutes, group, out)

    assert got[2] == pytest.approx(20)
    assert got[1] == pytest.approx(30)


def test_project_gives_a_backup_the_minutes_of_the_teammate_who_is_out():
    from game_simulation_engine.minutes.rotations import Rotations

    logs = _position_logs()
    roster = pd.DataFrame(
        {
            "player_id": list(range(1, 9)),
            "team_id": [10] * 8,
            "player_name": [
                "Starting Center",
                "Backup Center",
                "Player Three",
                "Player Four",
                "Player Five",
                "Player Six",
                "Player Seven",
                "Player Eight",
            ],
        }
    )
    news = {
        "starters": {
            "player three",
            "player four",
            "player five",
            "player six",
            "player seven",
        },
        "out": {"starting center"},
        "questionable": set(),
        "confirmed": True,
        "fetched_at": "2024-01-02T12:00:00",
    }
    predictions = {
        1: 32.0,
        2: 12.0,
        3: 32.0,
        4: 32.0,
        5: 32.0,
        6: 32.0,
        7: 32.0,
        8: 32.0,
    }
    rotation = Rotations(
        "MIL", predictions, logs, _empty_stints(), as_of="2024-01-05", season="2024-25"
    )

    projected = rotation.project(news, roster=roster)

    assert 1 not in projected.index
    assert projected["proj_min"].sum() == pytest.approx(240)
    guards = projected.loc[list(range(3, 9)), "proj_min"]
    assert projected.at[2, "proj_min"] > guards.max()


def test_missing_out_player_is_rejected():
    from game_simulation_engine.minutes.rotations import Rotations

    roster = pd.DataFrame(
        {
            "player_id": [1],
            "name": ["Player One"],
        }
    )
    news = {
        "starters": set(),
        "out": {"ghost player"},
        "questionable": set(),
        "confirmed": False,
        "fetched_at": None,
    }
    rotation = Rotations("MIL", {1: 30}, _logs(), _empty_stints(), season="2024-25")

    with pytest.raises(ValueError, match="ghost player"):
        rotation.load_players(news, roster=roster)


def _snapshot(team):
    names = [
        "Karl Anthony Towns",
        "Player Two",
        "Player Three",
        "Player Four",
        "Out Starter",
    ]
    if team != "MIL":
        names = ["Other One", "Other Two", "Other Three", "Other Four", "Other Five"]
    injuries = []
    if team == "MIL":
        injuries = [
            {"name": "Out Starter", "position": "C", "badge": "OUT"},
            {"name": "Maybe Guy", "position": "F", "badge": "QUES"},
        ]
    return {
        "source": "rotowire",
        "url": "https://example.test",
        "fetched_at": "2026-12-13T12:00:00-08:00",
        "games": [
            {
                "away": {
                    "team": "MEM",
                    "status": "projected",
                    "lineup": [],
                    "may_not_play": [],
                },
                "home": {
                    "team": team,
                    "status": "confirmed",
                    "lineup": [{"name": name, "position": "G"} for name in names],
                    "may_not_play": injuries,
                },
            }
        ],
    }


def _pbp_row(action_id, clock, location, team_id, own, opp, home_score, away_score):
    row = {
        "gameId": "g1",
        "actionId": action_id,
        "period": 1,
        "clock": clock,
        "location": location,
        "teamId": team_id,
        "scoreHome": home_score,
        "scoreAway": away_score,
    }
    for i, name in enumerate(own, start=1):
        row[f"player_{i}"] = name
    for i, name in enumerate(opp, start=1):
        row[f"opp_player_{i}"] = name
    return row


def _logs():
    rows = []
    for game_id, game_date in (("g1", "2024-01-01"), ("g2", "2024-01-10")):
        for player_id in range(1, 10):
            rows.append(
                {
                    "game_id": game_id,
                    "game_date": game_date,
                    "team_id": 10,
                    "team_abbreviation": "MIL",
                    "player_id": player_id,
                    "player_name": {
                        1: "Karl-Anthony Towns",
                        2: "Player Two",
                        3: "Player Three",
                        4: "Player Four",
                        5: "Player Five",
                        6: "Player Six",
                        7: "Player Seven",
                        8: "Player Eight",
                        9: "Player Nine",
                    }[player_id],
                    "min": 30.0 if player_id < 9 else 2.0,
                    "start_position": "G" if player_id <= 5 else "",
                    "team_plus_minus": 5,
                }
            )
    return pd.DataFrame(rows)


def _position_logs():
    names = {
        1: "Starting Center",
        2: "Backup Center",
        3: "Player Three",
        4: "Player Four",
        5: "Player Five",
        6: "Player Six",
        7: "Player Seven",
        8: "Player Eight",
    }
    rows = []
    for player_id, name in names.items():
        rows.append(
            {
                "game_id": "g1",
                "game_date": "2024-01-01",
                "team_id": 10,
                "team_abbreviation": "MIL",
                "player_id": player_id,
                "player_name": name,
                "min": 24.0,
                "pos": "C" if player_id <= 2 else "PG",
                "start_position": "C" if player_id == 1 else "",
                "team_plus_minus": 5,
            }
        )
    return pd.DataFrame(rows)


def _empty_stints():
    return pd.DataFrame(columns=STINT_COLUMNS)
