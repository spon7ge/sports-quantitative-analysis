import pandas as pd
import pytest

from simulator.minute_features import build_live_features


def history():
    return pd.DataFrame({
        "player_id": [1, 2],
        "player_name": ["Ryan Rollins", "Derrick Jones Jr."],
        "team_id": [10, 10],
        "team_abbreviation": ["MIL", "MIL"],
        "game_id": ["g0", "g0"],
        "game_date": ["2026-12-10", "2026-12-10"],
        "season_year": ["2026-27", "2026-27"],
        "matchup": ["MIL @ MEM", "MIL @ MEM"],
        "pos": ["PG", "SF"],
        "start_position": ["", "F"],
        "min": [20.0, 24.0],
    })


def tonight():
    return pd.DataFrame({
        "player_id": [1, 2],
        "team_id": [10, 10],
        "game_id": ["g1", "g1"],
        "game_date": ["2026-12-12", "2026-12-12"],
        "season_year": ["2026-27", "2026-27"],
        "matchup": ["MIL @ MEM", "MIL @ MEM"],
        "pos": ["PG", "SF"],
        "start_position": ["", ""],
    })


def starters():
    return pd.DataFrame({
        "team": ["MIL", "MIL"],
        "player_name": ["Ryan Rollins", "Derrick Jones Jr"],
        "position": ["PG", "SF"],
        "status": ["confirmed", "confirmed"],
        "fetched_at": ["2026-12-12T19:00:00-08:00", "2026-12-12T19:00:00-08:00"],
    })


def test_live_features_label_rotowire_starting_five():
    features = build_live_features(history(), tonight(), starters=starters())
    labeled = features.sort_values("player_id")

    assert labeled["starting"].tolist() == [1, 1]
    assert labeled["start_position"].tolist() == ["G", "F"]
    assert labeled["start_rate_last_10"].tolist() == [0.0, 1.0]
    assert labeled["min"].isna().all()


def test_live_features_mark_players_off_the_five_as_bench():
    five = starters().iloc[:1]

    features = build_live_features(history(), tonight(), starters=five)
    labeled = features.sort_values("player_id")

    assert labeled["starting"].tolist() == [1, 0]
    assert labeled["start_position"].tolist() == ["G", ""]


def test_live_features_reject_a_team_with_no_posted_five():
    logs = history().assign(team_id=20, team_abbreviation="MEM")
    slate = tonight().assign(team_id=20)

    with pytest.raises(ValueError, match="MEM"):
        build_live_features(logs, slate, starters=starters())
