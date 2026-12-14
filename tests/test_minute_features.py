import pandas as pd
import pytest
from game_simulation_engine.minutes.minute_features import MinuteFeaturesBuilder, build_live_features
from game_simulation_engine.minutes.minutes_model import XGBoostMinutesModel


def history():
    return pd.DataFrame(
        {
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
        }
    )


def tonight():
    return pd.DataFrame(
        {
            "player_id": [1, 2],
            "team_id": [10, 10],
            "game_id": ["g1", "g1"],
            "game_date": ["2026-12-12", "2026-12-12"],
            "season_year": ["2026-27", "2026-27"],
            "matchup": ["MIL @ MEM", "MIL @ MEM"],
            "pos": ["PG", "SF"],
            "start_position": ["", ""],
        }
    )


def starters():
    return pd.DataFrame(
        {
            "team": ["MIL", "MIL"],
            "player_name": ["Ryan Rollins", "Derrick Jones Jr"],
            "position": ["PG", "SF"],
            "status": ["confirmed", "confirmed"],
            "fetched_at": ["2026-12-12T19:00:00-08:00", "2026-12-12T19:00:00-08:00"],
        }
    )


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


def test_same_position_absence_is_a_feature_and_another_position_is_not():
    logs = _availability_logs()

    features = MinuteFeaturesBuilder(logs).build()
    game = features[features["game_id"] == "g2"].set_index("player_id")

    assert game.at[3, "vacated_min_same_position"] == pytest.approx(20)
    assert game.at[3, "n_out_same_position"] == 1
    assert game.at[1, "vacated_min_same_position"] == 0
    assert game.at[1, "n_out_same_position"] == 0
    assert (
        features.loc[features["game_id"] == "g0", "vacated_min_same_position"]
        .eq(0)
        .all()
    )


def test_an_absence_older_than_ten_games_is_ignored():
    rows = []
    for game_number in range(12):
        rows.append(
            _player_row(
                3, f"g{game_number:02d}", f"2026-01-{game_number + 1:02d}", "C", 10
            )
        )
        if game_number == 0:
            rows.append(_player_row(2, "g00", "2026-01-01", "C", 30))
    features = MinuteFeaturesBuilder(pd.DataFrame(rows)).build().set_index("game_id")

    assert features.at["g01", "vacated_min_same_position"] == pytest.approx(30)
    assert features.at["g11", "vacated_min_same_position"] == 0


def test_a_new_season_does_not_inherit_last_season_absences():
    rows = [
        _player_row(2, "g0", "2025-04-10", "C", 36, season="2024-25"),
        _player_row(3, "g0", "2025-04-10", "C", 10, season="2024-25"),
        _player_row(3, "g1", "2025-10-25", "C", 12, season="2025-26"),
    ]
    features = MinuteFeaturesBuilder(pd.DataFrame(rows)).build()
    opener = features[features["game_id"] == "g1"].iloc[0]

    assert opener["vacated_min_same_position"] == 0
    assert opener["n_out_same_position"] == 0


def test_live_features_see_a_teammate_left_off_the_slate():
    logs = pd.DataFrame(
        [
            _player_row(1, "g0", "2026-12-10", "PG", 20, name="Wing Guard"),
            _player_row(2, "g0", "2026-12-10", "C", 36, name="Star Center"),
            _player_row(3, "g0", "2026-12-10", "C", 12, name="Backup Center"),
        ]
    )
    slate = pd.DataFrame(
        [
            _player_row(1, "g1", "2026-12-12", "PG", None, name="Wing Guard"),
            _player_row(3, "g1", "2026-12-12", "C", None, name="Backup Center"),
        ]
    ).drop(columns="min")
    five = pd.DataFrame(
        {
            "team": ["MIL", "MIL"],
            "player_name": ["Wing Guard", "Backup Center"],
            "position": ["PG", "C"],
            "status": ["confirmed", "confirmed"],
            "fetched_at": ["2026-12-12T19:00:00-08:00", "2026-12-12T19:00:00-08:00"],
        }
    )

    features = build_live_features(logs, slate, starters=five).set_index("player_id")

    assert features.at[3, "vacated_min_same_position"] == pytest.approx(36)
    assert features.at[3, "n_out_same_position"] == 1
    assert features.at[1, "vacated_min_same_position"] == 0


def test_model_uses_teammate_availability():
    columns = XGBoostMinutesModel(pd.DataFrame({"game_date": []})).feature_columns

    assert "vacated_min_same_position" in columns
    assert "n_out_same_position" in columns


def test_live_features_reject_a_team_with_no_posted_five():
    logs = history().assign(team_id=20, team_abbreviation="MEM")
    slate = tonight().assign(team_id=20)

    with pytest.raises(ValueError, match="MEM"):
        build_live_features(logs, slate, starters=starters())


def _player_row(
    player_id, game_id, game_date, pos, minutes, season="2025-26", name=None
):
    return {
        "player_id": player_id,
        "player_name": name or f"Player {player_id}",
        "team_id": 10,
        "team_abbreviation": "MIL",
        "game_id": game_id,
        "game_date": game_date,
        "season_year": season,
        "matchup": "MIL vs. MEM",
        "pos": pos,
        "start_position": "",
        "min": minutes,
    }


def _availability_logs():
    # g0 and g1 include the starter. g2 is the game he misses.
    rows = []
    for game_id, game_date, starter_minutes in (
        ("g0", "2026-01-01", 10.0),
        ("g1", "2026-01-03", 30.0),
    ):
        rows.append(_player_row(1, game_id, game_date, "PG", 20))
        rows.append(_player_row(2, game_id, game_date, "C", starter_minutes))
        rows.append(_player_row(3, game_id, game_date, "C", 8))
    rows.append(_player_row(1, "g2", "2026-01-05", "PG", 20))
    rows.append(_player_row(3, "g2", "2026-01-05", "C", 8))
    return pd.DataFrame(rows)
