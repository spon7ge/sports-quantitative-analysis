import pandas as pd
import pytest

from src.scrapers.snapshot_io import write_snapshot
from game_simulation_engine.data.loaders import load_rotowire_starters, load_teams_active_roster
from game_simulation_engine.data.loaders_helpers import ROOT


def _snapshot(name, team="MIL", fetched_at="2026-12-12T19:00:00-08:00"):
    return {
        "source": "rotowire",
        "url": "https://example.test",
        "fetched_at": fetched_at,
        "games": [
            {
                "away": {
                    "team": team,
                    "status": "confirmed",
                    "lineup": [
                        {"name": name, "position": "PG"},
                        {"name": "Bench Not Listed", "position": "SG"},
                    ],
                    "may_not_play": [{"name": "Out Player", "position": "C", "badge": "OUT"}],
                },
                "home": {
                    "team": "MEM",
                    "status": "projected",
                    "lineup": [{"name": "Cam Spencer", "position": "SF"}],
                    "may_not_play": [],
                },
            }
        ],
    }


def test_loader_root_is_the_repository_root():
    assert (ROOT / "game_simulation_engine" / "data" / "loaders.py").is_file()
    assert (ROOT / "data").is_dir()


def test_load_rotowire_starters_uses_latest_snapshot(tmp_path):
    write_snapshot(tmp_path / "rotowire_nba_2026-12-11_190000.parquet", _snapshot("Old Name"))
    write_snapshot(
        tmp_path / "rotowire_nba_2026-12-12_190000.parquet",
        _snapshot("Ryan Rollins", fetched_at="2026-12-12T19:00:00-08:00"),
    )
    pd.DataFrame({"ignore": [1]}).to_parquet(tmp_path / "zzz.parquet")

    starters = load_rotowire_starters(tmp_path)

    assert set(starters["player_name"]) == {"Ryan Rollins", "Bench Not Listed", "Cam Spencer"}
    assert starters.loc[starters["player_name"].eq("Ryan Rollins"), "team"].item() == "MIL"
    assert starters.loc[starters["player_name"].eq("Ryan Rollins"), "position"].item() == "PG"
    assert starters["fetched_at"].eq("2026-12-12T19:00:00-08:00").all()
    assert "Old Name" not in set(starters["player_name"])
    assert "Out Player" not in set(starters["player_name"])


def test_load_rotowire_starters_requires_a_snapshot(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rotowire_starters(tmp_path)


def _player_index_frame():
    return pd.DataFrame({
        "PERSON_ID": [101, 102, 103, 101],
        "TEAM_ID": [1610612748, 1610612748, 0, 1610612748],
        "PLAYER_FIRST_NAME": ["Bam", "Haywood", "Free", "Bam"],
        "PLAYER_LAST_NAME": ["Adebayo", "Highsmith", "Agent", "Adebayo"],
        "ROSTER_STATUS": ["Active", "Inactive", "Active", "Active"],
    })


def test_load_teams_active_roster_keeps_active_players_on_a_team():
    roster = load_teams_active_roster("2026-27", getter=lambda season: _player_index_frame())

    assert roster.to_dict("records") == [
        {"player_id": 101, "team_id": 1610612748, "player_name": "Bam Adebayo"},
    ]


def test_load_teams_active_roster_rejects_a_bad_season():
    with pytest.raises(ValueError, match="2026-28"):
        load_teams_active_roster("2026-28", getter=lambda season: _player_index_frame())
