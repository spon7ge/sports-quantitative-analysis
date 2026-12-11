"""Odds scrapers persist one snapshot object as a Parquet file."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from src.scrapers.snapshot_io import read_snapshot, snapshot_paths, write_snapshot


def test_write_snapshot_replaces_json_suffix_and_roundtrips(tmp_path: Path) -> None:
    payload = {
        "source": "FanDuel Sportsbook",
        "fetched_at": "2026-12-01T22:45:04Z",
        "count": 1,
        "picks": [
            {
                "full_name": "Luka Doncic",
                "stat_value": 24.5,
                "american_price": -110,
                "choice": "over",
            }
        ],
        "game_lines": [],
    }
    written = write_snapshot(tmp_path / "fanduel_nba_2026-12-01_144504.json", payload)

    assert written.name == "fanduel_nba_2026-12-01_144504.parquet"
    assert not (tmp_path / "fanduel_nba_2026-12-01_144504.json").exists()
    assert list(tmp_path.glob(".*")) == []
    loaded = read_snapshot(written)
    assert loaded["source"] == "FanDuel Sportsbook"
    assert loaded["count"] == 1
    assert loaded["picks"][0]["full_name"] == "Luka Doncic"
    assert loaded["picks"][0]["stat_value"] == 24.5
    assert loaded["picks"][0]["american_price"] == -110
    assert pq.read_table(written).num_rows == 1


def test_write_snapshot_stores_empty_team_markets(tmp_path: Path) -> None:
    written = write_snapshot(
        tmp_path / "pinnacle_nba_2026-12-10_193000_team.parquet",
        {"games": [{"league": "NBA", "team_markets": {}}]},
    )
    loaded = read_snapshot(written)
    assert loaded["games"][0]["league"] == "NBA"
    assert loaded["games"][0]["team_markets"] in (None, {})


def test_snapshot_paths_finds_parquet_and_json(tmp_path: Path) -> None:
    write_snapshot(tmp_path / "novig_nba_2026-12-01_143002_props.parquet", {"fetched_at": "a"})
    (tmp_path / "novig_nba_2026-12-01_150000_props.json").write_text(
        '{"fetched_at": "b"}', encoding="utf-8"
    )
    found = snapshot_paths(tmp_path, "novig_nba_*_props.json")
    assert [path.name for path in found] == [
        "novig_nba_2026-12-01_143002_props.parquet",
        "novig_nba_2026-12-01_150000_props.json",
    ]
    assert read_snapshot(found[1])["fetched_at"] == "b"
