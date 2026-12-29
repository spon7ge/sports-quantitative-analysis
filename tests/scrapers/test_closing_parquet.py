"""Closing-line files are Parquet snapshots."""

from __future__ import annotations

from pathlib import Path

from src.odds.closing_lines import write_closing_files
from src.scrapers.snapshot_io import read_snapshot, write_snapshot


def test_closing_file_is_parquet(tmp_path: Path) -> None:
    snaps = tmp_path / "snaps"
    write_snapshot(
        snaps / "prizepicks_nba_2026-12-10_180000.parquet",
        {
            "fetched_at": "2026-12-10T18:00:00-08:00",
            "projections": [
                {
                    "player": "Luka Doncic",
                    "stat_type": "Points",
                    "line_score": 28.5,
                    "odds_type": "standard",
                }
            ],
        },
    )
    write_snapshot(
        snaps / "prizepicks_nba_2026-12-10_181500.parquet",
        {
            "fetched_at": "2026-12-10T18:15:00-08:00",
            "projections": [],
        },
    )

    written = write_closing_files(snaps, tmp_path / "closing", book="prizepicks")

    assert [path.name for path in written] == ["prizepicks_nba_closing_2026-12-10.parquet"]
    assert list((tmp_path / "closing").glob("*.json")) == []
    payload = read_snapshot(written[0])
    assert payload["date"] == "2026-12-10"
    assert payload["players"][0]["player"] == "Luka Doncic"
    assert payload["players"][0]["lines"][0]["line_score"] == 28.5
