"""CLI that writes one Pacific slate of NBA closing files."""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "write_nba_closing_lines.py"
)
_spec = importlib.util.spec_from_file_location("write_nba_closing_lines", _SCRIPT)
assert _spec is not None and _spec.loader is not None
slate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slate)


def test_slate_date_rejects_a_non_iso_day() -> None:
    with pytest.raises(ValueError):
        slate.parse_slate_date("11/23/2026")
    with pytest.raises(ValueError):
        slate.parse_slate_date("2026-13-40")


def test_write_slate_writes_the_requested_date_and_reports_missing_books(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    props = tmp_path / "data" / "props"
    folder = props / "prizepicks" / "nba"
    folder.mkdir(parents=True)
    _prizepicks(folder / "prizepicks_nba_2026-11-23_160000.json", "2026-11-23T23:00:00Z", 28.5)
    _prizepicks(folder / "prizepicks_nba_2026-11-23_161500.json", "2026-11-23T23:15:00Z", None)
    _prizepicks(folder / "prizepicks_nba_2026-11-24_160000.json", "2026-11-24T23:00:00Z", 22.5)
    _prizepicks(folder / "prizepicks_nba_2026-11-24_161500.json", "2026-11-24T23:15:00Z", None)

    code = slate.write_slate(props, date(2026, 11, 23))

    written = list((folder / "closing").glob("*.json"))
    assert [path.name for path in written] == ["prizepicks_nba_closing_2026-11-23.json"]
    assert code == 1
    out = capsys.readouterr()
    assert "prizepicks_nba_closing_2026-11-23.json" in out.out
    assert "no underdog NBA snapshots" in out.err
    assert "no RotoWire lineup snapshots" in out.err


def _prizepicks(path: Path, fetched_at: str, line: float | None) -> None:
    projections = []
    if line is not None:
        projections.append(
            {
                "player": "Jalen Brunson",
                "stat_type": "Points",
                "line_score": line,
                "odds_type": "standard",
                "updated_at": fetched_at,
                "league": "NBA",
            }
        )
    path.write_text(
        json.dumps(
            {"source": "PrizePicks", "fetched_at": fetched_at, "projections": projections}
        )
    )
