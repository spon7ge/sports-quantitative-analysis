"""The Stage 5 README states the log contract."""

from __future__ import annotations

from pathlib import Path


def test_readme_states_the_stage5_contract() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    lowered = text.lower()
    assert "wal" in lowered
    assert "team_closing_lines" in text
    assert "line_source = ?" in text
    assert "paper" in lowered
    assert "1000" in text
    assert "5 minute" in lowered
    assert "pinnacle" in lowered
    assert "rotowire" in lowered
    assert "proxy_line" in text
    assert "oracle_availability" in text
    assert "report" in lowered
    assert "1e-4" in text
    assert "roi is not evidence" in lowered
    assert "pit" in lowered or "crps" in lowered
    assert "not run" in lowered
    assert "does not place" in lowered or "never place" in lowered
