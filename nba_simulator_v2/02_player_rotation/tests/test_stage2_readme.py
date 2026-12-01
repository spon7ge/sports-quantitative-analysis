"""The layer README states the Stage 2 contract."""

from __future__ import annotations

from pathlib import Path


def test_readme_states_the_stage2_contract():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    lowered = text.lower()
    assert "market" in lowered
    assert "oracle_availability" in text
    assert "report" in lowered
    assert "score-blind" in lowered
    assert "stage 3" in lowered
    assert "does not scale the template" in lowered
    assert "rotowire" in lowered
    minutes_dist = Path(__file__).resolve().parents[1] / "minutes_dist" / "README.md"
    assert minutes_dist.is_file()
