"""The points notebook follows the walk-forward protocol and leaves seasons open."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "notebooks/point_models/00_points_xgboost.ipynb"
)


def _cell_text() -> str:
    notebook = json.loads(NOTEBOOK.read_text())
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def test_notebook_states_the_points_protocol():
    source = _cell_text()
    assert "before tip-off" in source
    assert "2025-26" in source
    assert "2024-25" in source
    assert "last 3 seasons" in source
    assert "LOAD_SEASONS" in source
    assert "SEASON_BASELINE" in source
    assert "LAST10_BASELINE" in source
    assert "score_holdout_once" in source
    assert "run_development" in source


def test_notebook_does_not_keep_the_quantile_workflow():
    source = _cell_text()
    assert "reg:quantileerror" not in source
    assert "ml.plot_reliability_diagram(" not in source
    assert "QUANTILES" not in source
    assert "2026-27" not in source
