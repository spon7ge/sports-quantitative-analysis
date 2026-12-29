"""The quantile notebook must call the ml_insights name they actually import."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks/point_models/01_points_xgboost.ipynb"


def _cell_text(path: Path) -> str:
    notebook = json.loads(path.read_text())
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def test_reliability_diagram_uses_imported_ml_insights_alias():
    source = _cell_text(NOTEBOOK)
    assert "import ml_insights as ml" in source
    assert "ml.plot_reliability_diagram(" in source
    assert "mli.plot_reliability_diagram(" not in source
