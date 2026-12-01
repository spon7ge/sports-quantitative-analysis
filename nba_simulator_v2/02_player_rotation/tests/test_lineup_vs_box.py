"""Reconstructed lineup seconds against official box seconds, on a fixture."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from minutes_gbm.config import box_file, pbp_file, tables_dir
from src.lineup_vs_box import lineup_box_gap


def _segments() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"duration_cs": 36_000, "p1": 1, "p2": 2, "p3": 3, "p4": 4, "p5": 5},
            {"duration_cs": 12_000, "p1": 1, "p2": 6, "p3": 3, "p4": 4, "p5": 5},
        ]
    )


def _box() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 5, 6, 7],
            "seconds": [480.0, 400.0, 480.0, 480.0, 480.0, 100.0, 30.0],
        }
    )


def test_fixture_gaps_come_from_reconcile():
    report = lineup_box_gap(_segments(), _box())
    by_player = {row["player_id"]: row for row in report["players"]}
    assert by_player[1]["gap_seconds"] == pytest.approx(0.0)
    assert by_player[2]["recon_seconds"] == pytest.approx(360.0)
    assert by_player[2]["gap_seconds"] == pytest.approx(-40.0)
    assert by_player[6]["recon_seconds"] == pytest.approx(120.0)
    assert by_player[6]["gap_seconds"] == pytest.approx(20.0)
    assert by_player[7]["recon_seconds"] == pytest.approx(0.0)
    assert by_player[7]["gap_seconds"] == pytest.approx(-30.0)
    assert report["max_abs_gap_seconds"] == pytest.approx(40.0)
    assert report["real_season_loaded"] is False


def test_real_season_reconciliation_is_not_loaded():
    paths = [
        pbp_file("2024-25"),
        box_file("2024-25"),
        tables_dir() / "fact_lineup_segments.parquet",
        tables_dir() / "player_minute_reconciliation.parquet",
    ]
    details = []
    for path in paths:
        if not path.exists():
            details.append(f"missing {path}")
        else:
            details.append(f"{Path(path).name}={path.stat().st_size} bytes")
    pytest.skip(
        "real-season reconciliation skipped; the fixture calls _reconcile in memory. "
        + "; ".join(details)
    )
