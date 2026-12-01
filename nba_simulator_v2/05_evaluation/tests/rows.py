"""Shared row builders. Not a conftest module, so tests can import them."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

NOW = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)


def evaluation_row(**overrides: object) -> dict[str, object]:
    """A valid prop row. ``actual`` stays absent until a test sets it."""
    base: dict[str, object] = {
        "game_id": "0022500001",
        "player_id": "2544",
        "stat": "points",
        "line": 25.5,
        "side": "over",
        "price": -110,
        "book": "pinnacle",
        "snapshot_ts": NOW - timedelta(hours=2),
        "decision_ts": NOW - timedelta(hours=1),
        "model_version": "test-model",
        "seed": 7,
        "sim_p_over": 0.55,
        "sim_p_push": 0.02,
        "mc_se": 0.01,
        "edge": 0.03,
    }
    base.update(overrides)
    return base


def team_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "game_id": "0022500001",
        "line_source": "pinnacle",
        "mean_margin_home": 3.5,
        "mean_total": 224.0,
        "snapshot_ts": NOW - timedelta(hours=2),
        "book": "pinnacle",
        "spread_home": -3.5,
        "total_line": 224.5,
        "decision_ts": NOW - timedelta(hours=2),
    }
    base.update(overrides)
    return base
