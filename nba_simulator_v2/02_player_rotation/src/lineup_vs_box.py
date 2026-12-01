"""Per-player gap between reconstructed lineup seconds and official box seconds.

The comparison calls ``src.reconstruct._reconcile`` on the frames the caller
passes. It does not load a season file and it does not score a minutes model.
Gap seconds are reconstructed minus official box.
"""

from __future__ import annotations

import pandas as pd

from src.reconstruct import _reconcile


def lineup_box_gap(segments: pd.DataFrame, team_box: pd.DataFrame) -> dict:
    """Player gaps and the max absolute gap, in seconds."""
    if not isinstance(segments, pd.DataFrame) or not isinstance(team_box, pd.DataFrame):
        raise TypeError("segments and team_box must be DataFrames")
    missing_box = [column for column in ("player_id", "seconds") if column not in team_box.columns]
    if missing_box:
        raise ValueError(f"team_box is missing columns: {missing_box}")
    if "duration_cs" not in segments.columns:
        raise ValueError("segments need duration_cs plus lineup columns p1..p5")
    reconciled = _reconcile(segments, team_box)
    players = [
        {
            "player_id": int(row.player_id),
            "recon_seconds": float(row.recon_seconds),
            "box_seconds": float(row.box_seconds),
            "gap_seconds": float(row.residual_seconds),
        }
        for row in reconciled.itertuples(index=False)
    ]
    players.sort(key=lambda item: item["player_id"])
    max_abs = max((abs(item["gap_seconds"]) for item in players), default=0.0)
    return {
        "players": players,
        "max_abs_gap_seconds": float(max_abs),
        "comparison": "reconstructed_seconds_minus_official_box_seconds",
        "real_season_loaded": False,
    }
