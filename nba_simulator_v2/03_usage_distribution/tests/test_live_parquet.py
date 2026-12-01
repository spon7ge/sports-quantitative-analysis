"""Parquet roundtrip for a tiny draw frame. No season files."""

from __future__ import annotations

import pandas as pd

from src.live_config import DRAW_COLUMNS
from src.live_parquet import write_draws


def test_write_draws_roundtrips_a_tiny_frame(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "game_id": "tiny",
                "draw_id": 0,
                "player_id": 101,
                "team_id": 1,
                "PTS": 2,
                "FGM": 1,
                "FGA": 1,
                "3PM": 0,
                "3PA": 0,
                "FTM": 0,
                "FTA": 0,
                "REB": 1,
                "AST": 0,
                "TOV": 0,
                "STL": 0,
                "BLK": 0,
                "PF": 1,
                "MIN": 12.5,
            }
        ]
    )
    path = tmp_path / "draws.parquet"
    write_draws(frame, path)
    back = pd.read_parquet(path)
    assert list(back.columns) == list(DRAW_COLUMNS)
    pd.testing.assert_frame_equal(
        back.reset_index(drop=True),
        frame[list(DRAW_COLUMNS)].reset_index(drop=True),
        check_dtype=False,
    )
