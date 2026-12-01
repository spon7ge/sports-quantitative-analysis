"""Write one draw frame. The player columns are the settlement record."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.live_config import DRAW_COLUMNS


def write_draws(frame: pd.DataFrame, path) -> None:
    """Write ``frame`` to parquet with the live draw columns, in that order."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a DataFrame")
    missing = [column for column in DRAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"draw frame missing {missing}")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.loc[:, list(DRAW_COLUMNS)].to_parquet(dest, index=False)
