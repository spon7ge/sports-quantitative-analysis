"""Build the Layer 1 history tables from the cleaned play-by-play.

    python -m pbp_history --pbp-dir data/PlayByPlay/cleaned \
        --silver-dir data/silver/nba --out data/pbp_history --version v1
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
from pbp_history import HistoryStore, build_layer1

_FILE = re.compile(r"^s(\d{2})_pbp_cleaned\.parquet$")
_BOX_COLUMNS = [
    "game_id",
    "game_date",
    "team_id",
    "team_abbreviation",
    "matchup",
    "team_pts",
    "team_poss",
]


def season_for_file(name: str) -> str:
    """``s26_pbp_cleaned.parquet`` is the 2025-26 season."""

    match = _FILE.match(name)
    if match is None:
        raise ValueError(f"{name} is not a cleaned season file")
    end = 2000 + int(match.group(1))
    return f"{end - 1}-{end % 100:02d}"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pbp-dir", default="data/PlayByPlay/cleaned")
    parser.add_argument("--silver-dir", default="data/silver/nba")
    parser.add_argument("--out", default="data/pbp_history")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    files = sorted(
        path for path in Path(args.pbp_dir).iterdir() if _FILE.match(path.name)
    )
    if not files:
        raise FileNotFoundError(f"no s??_pbp_cleaned.parquet files in {args.pbp_dir}")
    parts: dict[str, list[pd.DataFrame]] = {}
    sources = {}
    for path in files:
        season = season_for_file(path.name)
        box_path = (
            Path(args.silver_dir)
            / season
            / "regular_season"
            / "player_gamelogs.parquet"
        )
        if not box_path.is_file():
            raise FileNotFoundError(f"box score for {season} not found at {box_path}")
        tables = build_layer1(
            pd.read_parquet(path), pd.read_parquet(box_path, columns=_BOX_COLUMNS)
        )
        tiers = (
            tables["reconstruction_quality"]["quality_tier"].value_counts().to_dict()
        )
        print(f"{season}: {len(tables['games']):,} games, tiers {tiers}")
        for name, frame in tables.items():
            parts.setdefault(name, []).append(frame)
        sources[season] = {
            "pbp": str(path),
            "pbp_sha256_16": _digest(path),
            "box": str(box_path),
            "box_sha256_16": _digest(box_path),
        }
    combined = {
        name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()
    }
    folder = HistoryStore(combined).save(args.out, args.version, sources)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
