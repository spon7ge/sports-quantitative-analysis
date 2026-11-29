"""Locate the cloned repo and the data files that live inside it.

Callers pass a season or an artifacts directory. The clone is the directory
that contains ``pyproject.toml``, so the same code works on any machine.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PARAM_FILES = ("players.parquet", "pairs.parquet", "lineups.parquet")


def repo_root(start: str | os.PathLike[str] | None = None) -> Path:
    """Walk parents until ``pyproject.toml`` is found."""
    here = Path(start or __file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"could not find repo root from {here}")


def ensure_repo_on_path(start: str | os.PathLike[str] | None = None) -> Path:
    root = repo_root(start)
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    return root


def player_gamelogs(season: str, root: str | os.PathLike[str] | None = None) -> Path:
    base = Path(root) if root is not None else repo_root()
    return (
        base
        / "data"
        / "silver"
        / "nba"
        / season
        / "regular_season"
        / "player_gamelogs.parquet"
    )


def cleaned_pbp(season: str, root: str | os.PathLike[str] | None = None) -> Path:
    base = Path(root) if root is not None else repo_root()
    name = f"s{season[-2:]}_pbp_cleaned.parquet"
    return base / "data" / "PlayByPlay" / "cleaned" / name


def usage_params_dir(artifacts: str | os.PathLike[str]) -> Path:
    """Newest ``params_pregame_*`` snapshot that has the three parameter tables.

    Falls back to ``artifacts/params`` when no dated pregame snapshot is present.
    """
    root = Path(artifacts)
    dated = [
        path
        for path in root.glob("params_pregame_*")
        if path.is_dir() and all((path / name).is_file() for name in _PARAM_FILES)
    ]
    if dated:
        return max(dated, key=lambda path: path.name)
    fallback = root / "params"
    if fallback.is_dir() and all((fallback / name).is_file() for name in _PARAM_FILES):
        return fallback
    raise FileNotFoundError(
        f"no usage parameters under {root}; "
        "expected a params_pregame_* directory or params/"
    )
