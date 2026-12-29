"""Repo paths resolve from the clone, not from a machine-specific directory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.paths import cleaned_pbp, player_gamelogs, repo_root, usage_params_dir


def test_repo_root_is_the_clone_that_contains_pyproject() -> None:
    root = repo_root()
    assert (root / "pyproject.toml").is_file()
    assert repo_root(root / "src" / "scrapers" / "nba") == root
    assert "Users" not in str(root / "data").split(str(root))[-1]


def test_repo_root_rejects_a_directory_outside_the_clone(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="could not find repo root"):
        repo_root(tmp_path)


def test_data_paths_stay_inside_the_clone() -> None:
    root = repo_root()
    box = player_gamelogs("2025-26")
    pbp = cleaned_pbp("2025-26")
    assert box == root / "data" / "silver" / "nba" / "2025-26" / "regular_season" / "player_gamelogs.parquet"
    assert pbp == root / "data" / "PlayByPlay" / "cleaned" / "s26_pbp_cleaned.parquet"
    assert player_gamelogs("2025-26", root) == box


def test_usage_params_dir_uses_the_newest_pregame_snapshot(tmp_path: Path) -> None:
    older = tmp_path / "params_pregame_20261101"
    newer = tmp_path / "params_pregame_20261127"
    for directory in (older, newer, tmp_path / "params"):
        directory.mkdir()
        for name in ("players.parquet", "pairs.parquet", "lineups.parquet"):
            (directory / name).write_bytes(b"")
    assert usage_params_dir(tmp_path) == newer


def test_usage_params_dir_falls_back_to_params(tmp_path: Path) -> None:
    directory = tmp_path / "params"
    directory.mkdir()
    for name in ("players.parquet", "pairs.parquet", "lineups.parquet"):
        (directory / name).write_bytes(b"")
    assert usage_params_dir(tmp_path) == directory


def test_usage_params_dir_reports_the_artifacts_directory_when_nothing_is_there(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no usage parameters"):
        usage_params_dir(tmp_path)


def test_notebook_sources_do_not_hardcode_a_machine_path() -> None:
    root = repo_root()
    offenders: list[str] = []
    for path in (*root.glob("*.ipynb"), *root.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts or ".venv" in path.parts:
            continue
        notebook = json.loads(path.read_text())
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            if "/Users/" in source or "params_pregame_2026" in source:
                offenders.append(str(path.relative_to(root)))
                break
    assert offenders == []
