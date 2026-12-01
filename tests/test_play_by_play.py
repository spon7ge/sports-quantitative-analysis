"""Play-by-play fetches resume from the raw archive, not a new file beside it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.pipeline.bronze.play_by_play import fetch_season_play_by_play


def test_default_fetch_resumes_from_raw_archive(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    season_dir = tmp_path / "data" / "silver" / "nba" / "2026-27" / "regular_season"
    season_dir.mkdir(parents=True)
    pd.DataFrame({"game_id": ["22600001", "22600002"]}).to_parquet(
        season_dir / "player_gamelogs.parquet"
    )

    raw_dir = tmp_path / "data" / "PlayByPlay" / "raw"
    raw_dir.mkdir(parents=True)
    pd.DataFrame({"gameId": ["0022600001"], "actionId": [1]}).to_parquet(
        raw_dir / "s27_pbp.parquet"
    )

    requested: list[str] = []

    def request(game_id: str) -> pd.DataFrame:
        requested.append(game_id)
        return pd.DataFrame({"gameId": [game_id], "actionId": [2]})

    result = fetch_season_play_by_play("2026-27", delay_seconds=0, request=request)

    assert result.path.resolve() == (raw_dir / "s27_pbp.parquet").resolve()
    assert result.skipped == ("0022600001",)
    assert result.fetched == ("0022600002",)
    assert requested == ["0022600002"]
