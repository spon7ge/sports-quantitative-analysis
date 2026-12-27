"""NBA stats refresh must also fetch and clean play-by-play for the engine."""

from pathlib import Path

import pandas as pd
import pytest


def _write_logs(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _write_ids(path: Path, column: str, game_ids: list[str], extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({column: game_ids})
    if extra:
        for key, value in extra.items():
            frame[key] = value
    frame.to_parquet(path, index=False)


def test_keep_line_columns_restores_values_dropped_by_a_stats_rebuild() -> None:
    from src.pipeline.silver.build import keep_line_columns

    previous = pd.DataFrame(
        {
            "game_id": ["0022600001", "0022600001"],
            "player_id": [1, 2],
            "game_total": [220.5, 220.5],
            "team_spread": [-3.5, -3.5],
            "player_team_spread": [-3.5, 3.5],
        }
    )
    rebuilt = pd.DataFrame(
        {
            "game_id": ["0022600001", "0022600001", "0022600002"],
            "player_id": [1, 2, 3],
            "pts": [10, 12, 8],
        }
    )

    kept = keep_line_columns(rebuilt, previous)

    assert list(kept.loc[kept["player_id"].eq(1), "game_total"]) == [220.5]
    assert list(kept.loc[kept["player_id"].eq(2), "player_team_spread"]) == [3.5]
    assert pd.isna(kept.loc[kept["player_id"].eq(3), "game_total"]).all()
    for name in ("game_total", "team_spread", "player_team_spread"):
        assert name in kept.columns


def test_keep_line_columns_does_not_overwrite_fresh_lines() -> None:
    from src.pipeline.silver.build import keep_line_columns

    previous = pd.DataFrame(
        {
            "game_id": ["0022600001"],
            "player_id": [1],
            "game_total": [220.5],
            "team_spread": [-3.5],
            "player_team_spread": [-3.5],
        }
    )
    rebuilt = pd.DataFrame(
        {
            "game_id": ["0022600001"],
            "player_id": [1],
            "game_total": [231.0],
            "team_spread": [-6.5],
            "player_team_spread": [-6.5],
        }
    )

    kept = keep_line_columns(rebuilt, previous)

    assert kept.loc[0, "game_total"] == 231.0
    assert kept.loc[0, "player_team_spread"] == -6.5


def test_pbp_ready_fails_when_raw_play_by_play_misses_a_gamelog_game(tmp_path: Path) -> None:
    from src.pipeline.pbp import assert_pbp_ready

    season = "2026-27"
    _write_logs(
        tmp_path / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet",
        [
            {"game_id": "0022600001", "game_date": "2026-12-25"},
            {"game_id": "0022600002", "game_date": "2026-12-26"},
        ],
    )
    _write_ids(tmp_path / "data" / "PlayByPlay" / "raw" / "s27_pbp.parquet", "gameId", ["0022600001"])
    _write_ids(tmp_path / "data" / "PlayByPlay" / "built" / "s27" / "events.parquet", "gameId", ["0022600001"])

    with pytest.raises(RuntimeError, match="raw play-by-play"):
        assert_pbp_ready(season, tmp_path)


def test_pbp_ready_fails_when_latest_games_are_missing_from_cleaned_events(tmp_path: Path) -> None:
    from src.pipeline.pbp import assert_pbp_ready

    season = "2026-27"
    _write_logs(
        tmp_path / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet",
        [
            {"game_id": "0022600001", "game_date": "2026-12-25"},
            {"game_id": "0022600002", "game_date": "2026-12-26"},
        ],
    )
    _write_ids(
        tmp_path / "data" / "PlayByPlay" / "raw" / "s27_pbp.parquet",
        "gameId",
        ["0022600001", "0022600002"],
    )
    # player_game can carry the new date from the box score even when events were not rebuilt.
    _write_ids(
        tmp_path / "data" / "PlayByPlay" / "built" / "s27" / "player_game.parquet",
        "gameId",
        ["0022600001", "0022600002"],
        extra={"game_date": ["2026-12-25", "2026-12-26"]},
    )
    _write_ids(tmp_path / "data" / "PlayByPlay" / "built" / "s27" / "events.parquet", "gameId", ["0022600001"])

    with pytest.raises(RuntimeError, match="cleaned play-by-play"):
        assert_pbp_ready(season, tmp_path)


def test_pbp_ready_accepts_older_games_the_lineup_cleaner_skipped(tmp_path: Path) -> None:
    from src.pipeline.pbp import assert_pbp_ready

    season = "2026-27"
    _write_logs(
        tmp_path / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet",
        [
            {"game_id": "0022600001", "game_date": "2026-12-02"},
            {"game_id": "0022600002", "game_date": "2026-12-26"},
        ],
    )
    _write_ids(
        tmp_path / "data" / "PlayByPlay" / "raw" / "s27_pbp.parquet",
        "gameId",
        ["0022600001", "0022600002"],
    )
    _write_ids(tmp_path / "data" / "PlayByPlay" / "built" / "s27" / "events.parquet", "gameId", ["0022600002"])

    assert_pbp_ready(season, tmp_path)


def test_pbp_cli_fails_when_fetch_leaves_games_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.pipeline import pbp as pbp_pipeline
    from src.pipeline.bronze.play_by_play import PlayByPlayFetchResult

    def fake_fetch(*_args, **_kwargs):
        return PlayByPlayFetchResult(
            path=Path("raw.parquet"),
            fetched=(),
            skipped=(),
            failed=("0022600999",),
        )

    monkeypatch.setattr(
        "src.pipeline.bronze.play_by_play.fetch_season_play_by_play",
        fake_fetch,
    )
    monkeypatch.setattr(pbp_pipeline, "season_gamelogs", lambda *_args, **_kwargs: pd.DataFrame())
    monkeypatch.setattr(pbp_pipeline, "clean_fetched_pbp", lambda *_args, **_kwargs: Path("cleaned.parquet"))
    monkeypatch.setattr(pbp_pipeline, "build_from_cleaned", lambda *_args, **_kwargs: Path("built"))
    monkeypatch.setattr(pbp_pipeline, "assert_pbp_ready", lambda *_args, **_kwargs: None)

    with pytest.raises(RuntimeError, match="0022600999"):
        pbp_pipeline.run_pbp_waves("2026-27", fetch=True, root=Path("/tmp"))
