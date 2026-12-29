"""Data-check helpers keep holdout labels closed and tag leakage correctly."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import (
    DEV_SEASONS,
    HOLDOUT_SEASONS,
    after_game_columns,
    assert_dev_only,
    build_clean_frame,
    column_availability,
    coverage_summary,
    drift_summary,
    filter_cascade,
    integrity_summary,
    label_summary,
    list_silver_files,
    load_regular_season_logs,
    pregame_columns,
    repo_root,
    universe_summary,
)


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season_year": "2023-24",
        "season_type": "Regular Season",
        "player_id": 1,
        "player_name": "Test Player",
        "team_id": 10,
        "team_abbreviation": "BOS",
        "opp_team_id": 20,
        "game_id": "0022300001",
        "game_date": "2023-10-24",
        "matchup": "BOS vs. NYK",
        "minutes": 30.0,
        "min": 30.0,
        "pts": 20,
        "fg3_a": 6,
        "start_position": "G",
        "available_flag": 1,
        "comment": "",
        "pos": "SG",
        "team_pts": 20,
        "opp_pts": 18,
        "team_pace": 99.5,
        "team_fg3_a": 35,
        "wl": "W",
        "plus_minus": 2,
        "usg_pct": 0.25,
        "game_total": 220.5,
        "team_spread": -4.5,
        "player_team_spread": -4.5,
        "fgm_pg": 8.0,
        "fga_pg": 16.0,
        "wnba_fantasy_pts": 30.0,
    }
    base.update(overrides)
    return base


def _team_game_rows(
    *,
    game_id: str,
    season: str,
    date: str,
    home_minutes: float = 30.0,
    away_minutes: float = 30.0,
) -> list[dict[str, object]]:
    rows = []
    for player_id, team_id, opp_id, matchup, minutes, pts in (
        (1, 10, 20, "BOS vs. NYK", home_minutes, 12),
        (2, 10, 20, "BOS vs. NYK", home_minutes, 8),
        (3, 20, 10, "NYK @ BOS", away_minutes, 10),
        (4, 20, 10, "NYK @ BOS", away_minutes, 8),
    ):
        rows.append(
            _row(
                season_year=season,
                game_id=game_id,
                game_date=date,
                player_id=player_id,
                player_name=f"P{player_id}",
                team_id=team_id,
                opp_team_id=opp_id,
                matchup=matchup,
                minutes=minutes,
                min=minutes,
                pts=pts,
                team_pts=20 if team_id == 10 else 18,
                opp_pts=18 if team_id == 10 else 20,
                start_position="G" if player_id in {1, 3} else "",
            )
        )
    return rows


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "01_data_check.ipynb"


def test_repo_root_finds_pyproject() -> None:
    root = repo_root()
    assert (root / "pyproject.toml").is_file()


def test_notebook_setup_imports_when_cwd_is_the_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.data import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.data")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_list_silver_files_reports_real_player_logs_and_no_team_files() -> None:
    files = list_silver_files(repo_root())
    seasons = {item["season"] for item in files}
    assert set(DEV_SEASONS).issubset(seasons)
    assert set(HOLDOUT_SEASONS).issubset(seasons)
    assert all(item["path"].name == "player_gamelogs.parquet" for item in files)
    assert all(item["path"].is_file() for item in files)
    team_files = [
        path
        for path in (repo_root() / "data/silver/nba").rglob("*")
        if path.is_file() and "team" in path.name.lower()
    ]
    assert team_files == []


def test_load_regular_season_logs_reads_listed_files() -> None:
    frame = load_regular_season_logs(repo_root(), seasons=("2018-19",))
    assert len(frame) > 0
    assert set(frame["season_year"].unique()) == {"2018-19"}
    assert "pts" in frame.columns
    assert "team_pts" in frame.columns
    assert "team_pace" in frame.columns


def test_assert_dev_only_rejects_holdout_rows() -> None:
    holdout = _frame([_row(season_year="2025-26")])
    with pytest.raises(ValueError, match="holdout"):
        assert_dev_only(holdout)


def test_label_summary_refuses_holdout() -> None:
    mixed = _frame(
        [
            _row(season_year="2024-25", game_id="0022400001"),
            _row(season_year="2025-26", game_id="0022500001"),
        ]
    )
    with pytest.raises(ValueError, match="holdout"):
        label_summary(mixed)


def test_drift_summary_refuses_holdout() -> None:
    holdout = _frame([_row(season_year="2026-27")])
    with pytest.raises(ValueError, match="holdout"):
        drift_summary(holdout)


def test_pregame_and_after_game_tags_cover_real_columns() -> None:
    frame = load_regular_season_logs(repo_root(), seasons=("2024-25",))
    tags = column_availability(frame.columns)
    assert set(tags["column"]) == set(frame.columns)
    assert tags["availability"].isin(
        ["known_before_tip", "known_after_game", "label", "drop"]
    ).all()
    assert "pts" in set(tags.loc[tags["availability"] == "label", "column"])
    assert "minutes" in set(after_game_columns(frame.columns))
    assert "game_date" in set(pregame_columns(frame.columns))
    assert "game_total" in set(pregame_columns(frame.columns))
    assert "start_position" in set(after_game_columns(frame.columns))
    leaked = set(after_game_columns(frame.columns)) & set(pregame_columns(frame.columns))
    assert leaked == set()


def test_universe_keeps_available_flag_two_and_counts_zero_minutes() -> None:
    rows = _team_game_rows(
        game_id="0022300001",
        season="2023-24",
        date="2023-10-24",
    )
    rows[0]["available_flag"] = 2
    rows[1]["minutes"] = 0.0
    rows[1]["min"] = 0.0
    rows[1]["pts"] = 0
    frame = _frame(rows)
    summary = universe_summary(frame)
    assert summary["rows"] == 4
    assert summary["available_flag_not_one"] == 1
    assert summary["zero_minute_rows"] == 1
    assert summary["dnp_comment_rows"] == 0
    cascade = filter_cascade(frame, minute_cuts=(5.0, 10.0))
    assert list(cascade["filter"])[:2] == ["raw", "minutes > 0"]
    assert int(cascade.loc[cascade["filter"] == "minutes > 0", "rows_removed"].iloc[0]) == 1


def test_integrity_detects_duplicate_and_point_mismatch() -> None:
    rows = _team_game_rows(
        game_id="0022300001",
        season="2023-24",
        date="2023-10-24",
        home_minutes=120.0,
        away_minutes=120.0,
    )
    clean = integrity_summary(_frame(rows))
    assert clean["duplicate_player_games"] == 0
    assert clean["player_points_mismatch_team_games"] == 0
    assert clean["team_minutes_outside_one_minute"] == 0

    broken = rows + [rows[0].copy()]
    broken[2]["pts"] = 99
    bad = integrity_summary(_frame(broken))
    assert bad["duplicate_player_games"] == 1
    assert bad["player_points_mismatch_team_games"] >= 1


def test_coverage_counts_prior_games_inside_the_loaded_history() -> None:
    rows = []
    for i, date in enumerate(pd.date_range("2023-10-24", periods=12, freq="2D")):
        rows.extend(
            _team_game_rows(
                game_id=f"002230{i:04d}",
                season="2023-24",
                date=str(date.date()),
            )
        )
    frame = _frame(rows)
    summary = coverage_summary(frame, min_prior_games=10)
    player_one = summary["player_games"]
    assert player_one.loc[player_one["player_id"] == 1, "games"].iloc[0] == 12
    last = frame.sort_values(["player_id", "game_date"]).groupby("player_id").tail(1)
    # After 11 earlier listed games, the 12th row has 11 prior games.
    covered = coverage_summary(frame, min_prior_games=10)
    assert covered["rows_with_min_prior"] == 8
    assert last["player_id"].nunique() == 4
    assert covered["median_games_per_player"] == 12


def test_build_clean_frame_drops_zero_minutes_and_junk_keeps_holdout_flag() -> None:
    rows = _team_game_rows(
        game_id="0022300001",
        season="2023-24",
        date="2023-10-24",
    )
    rows.extend(
        _team_game_rows(
            game_id="0022500001",
            season="2025-26",
            date="2025-10-21",
        )
    )
    rows[1]["minutes"] = 0.0
    rows[1]["min"] = 0.0
    rows[1]["pts"] = 0
    clean = build_clean_frame(_frame(rows))
    assert (clean["minutes"] > 0).all()
    assert "wnba_fantasy_pts" not in clean.columns
    assert "fgm_pg" not in clean.columns
    assert "is_holdout" in clean.columns
    assert clean.loc[clean["season_year"] == "2025-26", "is_holdout"].all()
    assert not clean.loc[clean["season_year"] == "2023-24", "is_holdout"].any()
    assert clean.duplicated(["game_id", "player_id"]).sum() == 0
    assert "pts_per_min" in clean.columns


def test_label_summary_reports_points_and_rate() -> None:
    rows = _team_game_rows(
        game_id="0022300001",
        season="2023-24",
        date="2023-10-24",
    )
    summary = label_summary(_frame(rows))
    season = summary["by_season"].loc[summary["by_season"]["season_year"] == "2023-24"]
    assert float(season["pts_mean"].iloc[0]) == 9.5
    assert "ppm_mean" in season.columns
