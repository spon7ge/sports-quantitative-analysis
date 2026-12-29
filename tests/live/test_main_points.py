from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.live.main_points import load_main_points_markets


def _write_close(path: Path, players: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"date": "2026-10-24", "players": players}))


def test_main_line_keeps_the_balanced_rung_and_prizepicks_price(tmp_path: Path) -> None:
    _write_close(
        tmp_path / "novig" / "novig_nba_closing_2026-10-24.json",
        [
            {
                "player": "Player 1",
                "lines": [
                    {
                        "stat_type": "points",
                        "line_score": 25.5,
                        "side": "over",
                        "american_price": -300,
                    },
                    {
                        "stat_type": "points",
                        "line_score": 25.5,
                        "side": "under",
                        "american_price": 240,
                    },
                    {
                        "stat_type": "points",
                        "line_score": 20.5,
                        "side": "over",
                        "american_price": -110,
                    },
                    {
                        "stat_type": "points",
                        "line_score": 20.5,
                        "side": "under",
                        "american_price": -110,
                    },
                    {
                        "stat_type": "assists",
                        "line_score": 5.5,
                        "side": "over",
                        "american_price": -120,
                    },
                ],
            }
        ],
    )
    _write_close(
        tmp_path / "prizepicks" / "prizepicks_nba_closing_2026-10-24.json",
        [
            {
                "player": "Player 1",
                "lines": [
                    {
                        "stat_type": "Points",
                        "line_score": 16.5,
                        "odds_type": "standard",
                    },
                    {"stat_type": "Points", "line_score": 20.5, "odds_type": "demon"},
                ],
            }
        ],
    )

    markets, audit = load_main_points_markets(
        {
            "novig": tmp_path / "novig",
            "prizepicks": tmp_path / "prizepicks",
        }
    )

    novig = markets.loc[markets["book"].eq("novig")].iloc[0]
    prizepicks = markets.loc[markets["book"].eq("prizepicks")].iloc[0]
    assert novig["line"] == pytest.approx(20.5)
    assert prizepicks["line"] == pytest.approx(16.5)
    assert prizepicks["over_american"] == -119
    assert prizepicks["under_american"] == -119
    assert audit["markets"] == 2
    assert audit["one_sided_left_out"] == 0


def test_one_sided_and_duplicate_standard_lines_are_left_out(tmp_path: Path) -> None:
    _write_close(
        tmp_path / "novig" / "novig_nba_closing_2026-10-24.json",
        [
            {
                "player": "Player 1",
                "lines": [
                    {
                        "stat_type": "points",
                        "line_score": 10.5,
                        "side": "over",
                        "american_price": -110,
                    },
                ],
            }
        ],
    )
    _write_close(
        tmp_path / "prizepicks" / "prizepicks_nba_closing_2026-10-24.json",
        [
            {
                "player": "Player 2",
                "lines": [
                    {
                        "stat_type": "Points",
                        "line_score": 10.5,
                        "odds_type": "standard",
                    },
                    {
                        "stat_type": "Points",
                        "line_score": 12.5,
                        "odds_type": "standard",
                    },
                ],
            }
        ],
    )

    markets, audit = load_main_points_markets(
        {
            "novig": tmp_path / "novig",
            "prizepicks": tmp_path / "prizepicks",
        }
    )

    assert markets.empty
    assert audit["one_sided_left_out"] == 1
    assert audit["duplicate_standard_left_out"] == 1
    assert audit["markets"] == 0
