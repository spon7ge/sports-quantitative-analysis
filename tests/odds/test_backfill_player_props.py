"""NBA JSON backfill reads player props only, never team lines."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.odds.backfill_player_props import (
    BOOKS,
    QuoteChangeTracker,
    is_already_loaded,
    over_size_budget,
    props_snapshot_files,
    read_props_snapshot,
    shape_snapshot,
)

_WHEN = datetime(2026, 12, 6, 0, 0, 2, tzinfo=timezone.utc)


def _write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def test_split_books_select_props_files_and_skip_team_and_closing(tmp_path: Path) -> None:
    nba = tmp_path / "novig" / "nba"
    props = _write(nba / "novig_nba_2026-12-01_143002_props.json", {})
    _write(nba / "novig_nba_2026-12-01_143002_team.json", {})
    _write(nba / "closing" / "novig_nba_closing_2026-12-01_props.json", {})
    _write(nba / "team_closing_lines" / "x_props.json", {})
    assert props_snapshot_files(tmp_path, "novig") == [props]


def test_single_file_books_skip_closing_dirs(tmp_path: Path) -> None:
    nba = tmp_path / "draftkings" / "nba"
    snap = _write(nba / "draftkings_nba_2026-12-05_160002.json", {})
    _write(nba / "closing" / "draftkings_nba_closing_2026-12-05.json", {})
    assert props_snapshot_files(tmp_path, "draftkings") == [snap]


def test_underdog_folder_is_plural(tmp_path: Path) -> None:
    snap = _write(tmp_path / "underdogs" / "nba" / "underdog_nba_2026-12-05_030000.json", {})
    assert props_snapshot_files(tmp_path, "underdog") == [snap]


def test_draftkings_reads_picks_and_ignores_game_lines(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "dk.json",
        {
            "fetched_at": "2026-12-06T00:00:02Z",
            "picks": [
                {
                    "full_name": "Luka Doncic",
                    "stat_name": "points",
                    "stat_value": 19.5,
                    "choice": "over",
                    "american_price": -1880,
                }
            ],
            "game_lines": [
                {"market": "moneyline", "side": "BOS Celtics", "line": None, "american": -205}
            ],
        },
    )
    when, items = read_props_snapshot(path, "draftkings")
    assert when == _WHEN
    assert len(items) == 1
    shaped = shape_snapshot("draftkings", items, scraped_at=when)
    assert len(shaped) == 1
    row = shaped.iloc[0]
    assert row["sportsbook"] == "draftkings"
    assert row["league"] == "nba"
    assert row["player"] == "Luka Doncic"
    assert row["market"] == "player_points"
    assert row["scraped_at"] == _WHEN


def test_split_book_rejects_a_team_snapshot_body(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "p_props.json",
        {"fetched_at": "2026-12-03T19:45:00-08:00", "snapshot_kind": "team", "games": []},
    )
    with pytest.raises(ValueError, match="team"):
        read_props_snapshot(path, "pinnacle")


def test_offset_fetched_at_is_kept_timezone_aware(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "n_props.json",
        {"fetched_at": "2026-11-11T19:00:00-08:00", "snapshot_kind": "props", "games": []},
    )
    when, items = read_props_snapshot(path, "novig")
    assert when == datetime(2026, 11, 12, 3, 0, tzinfo=timezone.utc)
    assert items == []


def test_missing_fetched_at_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "u.json", {"picks": []})
    with pytest.raises(ValueError, match="fetched_at"):
        read_props_snapshot(path, "underdog")


def test_prizepicks_keeps_odds_type() -> None:
    shaped = shape_snapshot(
        "prizepicks",
        [
            {"player": "Ivica Zubac", "stat_type": "Rebounds", "line_score": 9.5, "odds_type": "demon"},
            {"player": "Ivica Zubac", "stat_type": "Rebounds", "line_score": 8.5, "odds_type": "standard"},
        ],
        scraped_at=_WHEN,
    )
    assert sorted(shaped["odds_type"]) == ["demon", "standard"]
    assert set(shaped["sportsbook"]) == {"prizepicks"}


def test_already_loaded_matches_within_tolerance_only() -> None:
    loaded = [_WHEN + timedelta(seconds=40)]
    assert is_already_loaded(_WHEN, loaded, tolerance=timedelta(minutes=5))
    assert not is_already_loaded(
        _WHEN + timedelta(minutes=15), loaded, tolerance=timedelta(minutes=5)
    )
    assert not is_already_loaded(_WHEN, [], tolerance=timedelta(minutes=5))


def test_size_guard_trips_only_past_the_budget() -> None:
    assert not over_size_budget(9 * 1024**3, max_gb=10)
    assert over_size_budget(10 * 1024**3 + 1, max_gb=10)
    assert not over_size_budget(50 * 1024**3, max_gb=None)


def _quote(line: float, price: int, when: datetime, **extra) -> dict:
    return {
        "league": "nba",
        "sportsbook": "prophetx",
        "source_game_id": "1",
        "player": "Devin Booker",
        "market": "points",
        "odds_type": None,
        "side": "over",
        "line": line,
        "american_price": price,
        "extra": extra,
        "scraped_at": when,
    }


def test_tracker_keeps_new_and_repriced_quotes_only() -> None:
    tracker = QuoteChangeTracker()
    first = pd.DataFrame([_quote(24.5, -110, _WHEN), _quote(29.5, 150, _WHEN)])
    assert len(tracker.keep_changed(first)) == 2

    later = _WHEN + timedelta(minutes=15)
    second = pd.DataFrame(
        [
            _quote(24.5, -110, later),
            _quote(29.5, 160, later),
            _quote(19.5, -300, later),
        ]
    )
    kept = tracker.keep_changed(second)
    assert sorted(kept["line"]) == [19.5, 29.5]


def test_tracker_ignores_exchange_stake_but_not_underdog_payout() -> None:
    tracker = QuoteChangeTracker()
    tracker.keep_changed(pd.DataFrame([_quote(24.5, -110, _WHEN, stake=250, payout_multiplier=1.5)]))
    later = _WHEN + timedelta(minutes=15)
    assert tracker.keep_changed(
        pd.DataFrame([_quote(24.5, -110, later, stake=10, payout_multiplier=1.5)])
    ).empty
    assert len(
        tracker.keep_changed(pd.DataFrame([_quote(24.5, -110, later, payout_multiplier=1.8)]))
    ) == 1


def test_tracker_writes_each_quote_once_per_eastern_day() -> None:
    tracker = QuoteChangeTracker()
    tracker.keep_changed(pd.DataFrame([_quote(24.5, -110, _WHEN)]))
    next_day = _WHEN + timedelta(days=1)
    assert len(tracker.keep_changed(pd.DataFrame([_quote(24.5, -110, next_day)]))) == 1


def test_tracker_observe_seeds_without_returning_rows() -> None:
    tracker = QuoteChangeTracker()
    tracker.observe(pd.DataFrame([_quote(24.5, -110, _WHEN)]))
    later = _WHEN + timedelta(minutes=15)
    assert tracker.keep_changed(pd.DataFrame([_quote(24.5, -110, later)])).empty


def test_every_nba_props_book_is_covered() -> None:
    assert set(BOOKS) == {
        "draftkings",
        "fanduel",
        "novig",
        "pinnacle",
        "prizepicks",
        "prophetx",
        "underdog",
    }
