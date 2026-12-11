"""Live scrapes write a player quote only when it is new or repriced."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.odds.quote_tracker import QuoteChangeTracker

_WHEN = datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc)
_LATER = _WHEN + timedelta(minutes=15)


def _prizepicks(line: float, odds_type: str, when: datetime) -> dict:
    return {
        "league": "nba",
        "player_name": "Ja Morant",
        "stat_type": "Points",
        "line_score": line,
        "odds_type": odds_type,
        "scraped_at": when,
    }


def _quote(price: int, when: datetime, line: float = 24.5) -> dict:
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
        "extra": {},
        "scraped_at": when,
    }


def test_state_round_trips_through_a_file(tmp_path: Path) -> None:
    path = tmp_path / "nba_prophetx.json"
    first = QuoteChangeTracker()
    first.keep_changed(pd.DataFrame([_quote(-110, _WHEN), _quote(150, _WHEN, line=29.5)]))
    first.save(path)

    second = QuoteChangeTracker.load(path)
    kept = second.keep_changed(
        pd.DataFrame([_quote(-110, _LATER), _quote(160, _LATER, line=29.5)])
    )
    assert list(kept["line"]) == [29.5]


def test_missing_or_corrupt_state_writes_everything(tmp_path: Path) -> None:
    assert len(QuoteChangeTracker.load(tmp_path / "absent.json").keep_changed(
        pd.DataFrame([_quote(-110, _WHEN)])
    )) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert len(QuoteChangeTracker.load(bad).keep_changed(pd.DataFrame([_quote(-110, _WHEN)]))) == 1


def test_save_drops_quotes_from_earlier_eastern_days(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    tracker = QuoteChangeTracker()
    tracker.keep_changed(pd.DataFrame([_quote(-110, _WHEN - timedelta(days=2))]))
    tracker.keep_changed(pd.DataFrame([_quote(-110, _WHEN)]))
    tracker.save(path, keep_from=_WHEN)
    assert len(QuoteChangeTracker.load(path)) == 1


@pytest.fixture
def state_dir(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("ODDS_QUOTE_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("ODDS_SKIP_CHANGE_FILTER", raising=False)
    return tmp_path


def _capture(monkeypatch) -> list[int]:
    sent: list[int] = []
    monkeypatch.setattr(
        "src.odds.load_snapshots.upsert_df", lambda table, df, **kw: sent.append(len(df))
    )
    return sent


def test_second_scrape_writes_only_the_moved_line(state_dir: Path, monkeypatch) -> None:
    from src.odds.load_snapshots import _write_unified

    sent = _capture(monkeypatch)
    first = pd.DataFrame([_prizepicks(19.5, "standard", _WHEN), _prizepicks(24.5, "demon", _WHEN)])
    _write_unified(first, source_table="nba_prizepicks", league="nba", kind="player")
    second = pd.DataFrame([_prizepicks(19.5, "standard", _LATER), _prizepicks(25.5, "demon", _LATER)])
    written = _write_unified(second, source_table="nba_prizepicks", league="nba", kind="player")
    assert sent == [2, 1]
    assert list(written["line"]) == [25.5]
    assert (state_dir / "nba_prizepicks.json").is_file()


def test_failed_upsert_does_not_advance_state(state_dir: Path, monkeypatch) -> None:
    from src.odds.load_snapshots import _write_unified

    def boom(table, df, **kw):
        raise RuntimeError("db down")

    monkeypatch.setattr("src.odds.load_snapshots.upsert_df", boom)
    frame = pd.DataFrame([_prizepicks(19.5, "standard", _WHEN)])
    with pytest.raises(RuntimeError):
        _write_unified(frame, source_table="nba_prizepicks", league="nba", kind="player")

    sent = _capture(monkeypatch)
    _write_unified(
        pd.DataFrame([_prizepicks(19.5, "standard", _LATER)]),
        source_table="nba_prizepicks", league="nba", kind="player",
    )
    assert sent == [1]


def test_skip_flag_writes_every_row(state_dir: Path, monkeypatch) -> None:
    from src.odds.load_snapshots import _write_unified

    monkeypatch.setenv("ODDS_SKIP_CHANGE_FILTER", "1")
    sent = _capture(monkeypatch)
    for when in (_WHEN, _LATER):
        _write_unified(
            pd.DataFrame([_prizepicks(19.5, "standard", when)]),
            source_table="nba_prizepicks", league="nba", kind="player",
        )
    assert sent == [1, 1]
