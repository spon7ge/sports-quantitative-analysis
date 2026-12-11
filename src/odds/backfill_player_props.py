"""Backfill odds.player_props from saved NBA scraper JSON under data/props/.

Reads player props only. Novig, Pinnacle and ProphetX write props and team
lines to separate ``*_props.json`` / ``*_team.json`` files; DraftKings and
FanDuel keep team lines in a ``game_lines`` list beside ``picks`` in the same
file. ``closing/`` and ``team_closing_lines/`` subfolders are not read.

    python -m src.odds.backfill_player_props --dry-run
    python -m src.odds.backfill_player_props --books novig prophetx
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from src.odds.load_snapshots import (
    _NOVIG_PROPS_CONFLICT_COLS,
    _PARLAY_BOOK_CONFLICT_COLS,
    _PRIZEPICKS_CONFLICT_COLS,
    _PROPHETX_PROPS_CONFLICT_COLS,
    _SHARP_BOOK_CONFLICT_COLS,
    _UNDERDOG_CONFLICT_COLS,
    _coerce_float_columns,
    _dedupe_conflict_rows,
)
from src.odds.snapshot_rows import (
    draftkings_picks_to_rows,
    fanduel_picks_to_rows,
    novig_props_to_rows,
    prizepicks_projections_to_rows,
    prophetx_props_to_rows,
    selenium_pinnacle_props_to_rows,
    underdog_picks_to_rows,
)
from src.odds.quote_tracker import QuoteChangeTracker
from src.odds.unified import PLAYER_CONFLICT, PLAYER_PROPS, to_player_props
from src.scrapers.mlb.paths import repo_root

logger = logging.getLogger(__name__)

LEAGUE = "nba"
DEFAULT_TOLERANCE = timedelta(minutes=5)
DEFAULT_BATCH_ROWS = 50_000


@dataclass(frozen=True)
class BookSpec:
    folder: str
    items_key: str
    split_files: bool
    to_rows: Callable[..., list[dict]]
    float_cols: tuple[str, ...]
    conflict_cols: list[str]
    source_table: str


BOOKS: dict[str, BookSpec] = {
    "draftkings": BookSpec(
        "draftkings", "picks", False, draftkings_picks_to_rows,
        ("line_score",), _SHARP_BOOK_CONFLICT_COLS, "nba_draftkings",
    ),
    "fanduel": BookSpec(
        "fanduel", "picks", False, fanduel_picks_to_rows,
        ("line_score",), _SHARP_BOOK_CONFLICT_COLS, "nba_fanduel",
    ),
    "novig": BookSpec(
        "novig", "games", True, novig_props_to_rows,
        ("line_score", "stake"), _NOVIG_PROPS_CONFLICT_COLS, "nba_novig",
    ),
    "pinnacle": BookSpec(
        "pinnacle", "games", True, selenium_pinnacle_props_to_rows,
        ("line_score",), _PARLAY_BOOK_CONFLICT_COLS, "nba_pinnacle",
    ),
    "prizepicks": BookSpec(
        "prizepicks", "projections", False, prizepicks_projections_to_rows,
        ("line_score",), _PRIZEPICKS_CONFLICT_COLS, "nba_prizepicks",
    ),
    "prophetx": BookSpec(
        "prophetx", "games", True, prophetx_props_to_rows,
        ("line_score", "stake"), _PROPHETX_PROPS_CONFLICT_COLS, "nba_prophetx",
    ),
    "underdog": BookSpec(
        "underdogs", "picks", False, underdog_picks_to_rows,
        ("line_score", "payout_multiplier"), _UNDERDOG_CONFLICT_COLS, "nba_underdogs",
    ),
}


def props_snapshot_files(props_root: Path, book: str) -> list[Path]:
    spec = BOOKS[book]
    folder = props_root / spec.folder / LEAGUE
    from src.scrapers.snapshot_io import snapshot_paths

    pattern = "*_props.json" if spec.split_files else "*.json"
    return snapshot_paths(folder, pattern)


def read_props_snapshot(path: Path, book: str) -> tuple[datetime, list[dict]]:
    spec = BOOKS[book]
    from src.scrapers.snapshot_io import read_snapshot

    payload = read_snapshot(path)
    kind = payload.get("snapshot_kind")
    if spec.split_files and kind != "props":
        raise ValueError(f"{path.name} is a {kind!r} snapshot, not props")
    items = payload.get(spec.items_key)
    if not isinstance(items, list):
        raise ValueError(f"{path.name} has no {spec.items_key!r} list")
    return _fetched_at(payload.get("fetched_at"), source=path.name), items


def shape_snapshot(book: str, items: list[dict], *, scraped_at: datetime) -> pd.DataFrame:
    """Same reshaping the live scraper loaders apply before upserting."""
    spec = BOOKS[book]
    rows = spec.to_rows(items, league=LEAGUE, scraped_at=scraped_at)
    if not rows:
        return to_player_props(pd.DataFrame(), source_table=spec.source_table)
    df = _coerce_float_columns(pd.DataFrame(rows), list(spec.float_cols))
    df = _dedupe_conflict_rows(df, spec.conflict_cols)
    return to_player_props(df, source_table=spec.source_table)


def is_already_loaded(
    fetched_at: datetime, loaded: list[datetime], *, tolerance: timedelta
) -> bool:
    """Live scrapers stamp scraped_at with their own clock, seconds off fetched_at."""
    return any(abs(fetched_at - when) <= tolerance for when in loaded)


class SizeBudgetExceeded(RuntimeError):
    pass


def over_size_budget(size_bytes: int, *, max_gb: float | None) -> bool:
    return max_gb is not None and size_bytes > max_gb * 1024**3


def _fetched_at(raw: Any, *, source: str) -> datetime:
    if not raw:
        raise ValueError(f"{source} is missing fetched_at")
    try:
        when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{source} has an unparseable fetched_at: {raw!r}") from exc
    if when.tzinfo is None:
        raise ValueError(f"{source} fetched_at must be timezone-aware")
    return when


def _loaded_snapshots(book: str) -> list[datetime]:
    from src.utils.db import get_engine

    sql = text(
        f"SELECT DISTINCT scraped_at FROM odds.{PLAYER_PROPS} "
        "WHERE league = :league AND sportsbook = :book"
    )
    with get_engine().connect() as conn:
        return [r[0] for r in conn.execute(sql, {"league": LEAGUE, "book": book})]


def _database_bytes() -> int:
    from src.utils.db import get_engine

    with get_engine().connect() as conn:
        return int(conn.execute(text("SELECT pg_database_size(current_database())")).scalar_one())


def _upsert(frames: list[pd.DataFrame], *, max_db_gb: float | None) -> int:
    from src.utils.db import upsert_df

    # Supabase grows the disk at most once per 6 hours; past that it goes read-only.
    size = _database_bytes() if max_db_gb is not None else 0
    if over_size_budget(size, max_gb=max_db_gb):
        raise SizeBudgetExceeded(
            f"database is {size / 1024**3:.2f} GB, over the {max_db_gb} GB budget"
        )
    batch = pd.concat(frames, ignore_index=True)
    upsert_df(
        PLAYER_PROPS,
        batch,
        schema="odds",
        conflict_cols=list(PLAYER_CONFLICT),
        lineage_col="fetched_at",
    )
    return len(batch)


def backfill_book(
    book: str,
    *,
    props_root: Path,
    tolerance: timedelta,
    batch_rows: int,
    dry_run: bool,
    max_db_gb: float | None = None,
    changes_only: bool = False,
    pause_s: float = 0.0,
) -> dict[str, int]:
    stats = {
        "files": 0, "skipped_loaded": 0, "unreadable": 0, "empty": 0,
        "loaded_files": 0, "rows": 0, "rows_unchanged": 0,
    }
    loaded = _loaded_snapshots(book)
    tracker = QuoteChangeTracker() if changes_only else None
    pending: list[pd.DataFrame] = []
    pending_rows = 0
    snapshots: list[tuple[datetime, Path]] = []
    for path in props_snapshot_files(props_root, book):
        stats["files"] += 1
        try:
            when, _ = read_props_snapshot(path, book)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("skip %s: %s", path.name, exc)
            stats["unreadable"] += 1
            continue
        snapshots.append((when, path))
    # Some file names carry local -07:00/-08:00 stamps, so order by the parsed instant.
    snapshots.sort(key=lambda s: s[0])
    for when, path in snapshots:
        _, items = read_props_snapshot(path, book)
        if is_already_loaded(when, loaded, tolerance=tolerance):
            stats["skipped_loaded"] += 1
            if tracker is not None:
                tracker.observe(shape_snapshot(book, items, scraped_at=when))
            continue
        shaped = shape_snapshot(book, items, scraped_at=when)
        if tracker is not None:
            before = len(shaped)
            shaped = tracker.keep_changed(shaped)
            stats["rows_unchanged"] += before - len(shaped)
        if shaped.empty:
            stats["empty"] += 1
            continue
        stats["loaded_files"] += 1
        stats["rows"] += len(shaped)
        if dry_run:
            continue
        pending.append(shaped)
        pending_rows += len(shaped)
        if pending_rows >= batch_rows:
            _upsert(pending, max_db_gb=max_db_gb)
            logger.info("%s upserted %s rows (through %s)", book, pending_rows, path.name)
            pending, pending_rows = [], 0
            if pause_s:
                time.sleep(pause_s)
    if pending and not dry_run:
        _upsert(pending, max_db_gb=max_db_gb)
        logger.info("%s upserted %s rows", book, pending_rows)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--books", nargs="+", choices=sorted(BOOKS), default=sorted(BOOKS))
    parser.add_argument("--props-root", type=Path, default=repo_root() / "data" / "props")
    parser.add_argument(
        "--tolerance-minutes",
        type=float,
        default=DEFAULT_TOLERANCE.total_seconds() / 60,
        help="Skip a file whose fetched_at is this close to a scraped_at already in the table.",
    )
    parser.add_argument("--batch-rows", type=int, default=DEFAULT_BATCH_ROWS)
    parser.add_argument(
        "--pause-s",
        type=float,
        default=0.0,
        help="Sleep between batches so WAL can be archived before the disk fills.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Count rows without writing.")
    parser.add_argument(
        "--changes-only",
        action="store_true",
        help="Write a quote only when new, repriced, or first seen that ET day.",
    )
    parser.add_argument(
        "--max-db-gb",
        type=float,
        default=10.0,
        help="Stop before a batch once pg_database_size exceeds this. 0 disables.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tolerance = timedelta(minutes=args.tolerance_minutes)
    max_db_gb = args.max_db_gb or None
    for book in args.books:
        try:
            stats = backfill_book(
                book,
                props_root=args.props_root,
                tolerance=tolerance,
                batch_rows=args.batch_rows,
                dry_run=args.dry_run,
                max_db_gb=max_db_gb,
                changes_only=args.changes_only,
                pause_s=args.pause_s,
            )
        except SizeBudgetExceeded as exc:
            logger.error("stopped during %s: %s", book, exc)
            return 1
        print(f"{book}: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
