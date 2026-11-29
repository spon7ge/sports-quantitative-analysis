"""Write NBA prop, team, and RotoWire closing files for one Pacific date.

Run from anywhere:

    .venv/bin/python scripts/write_nba_closing_lines.py 2026-11-23

The date is the Pacific slate date already used in the closing filenames.
Books with no snapshots are reported and the rest still write. The process
exits 1 when any book is missing snapshots.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"could not find repo root from {here}")


REPO = _repo_root()
_LINE_MOVEMENT = REPO / "notebooks" / "nba" / "line_movement_analysis" / "src"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(_LINE_MOVEMENT) not in sys.path:
    sys.path.insert(0, str(_LINE_MOVEMENT))

from line_movement.closing import (  # noqa: E402
    write_closing_files,
    write_team_closing_files,
)
from src.scrapers.nba.nba_rotowire_lineup import (  # noqa: E402
    write_lineup_closing_files,
)

PROP_BOOKS = (
    "prizepicks",
    "underdog",
    "fanduel",
    "draftkings",
    "novig",
    "prophetx",
    "pinnacle",
)
TEAM_BOOKS = ("fanduel", "draftkings", "novig", "prophetx", "pinnacle")
FOLDERS = {**{book: book for book in PROP_BOOKS}, "underdog": "underdogs"}


def parse_slate_date(text: str) -> date:
    """Pacific slate date as YYYY-MM-DD."""
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{text} is not a date in YYYY-MM-DD form") from exc


def write_slate(props: Path, slate: date) -> int:
    """Write closing files for ``slate``. Returns 1 when a book has no snapshots."""
    failed = False
    for book in PROP_BOOKS:
        folder = props / FOLDERS[book] / "nba"
        try:
            written = write_closing_files(
                folder, folder / "closing", book=book, on=slate
            )
        except FileNotFoundError as exc:
            print(f"{book} props: {exc}", file=sys.stderr)
            failed = True
            continue
        _report(book, "props", written, slate)

    for book in TEAM_BOOKS:
        folder = props / book / "nba"
        try:
            written = write_team_closing_files(
                folder, folder / "team_closing_lines", book=book, on=slate
            )
        except FileNotFoundError as exc:
            print(f"{book} teams: {exc}", file=sys.stderr)
            failed = True
            continue
        _report(book, "teams", written, slate)

    lineups = props / "rotowire_nba_lineup"
    try:
        written = write_lineup_closing_files(lineups, lineups / "closing", on=slate)
    except FileNotFoundError as exc:
        print(f"rotowire: {exc}", file=sys.stderr)
        failed = True
    else:
        _report("rotowire", "lineups", written, slate)
    return 1 if failed else 0


def _report(book: str, kind: str, written: list[Path], slate: date) -> None:
    names = [path.name for path in written]
    if not names:
        names = [f"(no close for {slate.isoformat()})"]
    print(book, kind, *names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Write NBA prop, team, and RotoWire closing files for one Pacific date."
        )
    )
    parser.add_argument(
        "date",
        type=parse_slate_date,
        help="Pacific slate date as YYYY-MM-DD",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO,
        help="Repository root. Defaults to this repo.",
    )
    args = parser.parse_args(argv)
    return write_slate(args.root / "data" / "props", args.date)


if __name__ == "__main__":
    sys.exit(main())
