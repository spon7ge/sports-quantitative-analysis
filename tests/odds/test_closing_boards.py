"""Each game a player is listed for gets its own close."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.odds.closing_lines import ListedLine, Snapshot, closing_boards

FIRST = datetime(2026, 12, 2, 0, 30, tzinfo=UTC)


def _line(start: datetime | None, score: float) -> ListedLine:
    return ListedLine(
        player="Player One",
        stat_type="points",
        line_score=score,
        odds_type=None,
        updated_at=None,
        league=None,
        side="over",
        american_price=-110,
        starts_at=start,
    )


def _snap(at: datetime, *lines: ListedLine) -> Snapshot:
    return Snapshot(fetched_at=at, lines=lines)


def _closes(snaps: list[Snapshot]) -> list[tuple[datetime, float]]:
    boards = closing_boards(snaps)
    return sorted(
        (row.closing_fetched_at, row.lines[0].line_score)
        for rows in boards.by_date.values()
        for row in rows
    )


def test_each_game_has_its_own_close():
    snaps = []
    for number in range(3):
        start = FIRST + timedelta(days=number)
        snaps += [
            _snap(start - timedelta(minutes=30), _line(start, 10.5 + number)),
            _snap(start - timedelta(minutes=15), _line(start, 20.5 + number)),
            _snap(start + timedelta(minutes=15), _line(start, 30.5 + number)),
        ]
    assert _closes(snaps) == [
        (FIRST + timedelta(days=n, minutes=-15), 20.5 + n) for n in range(3)
    ]


def test_revised_start_is_one_game():
    later = FIRST + timedelta(minutes=30)
    snaps = [
        _snap(FIRST - timedelta(minutes=30), _line(FIRST, 10.5)),
        _snap(FIRST + timedelta(minutes=15), _line(later, 11.5)),
    ]
    assert _closes(snaps) == [(FIRST + timedelta(minutes=15), 11.5)]


def test_next_game_listed_early_keeps_a_separate_close():
    following = FIRST + timedelta(days=1)
    snaps = [
        _snap(FIRST - timedelta(minutes=15), _line(FIRST, 10.5), _line(following, 20.5)),
        _snap(FIRST + timedelta(minutes=15), _line(following, 21.5)),
        _snap(following - timedelta(minutes=15), _line(following, 22.5)),
    ]
    assert _closes(snaps) == [
        (FIRST - timedelta(minutes=15), 10.5),
        (following - timedelta(minutes=15), 22.5),
    ]
