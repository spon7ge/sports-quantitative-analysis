"""Daily NBA scrape window: two hours before the first tip, then the next day."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from src.scrapers.run_nba_slate import (
    ScoreboardError,
    Scrape,
    Slate,
    SlateGame,
    Sleep,
    fetch_slate,
    games_from_scoreboard,
    plan,
    run_slate_loop,
    slate_over,
    window_start,
)

TIP = datetime(2026, 12, 6, 0, 30, tzinfo=UTC)  # 4:30pm Pacific on Dec 5
LATE_TIP = datetime(2026, 12, 6, 3, 0, tzinfo=UTC)  # 7:00pm Pacific on Dec 5
NEXT_TIP = datetime(2026, 12, 7, 0, 0, tzinfo=UTC)  # 4:00pm Pacific on Dec 6
LEAD = timedelta(hours=2)
CAP = timedelta(hours=4)
RECHECK = timedelta(minutes=30)


def _slate(day: date, *games: SlateGame) -> Slate:
    return Slate(day, games)


def _event(game_id: str, when: str, *, completed: bool, state: str) -> dict:
    return {
        "id": game_id,
        "date": when,
        "status": {"type": {"state": state, "completed": completed}},
    }


def test_scoreboard_keeps_games_on_the_pacific_slate() -> None:
    payload = {
        "events": [
            _event("early", "2026-12-06T00:30Z", completed=True, state="post"),
            _event("next-day", "2026-12-06T08:30Z", completed=False, state="pre"),
            {"id": "blank", "date": "", "status": {}},
        ]
    }
    games = games_from_scoreboard(payload, date(2026, 12, 5))
    assert games == (SlateGame("early", TIP, True),)


def test_scoreboard_rejects_a_payload_that_is_not_a_game_list() -> None:
    with pytest.raises(ScoreboardError, match="events"):
        games_from_scoreboard({"events": {}}, date(2026, 12, 5))


def test_window_starts_two_hours_before_the_earliest_tip() -> None:
    slate = _slate(
        date(2026, 12, 5),
        SlateGame("late", LATE_TIP, False),
        SlateGame("early", TIP, False),
    )
    assert window_start(slate, LEAD) == TIP - LEAD


def test_slate_is_over_when_every_game_is_final() -> None:
    slate = _slate(
        date(2026, 12, 5),
        SlateGame("early", TIP, True),
        SlateGame("late", LATE_TIP, True),
    )
    assert slate_over(slate, TIP, CAP) is True


def test_slate_stays_open_until_four_hours_after_the_last_tip() -> None:
    slate = _slate(
        date(2026, 12, 5),
        SlateGame("early", TIP, True),
        SlateGame("late", LATE_TIP, False),
    )
    assert slate_over(slate, LATE_TIP + CAP - timedelta(seconds=1), CAP) is False
    assert slate_over(slate, LATE_TIP + CAP, CAP) is True


def test_plan_waits_to_recheck_before_the_window() -> None:
    today = _slate(date(2026, 12, 5), SlateGame("early", TIP, False))
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)  # 90 minutes before the window
    action = plan(
        now,
        (today,),
        not_before=None,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Sleep(RECHECK.total_seconds(), "before window")


def test_plan_sleeps_until_the_window_when_it_opens_sooner_than_the_recheck() -> None:
    today = _slate(date(2026, 12, 5), SlateGame("early", TIP, False))
    now = datetime(2026, 12, 5, 22, 0, tzinfo=UTC)
    action = plan(
        now,
        (today,),
        not_before=None,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Sleep(30 * 60, "before window")


def test_plan_scrapes_immediately_inside_an_open_window() -> None:
    today = _slate(date(2026, 12, 5), SlateGame("early", TIP, False))
    now = datetime(2026, 12, 5, 23, 0, tzinfo=UTC)
    action = plan(
        now,
        (today,),
        not_before=None,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Scrape()


def test_plan_waits_for_the_next_quarter_hour_after_a_scrape() -> None:
    today = _slate(date(2026, 12, 5), SlateGame("early", TIP, False))
    now = datetime(2026, 12, 5, 23, 2, tzinfo=UTC)
    action = plan(
        now,
        (today,),
        not_before=datetime(2026, 12, 5, 23, 15, tzinfo=UTC),
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Sleep(13 * 60, "next mark")


def test_plan_stops_at_the_cap_instead_of_the_following_mark() -> None:
    today = _slate(date(2026, 12, 5), SlateGame("early", TIP, False))
    now = datetime(2026, 12, 6, 4, 20, tzinfo=UTC)
    action = plan(
        now,
        (today,),
        not_before=datetime(2026, 12, 6, 4, 45, tzinfo=UTC),
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Sleep(10 * 60, "cap")


def test_plan_moves_to_the_next_day_after_the_slate_is_final() -> None:
    today = _slate(date(2026, 12, 5), SlateGame("early", TIP, True))
    tomorrow = _slate(date(2026, 12, 6), SlateGame("next", NEXT_TIP, False))
    now = datetime(2026, 12, 6, 2, 0, tzinfo=UTC)
    action = plan(
        now,
        (today, tomorrow),
        not_before=None,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Sleep(RECHECK.total_seconds(), "before window")


def test_plan_rechecks_when_no_games_are_posted() -> None:
    now = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)
    action = plan(
        now,
        (_slate(date(2026, 12, 5)), _slate(date(2026, 12, 6))),
        not_before=None,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert action == Sleep(RECHECK.total_seconds(), "no games")


class _Response:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self.payload


def test_fetch_slate_merges_the_calendar_day_and_the_next_one() -> None:
    def get(url: str, *, params: dict, timeout: float, headers: dict) -> _Response:
        assert "scoreboard" in url
        assert timeout == 30
        if params["dates"] == "20261205":
            return _Response(
                {
                    "events": [
                        _event(
                            "early", "2026-12-06T00:30Z", completed=False, state="pre"
                        )
                    ]
                }
            )
        assert params["dates"] == "20261206"
        return _Response(
            {
                "events": [
                    _event("early", "2026-12-06T00:30Z", completed=False, state="pre"),
                    _event("next", "2026-12-07T00:00Z", completed=False, state="pre"),
                ]
            }
        )

    slate = fetch_slate(date(2026, 12, 5), get=get)
    assert slate.day == date(2026, 12, 5)
    assert slate.games == (SlateGame("early", TIP, False),)


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.current = start
        self.slept: list[float] = []

    def __call__(self) -> datetime:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.current += timedelta(seconds=seconds)


def test_loop_scrapes_once_inside_the_window_then_waits_for_the_next_day() -> None:
    clock = _Clock(datetime(2026, 12, 5, 22, 0, tzinfo=UTC))
    done = False
    scrapes: list[datetime] = []

    def fetch(day: date) -> Slate:
        if day == date(2026, 12, 5):
            return _slate(day, SlateGame("early", TIP, done))
        if day == date(2026, 12, 6):
            return _slate(day, SlateGame("next", NEXT_TIP, False))
        return _slate(day)

    def run_once() -> int:
        nonlocal done
        scrapes.append(clock.current)
        done = True
        return 0

    code = run_slate_loop(
        fetch=fetch,
        run_once=run_once,
        now=clock,
        sleep=clock.sleep,
        max_steps=3,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert code == 0
    assert scrapes == [datetime(2026, 12, 5, 22, 30, tzinfo=UTC)]
    assert clock.slept == [30 * 60, 30 * 60]


def test_loop_keeps_going_when_a_scrape_raises() -> None:
    clock = _Clock(datetime(2026, 12, 5, 23, 0, tzinfo=UTC))

    def fetch(day: date) -> Slate:
        if day == date(2026, 12, 5):
            return _slate(day, SlateGame("early", TIP, False))
        return _slate(day)

    def run_once() -> int:
        raise RuntimeError("chrome died")

    code = run_slate_loop(
        fetch=fetch,
        run_once=run_once,
        now=clock,
        sleep=clock.sleep,
        max_steps=2,
        lead=LEAD,
        cap=CAP,
        recheck=RECHECK,
    )
    assert code == 0
    assert clock.slept == [15 * 60]


def test_loop_retries_when_the_scoreboard_fails() -> None:
    clock = _Clock(datetime(2026, 12, 5, 23, 0, tzinfo=UTC))

    def fetch(day: date) -> Slate:
        raise ScoreboardError("scoreboard down")

    code = run_slate_loop(
        fetch=fetch,
        run_once=lambda: 0,
        now=clock,
        sleep=clock.sleep,
        max_steps=1,
        recheck=RECHECK,
    )
    assert code == 0
    assert clock.slept == [5 * 60]


def test_keyboard_interrupt_stops_the_loop() -> None:
    def fetch(day: date) -> Slate:
        return _slate(day)

    def pause(seconds: float) -> None:
        raise KeyboardInterrupt

    code = run_slate_loop(
        fetch=fetch,
        run_once=lambda: 0,
        now=lambda: datetime(2026, 12, 5, 20, tzinfo=UTC),
        sleep=pause,
        max_steps=3,
    )
    assert code == 0
