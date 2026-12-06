"""Scrape NBA odds for each slate, then wait for the next day.

The process stays running until you stop it. Each Pacific day it reads the
ESPN scoreboard, waits until two hours before the first tip, and scrapes
every 15 minutes. The day's scrapes stop when every game is final, or four
hours after the last tip when a game never flips to final. It then waits
for the next day's window.

    python -m src.scrapers.run_nba_slate

Leave the desktop on, awake, and logged in. A reboot stops the process.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from src.scrapers.game_clock import parse_start
from src.scrapers.run_all_odds import next_aligned, run_all

PACIFIC = ZoneInfo("America/Los_Angeles")
SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
LEAD = timedelta(hours=2)
CAP = timedelta(hours=4)
RECHECK = timedelta(minutes=30)
SCOREBOARD_RETRY = timedelta(minutes=5)
INTERVAL_MINUTES = 15


class ScoreboardError(Exception):
    """The ESPN scoreboard could not be read."""


@dataclass(frozen=True)
class SlateGame:
    game_id: str
    starts_at: datetime
    completed: bool


@dataclass(frozen=True)
class Slate:
    day: date
    games: tuple[SlateGame, ...]


@dataclass(frozen=True)
class Sleep:
    seconds: float
    reason: str


@dataclass(frozen=True)
class Scrape:
    pass


def games_from_scoreboard(payload: object, slate_date: date) -> tuple[SlateGame, ...]:
    """Games whose tip falls on ``slate_date`` in Pacific time."""
    if not isinstance(payload, dict):
        raise ScoreboardError("scoreboard response is not an object")
    events = payload.get("events", [])
    if events is None:
        events = []
    if not isinstance(events, list):
        raise ScoreboardError("scoreboard events is not a list")
    games: list[SlateGame] = []
    for event in events:
        game = _game(event, slate_date)
        if game is not None:
            games.append(game)
    return tuple(games)


def fetch_slate(
    day: date,
    *,
    get: Callable[..., object] | None = None,
) -> Slate:
    """Load one Pacific slate.

    ESPN files late West Coast tips on the next calendar date. Both dates
    are read, and a game is kept only when its tip is on ``day`` in Pacific
    time. A second copy of the same game keeps the later status.
    """
    request = get or requests.get
    found: dict[str, SlateGame] = {}
    for offset in (0, 1):
        payload = _download(day + timedelta(days=offset), request)
        for game in games_from_scoreboard(payload, day):
            found[game.game_id] = game
    return Slate(day, tuple(found.values()))


def window_start(slate: Slate, lead: timedelta) -> datetime | None:
    """Two hours before the earliest tip. None when the slate has no games."""
    if not slate.games:
        return None
    return min(game.starts_at for game in slate.games) - lead


def slate_over(slate: Slate, now: datetime, cap: timedelta) -> bool:
    """True when every game is final, or ``cap`` has passed since the last tip."""
    if not slate.games:
        return True
    if all(game.completed for game in slate.games):
        return True
    last_tip = max(game.starts_at for game in slate.games)
    return now >= last_tip + cap


def plan(
    now: datetime,
    slates: tuple[Slate, ...],
    *,
    not_before: datetime | None,
    lead: timedelta,
    cap: timedelta,
    recheck: timedelta,
) -> Sleep | Scrape:
    """Next step: scrape, or sleep until a window, a quarter-hour, or a recheck."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    active = _active_slate(now, slates, lead, cap)
    if active is not None:
        if not_before is not None and now < not_before:
            cap_at = max(game.starts_at for game in active.games) + cap
            if not_before > cap_at:
                return Sleep((cap_at - now).total_seconds(), "cap")
            return Sleep((not_before - now).total_seconds(), "next mark")
        return Scrape()
    upcoming = _next_window(now, slates, lead, cap)
    if upcoming is None:
        return Sleep(recheck.total_seconds(), "no games")
    delay = min(recheck, upcoming - now)
    return Sleep(delay.total_seconds(), "before window")


def run_slate_loop(
    *,
    fetch: Callable[[date], Slate],
    run_once: Callable[[], int],
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
    max_steps: int | None = None,
    lead: timedelta = LEAD,
    cap: timedelta = CAP,
    recheck: timedelta = RECHECK,
    interval_minutes: int = INTERVAL_MINUTES,
) -> int:
    """Repeat slate windows until interrupted or ``max_steps`` actions finish."""
    next_aligned(datetime(2026, 1, 1, tzinfo=UTC), interval_minutes)
    clock = now or datetime.now
    pause = sleep or time.sleep
    not_before: datetime | None = None
    steps = 0
    try:
        while max_steps is None or steps < max_steps:
            current = _aware(clock())
            day = current.astimezone(PACIFIC).date()
            try:
                slates = tuple(
                    fetch(day + timedelta(days=offset)) for offset in (-1, 0, 1)
                )
            except ScoreboardError as exc:
                print(f"Scoreboard fetch failed: {exc}", flush=True)
                pause(SCOREBOARD_RETRY.total_seconds())
                steps += 1
                continue
            action = plan(
                current,
                slates,
                not_before=not_before,
                lead=lead,
                cap=cap,
                recheck=recheck,
            )
            steps += 1
            if isinstance(action, Sleep):
                _announce(action, current)
                if action.seconds > 0:
                    pause(action.seconds)
                continue
            print("Scraping NBA odds.", flush=True)
            try:
                code = run_once()
            except Exception as exc:
                print(f"Scrape failed: {exc}", flush=True)
            else:
                print(f"Scrape finished with exit code {code}.", flush=True)
            finished = _aware(clock())
            not_before = next_aligned(
                finished + timedelta(microseconds=1),
                interval_minutes,
            )
    except KeyboardInterrupt:
        print("\nStopped NBA slate schedule.", flush=True)
        return 0
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scrape NBA odds from two hours before the first tip until the "
            "slate is over, then repeat the next day."
        ),
    )
    parser.parse_args(argv)
    return run_slate_loop(fetch=fetch_slate, run_once=lambda: run_all(league="nba"))


def _game(event: object, slate_date: date) -> SlateGame | None:
    if not isinstance(event, dict):
        return None
    game_id = str(event.get("id") or "").strip()
    starts_at = parse_start(event.get("date"))
    if not game_id or starts_at is None:
        return None
    if starts_at.astimezone(PACIFIC).date() != slate_date:
        return None
    status = event.get("status")
    kind = status.get("type") if isinstance(status, dict) else None
    if not isinstance(kind, dict):
        completed = False
    else:
        completed = bool(kind.get("completed")) or kind.get("state") == "post"
    return SlateGame(game_id, starts_at, completed)


def _download(day: date, get: Callable[..., object]) -> object:
    try:
        response = get(
            SCOREBOARD_URL,
            params={"dates": day.strftime("%Y%m%d")},
            timeout=30,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()
    except ScoreboardError:
        raise
    except Exception as exc:
        raise ScoreboardError(str(exc)) from exc
    if not isinstance(payload, dict):
        raise ScoreboardError("scoreboard response is not an object")
    return payload


def _active_slate(
    now: datetime,
    slates: tuple[Slate, ...],
    lead: timedelta,
    cap: timedelta,
) -> Slate | None:
    chosen: Slate | None = None
    chosen_tip: datetime | None = None
    for slate in slates:
        start = window_start(slate, lead)
        if start is None or now < start or slate_over(slate, now, cap):
            continue
        tip = min(game.starts_at for game in slate.games)
        if chosen_tip is None or tip < chosen_tip:
            chosen = slate
            chosen_tip = tip
    return chosen


def _next_window(
    now: datetime,
    slates: tuple[Slate, ...],
    lead: timedelta,
    cap: timedelta,
) -> datetime | None:
    earliest: datetime | None = None
    for slate in slates:
        start = window_start(slate, lead)
        if start is None or start <= now or slate_over(slate, now, cap):
            continue
        if earliest is None or start < earliest:
            earliest = start
    return earliest


def _aware(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=PACIFIC)
    return moment


def _announce(action: Sleep, now: datetime) -> None:
    wake = (now + timedelta(seconds=action.seconds)).astimezone(PACIFIC)
    if action.reason == "before window":
        print(
            f"Next window check at {wake:%Y-%m-%d %H:%M %Z}.",
            flush=True,
        )
        return
    if action.reason == "next mark":
        print(f"Next scrape at {wake:%H:%M:%S %Z}.", flush=True)
        return
    if action.reason == "cap":
        print(f"Slate cap at {wake:%H:%M:%S %Z}.", flush=True)
        return
    print(f"No games posted. Checking again at {wake:%H:%M %Z}.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
