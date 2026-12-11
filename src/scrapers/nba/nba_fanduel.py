"""
FanDuel Sportsbook prop odds scraper — NBA edition.

Fetches NBA player props and full-game team lines (moneyline, spread, total)
from the FanDuel Sportsbook API and exports Parquet snapshots.

Includes detailed logging at each step to make debugging easy.

Usage:

    python -m src.scrapers.nba.nba_fanduel

Environment variables:

    FANDUEL_OUTPUT: Override default output path (must end in .parquet);
                    sport slug is appended when saving multiple leagues
    FANDUEL_REGION: Sportsbook region subdomain, e.g. ny, nj, pa (default: ny)
    FANDUEL_MAX_EVENTS: Only scrape the first N events (handy while debugging)
    FANDUEL_DUMP_RAW: Set to 1 to write raw API payloads under <output_dir>/raw
    LOG_LEVEL: Set logging level (DEBUG, INFO, WARNING, ERROR)
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import requests

try:
    from src.scrapers.stage_report import retry_after_seconds
except ImportError:  # loose `python nba_fanduel.py` from this directory
    def retry_after_seconds(response: Any, *, default: float) -> float:
        try:
            header = response.headers.get("Retry-After") if response is not None else None
        except Exception:
            header = None
        if not header:
            return default
        try:
            return max(float(header), 0.0)
        except (TypeError, ValueError):
            return default

# ============================================================================
# Configuration
# ============================================================================

try:
    from .paths import ensure_repo_on_path
except ImportError:  # python nba_fanduel.py from this directory
    from paths import ensure_repo_on_path

_ROOT = str(ensure_repo_on_path(__file__))
from src.scrapers.game_clock import game_has_started  # noqa: E402

_BOOK_DIR = os.path.join(_ROOT, "data", "props", "fanduel")
_DEFAULT_OUTPUT_DIR = os.path.join(_BOOK_DIR, "nba")
_OUTPUT_TZ = ZoneInfo("America/Los_Angeles")
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

_DEFAULT_CONFIG: dict[str, Any] = {
    "sport_allowlist": ["NBA"],
    "fd_region": "ny",
    # Public web-client key. FanDuel rotates it occasionally; override in config.json.
    "fd_api_key": "FhMFpcPWXMeyZxOx",
    "fd_page_id": "nba",
    "fd_competition_names": ["NBA"],
    # event-page only returns the markets for the requested tab, so props need their own pass.
    "fd_event_tabs": [
        "player-points",
        "player-rebounds",
        "player-assists",
        "player-threes",
        "player-combos",
        "player-defense",
    ],
    # 0 under normal responses; Retry-After / exponential backoff still apply on 429.
    "fd_request_delay": 0.0,
    "fd_concurrency": 8,
    "fd_max_retries": 3,
    "fd_timeout": 30,
    "headers": {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://sportsbook.fanduel.com/",
        "Origin": "https://sportsbook.fanduel.com",
    },
}

# Query params the sportsbook web client sends on every request.
_BASE_PARAMS: dict[str, str] = {
    "betexRegion": "GBR",
    "capiJurisdiction": "intl",
    "currencyCode": "USD",
    "exchangeLocale": "en_GB",
    "includePrices": "true",
    "language": "en",
    "regionCode": "NAMERICA",
    "timezone": "America/New_York",
}

# "Yes" on a milestone market is the same wager as over 0.5, so mapping
# yes/no onto over/under makes FanDuel rows directly comparable to Underdog rows.
_CHOICE_MAP = {"over": "over", "under": "under", "yes": "over", "no": "under"}

# Order matters — first match wins, so combo stats precede the components they contain.
_STAT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?:points?|pts)\s*\+\s*(?:rebounds?|rebs?)\s*\+\s*(?:assists?|asts?)"
        ),
        "points_rebounds_assists",
    ),
    (re.compile(r"(?:points?|pts)\s*\+\s*(?:rebounds?|rebs?)"), "points_rebounds"),
    (re.compile(r"(?:points?|pts)\s*\+\s*(?:assists?|asts?)"), "points_assists"),
    (re.compile(r"(?:rebounds?|rebs?)\s*\+\s*(?:assists?|asts?)"), "rebounds_assists"),
    (re.compile(r"steals?\s*\+\s*blocks?"), "steals_blocks"),
    (
        re.compile(
            r"three[- ]?point(?:er)?s?(?:\s+made)?|3[- ]?point(?:er)?s?(?:\s+made)?"
            r"|made\s+threes|\bthrees\b"
        ),
        "three_pointers_made",
    ),
    (re.compile(r"\bturnovers?\b"), "turnovers"),
    (re.compile(r"\bsteals?\b"), "steals"),
    (re.compile(r"\bblocks?\b"), "blocks"),
    (re.compile(r"\brebounds?\b|\brebs?\b"), "rebounds"),
    (re.compile(r"\bassists?\b|\basts?\b"), "assists"),
    (re.compile(r"\bpoints?\b|\bpts\b"), "points"),
)

# Game-level markets that would otherwise satisfy a stat pattern.
# Player markets include a name ("Jokic - Total Points"), so only bare totals match.
_GAME_MARKET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"money\s*line|\bspread\b|handicap|point\s+spread"),
    re.compile(r"^(?:alternate\s+)?(?:total\s+points|game\s+total)(?:\s*\([^)]*\))?$"),
    re.compile(r"team\s+total|over/under"),
    re.compile(r"\bto\s+win\b|winning\s+margin|\bseries\b|\bdraw\b"),
    re.compile(
        r"\bquarter\b|\bqtr\b|\b1st\s+half\b|\bfirst\s+half\b|"
        r"\b2nd\s+half\b|\bsecond\s+half\b|\bhalftime\b"
    ),
    re.compile(r"both\s+teams|either\s+team|\brace\s+to\b|\bmargin\b"),
)

# Full-game lines on the NBA page. Period and alternate boards stay out so
# they cannot be paired with another book's full-game number.
_PERIOD_MARKET = re.compile(
    r"\bquarter\b|\bqtr\b|\b1st\s+half\b|\bfirst\s+half\b|"
    r"\b2nd\s+half\b|\bsecond\s+half\b|\bhalftime\b"
)
_TEAM_LINE_TYPES = {
    "MONEY_LINE": "moneyline",
    "MATCH_HANDICAP_(2-WAY)": "spread",
    "TOTAL_POINTS_(OVER/UNDER)": "total",
}
_TEAM_LINE_NAMES = {
    "moneyline": "moneyline",
    "spread": "spread",
    "point spread": "spread",
    "total points": "total",
}

_NAME_SPLIT = re.compile(r"\s+[-–|]\s+")
_TEAM_SPLIT = re.compile(r"\s+(?:@|v|vs\.?|at)\s+", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

_DUMP_RAW = os.environ.get("FANDUEL_DUMP_RAW", "").strip().lower() in ("1", "true", "yes")

# ============================================================================
# Logging Setup
# ============================================================================

def setup_logging() -> logging.Logger:
    """Configure logging with timestamp and level indicators."""
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="[%(levelname)-8s] %(name)s: %(message)s",
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Pick:
    """A single prop price with all public fields."""

    full_name: str
    stat_name: str
    stat_value: float | None
    updated_at: str | None
    choice: str
    american_price: int | None
    decimal_price: float | None
    implied_probability: float | None
    market_name: str = ""
    event_name: str = ""
    start_time: str | None = None
    sport_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization (omit internal sport_id)."""
        data = asdict(self)
        data.pop("sport_id", None)
        return data

@dataclass
class Event:
    """One scheduled game to pull markets for."""

    event_id: str
    name: str
    start_time: str | None
    competition: str

@dataclass
class GameLine:
    """One side of a full-game moneyline, spread, or total."""

    market: str
    side: str
    line: float | None
    american: int
    event_name: str
    start_time: str | None
    sport_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to the flat game_lines shape the arbitrage reader expects."""
        return {
            "market": self.market,
            "event_name": self.event_name,
            "start_time": self.start_time,
            "side": self.side,
            "line": self.line,
            "american": self.american,
        }

@dataclass
class ExportData:
    """Complete export payload."""

    source: str = "FanDuel Sportsbook"
    fetched_at: str = ""
    count: int = 0
    picks: list[dict[str, Any]] | None = None
    game_lines: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not self.fetched_at:
            self.fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.picks is None:
            self.picks = []
        if self.game_lines is None:
            self.game_lines = []
        self.count = len(self.picks) if self.picks else 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "source": self.source,
            "fetched_at": self.fetched_at,
            "count": self.count,
            "picks": self.picks or [],
            "game_lines": self.game_lines or [],
        }

# ============================================================================
# Configuration Loading
# ============================================================================

def load_config() -> dict[str, Any]:
    """Load and merge default + user config."""
    cfg = {**_DEFAULT_CONFIG}
    # Copy the headers dict so a config load never mutates the module-level defaults.
    cfg["headers"] = {**_DEFAULT_CONFIG["headers"]}

    if os.path.isfile(_CONFIG_PATH):
        logger.info(f"Loading config from: {_CONFIG_PATH}")
        try:
            with open(_CONFIG_PATH, encoding="utf-8-sig") as f:
                user_cfg = json.load(f)
            logger.debug(f"User config keys: {list(user_cfg.keys())}")

            user_headers = user_cfg.pop("headers", None)
            cfg.update(user_cfg)
            if isinstance(user_headers, dict):
                cfg["headers"].update(user_headers)

            logger.info("Config merged successfully")
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load config: {e}. Using defaults.")
    else:
        logger.info(f"No config file found at {_CONFIG_PATH}. Using defaults.")

    region = os.environ.get("FANDUEL_REGION", "").strip()
    if region:
        logger.info(f"Overriding region from FANDUEL_REGION: {region}")
        cfg["fd_region"] = region

    return cfg

def get_sport_allowlist(cfg: dict[str, Any]) -> frozenset[str] | None:
    """
    Parse sport allowlist from config.

    Returns:
        Frozenset of sport IDs to keep, or None to disable filtering.
    """
    raw = cfg.get("sport_allowlist", ["NBA"])
    if raw is None:
        logger.info("Sport allowlist is None — will keep all sports")
        return None

    result = frozenset(str(x) for x in raw)
    logger.info(f"Sport allowlist: {result}")
    return result

# ============================================================================
# Payload Helpers
# ============================================================================

def _dig(obj: Any, *path: str) -> Any:
    """Walk nested dict keys, returning None as soon as the path breaks."""
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj

def _iter_records(node: Any) -> Iterator[dict[str, Any]]:
    """Yield dict records from a FanDuel attachment, which may be a dict or a list."""
    if isinstance(node, dict):
        values: Any = node.values()
    elif isinstance(node, list):
        values = node
    else:
        return
    for value in values:
        if isinstance(value, dict):
            yield value


def _competition_names(payload: dict[str, Any]) -> dict[str, str]:
    """Map competitionId → name from the page attachments (events omit the name)."""
    names: dict[str, str] = {}
    for rec in _iter_records(_dig(payload, "attachments", "competitions")):
        cid = rec.get("competitionId") or rec.get("id")
        name = rec.get("name") or rec.get("competitionName")
        if cid is not None and name:
            names[str(cid)] = str(name)
    return names


def _event_competition_name(rec: dict[str, Any], competitions: dict[str, str]) -> str:
    """Prefer the event's own competitionName; otherwise join via competitionId."""
    name = rec.get("competitionName")
    if name:
        return str(name)
    cid = rec.get("competitionId")
    if cid is not None:
        return competitions.get(str(cid), "")
    return ""

def _to_float(value: Any) -> float | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None

def _first_number(text: str) -> float | None:
    match = _NUMBER.search(text or "")
    return float(match.group()) if match else None

def _maybe_dump(payload: dict[str, Any], name: str) -> None:
    """Write a raw payload to disk when FANDUEL_DUMP_RAW is set."""
    if not _DUMP_RAW:
        return
    raw_dir = os.path.join(_DEFAULT_OUTPUT_DIR, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    from src.scrapers.snapshot_io import write_snapshot

    path = str(write_snapshot(os.path.join(raw_dir, name), payload))
    logger.debug(f"Dumped raw payload: {path}")

def american_to_decimal(american: int) -> float | None:
    """Convert American odds to decimal (total return per unit staked)."""
    if not american:
        return None
    if american > 0:
        return round(1.0 + american / 100.0, 4)
    return round(1.0 + 100.0 / abs(american), 4)

def decimal_to_american(decimal: float) -> int | None:
    """Convert decimal odds to American odds."""
    if decimal <= 1.0:
        return None
    if decimal >= 2.0:
        return int(round((decimal - 1.0) * 100))
    return int(round(-100.0 / (decimal - 1.0)))

# ============================================================================
# API Fetching
# ============================================================================

def _api_base(region: str) -> str:
    return f"https://sbapi.{(region or 'ny').strip().lower()}.sportsbook.fanduel.com/api"

def build_session(headers: dict[str, str]) -> requests.Session:
    session = requests.Session()
    session.headers.update(headers)
    return session

def fetch_json(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    *,
    timeout: int,
    max_retries: int,
    label: str,
) -> dict[str, Any]:
    """
    GET a FanDuel endpoint and return parsed JSON, retrying transient failures.

    Raises:
        requests.RequestException: On HTTP error after the final attempt
        ValueError: On invalid JSON after the final attempt
    """
    logger.info(f"Fetching {label}: {url}")
    last_error: Exception | None = None

    for attempt in range(1, max(1, max_retries) + 1):
        response = None
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"HTTP {response.status_code} (transient)", response=response
                )
            response.raise_for_status()
            data = response.json()
            logger.debug(f"{label}: status={response.status_code}, keys={list(data.keys())}")
            return data
        except (requests.RequestException, ValueError) as e:
            last_error = e
            if attempt >= max(1, max_retries):
                break
            default_backoff = float(2 ** (attempt - 1))
            if (
                isinstance(e, requests.HTTPError)
                and getattr(e, "response", None) is not None
                and e.response.status_code == 429
            ):
                backoff = retry_after_seconds(e.response, default=default_backoff)
            else:
                backoff = default_backoff
            logger.warning(
                f"{label}: attempt {attempt}/{max_retries} failed ({e}); "
                f"retrying in {backoff}s"
            )
            time.sleep(backoff)

    logger.error(f"{label}: giving up after {max_retries} attempt(s): {last_error}")
    assert last_error is not None
    raise last_error

def fetch_page(session: requests.Session, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fetch the managed NBA page. Its markets include each game's main lines."""
    params = {
        **_BASE_PARAMS,
        "page": "CUSTOM",
        "customPageId": str(cfg.get("fd_page_id") or "nba"),
        "pbHorizontal": "false",
        "_ak": str(cfg.get("fd_api_key") or ""),
    }
    payload = fetch_json(
        session,
        f"{_api_base(cfg['fd_region'])}/content-managed-page",
        params,
        timeout=int(cfg.get("fd_timeout", 30)),
        max_retries=int(cfg.get("fd_max_retries", 3)),
        label=f"NBA page ({cfg.get('fd_page_id')})",
    )
    _maybe_dump(payload, f"page_{cfg.get('fd_page_id')}")
    return payload

def events_from_page(payload: dict[str, Any], cfg: dict[str, Any]) -> list[Event]:
    """Discover NBA games from a content-managed-page payload."""
    records = list(_iter_records(_dig(payload, "attachments", "events")))
    markets = list(_iter_records(_dig(payload, "attachments", "markets")))
    competitions = _competition_names(payload)
    logger.info(f"Payload shape: events={len(records)}, markets={len(markets)}")

    allow = {str(c).upper() for c in (cfg.get("fd_competition_names") or [])}
    events: list[Event] = []
    skipped_competition = 0
    skipped_started = 0

    for rec in records:
        event_id = rec.get("eventId") or rec.get("id")
        if not event_id:
            continue
        competition = _event_competition_name(rec, competitions)
        if allow and competition.upper() not in allow:
            skipped_competition += 1
            continue
        start_time = rec.get("openDate") or rec.get("startTime") or rec.get("eventTime")
        in_play = rec.get("inPlay") is True or rec.get("inplay") is True
        status = "live" if in_play else (rec.get("status") or rec.get("eventStatus"))
        if game_has_started(start_time, status=status):
            skipped_started += 1
            continue
        events.append(
            Event(
                event_id=str(event_id),
                name=str(rec.get("name") or ""),
                start_time=start_time,
                competition=competition or "NBA",
            )
        )

    events.sort(key=lambda e: (e.start_time or "", e.name))
    logger.info(
        f"Discovered {len(events)} events "
        f"(skipped_competition={skipped_competition}, "
        f"skipped_started={skipped_started})"
    )

    cap = os.environ.get("FANDUEL_MAX_EVENTS", "").strip()
    if cap.isdigit() and int(cap) > 0:
        logger.info(f"FANDUEL_MAX_EVENTS set — limiting to first {cap} event(s)")
        events = events[: int(cap)]

    return events

def fetch_events(session: requests.Session, cfg: dict[str, Any]) -> list[Event]:
    """Discover today's NBA events from the sportsbook's managed NBA page."""
    return events_from_page(fetch_page(session, cfg), cfg)

def fetch_event_tab_markets(
    session: requests.Session,
    cfg: dict[str, Any],
    event: Event,
    tab: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch markets for one event-page tab."""
    url = f"{_api_base(cfg['fd_region'])}/event-page"
    timeout = int(cfg.get("fd_timeout", 30))
    max_retries = int(cfg.get("fd_max_retries", 3))
    params = {
        **_BASE_PARAMS,
        "eventId": event.event_id,
        "_ak": str(cfg.get("fd_api_key") or ""),
    }
    if tab:
        params["tab"] = tab
    try:
        payload = fetch_json(
            session,
            url,
            params,
            timeout=timeout,
            max_retries=max_retries,
            label=f"event {event.event_id} tab={tab or 'default'}",
        )
    except (requests.RequestException, ValueError) as e:
        logger.warning(
            f"event {event.event_id}: tab {tab!r} unavailable ({e}); continuing"
        )
        return [], {}

    _maybe_dump(payload, f"event_{event.event_id}_{tab or 'default'}")
    markets = list(_iter_records(_dig(payload, "attachments", "markets")))
    event_record: dict[str, Any] = {}
    for rec in _iter_records(_dig(payload, "attachments", "events")):
        if str(rec.get("eventId") or rec.get("id") or "") == event.event_id:
            event_record = rec
            break
    delay = float(cfg.get("fd_request_delay", 0) or 0)
    if delay:
        time.sleep(delay)
    return markets, event_record


def fetch_event_markets(
    session: requests.Session,
    cfg: dict[str, Any],
    event: Event,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Fetch one event's markets, merged across every configured event-page tab.

    Returns:
        (markets, event_record) — markets deduped by market ID
    """
    markets: dict[str, dict[str, Any]] = {}
    event_record: dict[str, Any] = {}
    tabs: list[str | None] = list(cfg.get("fd_event_tabs") or []) or [None]

    for tab in tabs:
        tab_markets, tab_event = fetch_event_tab_markets(session, cfg, event, tab)
        if tab_event:
            event_record = tab_event
        for market in tab_markets:
            market_id = str(market.get("marketId") or market.get("id") or "")
            if market_id and market_id not in markets:
                markets[market_id] = market
        logger.debug(
            f"event {event.event_id} tab={tab or 'default'}: +{len(tab_markets)} markets"
        )

    return list(markets.values()), event_record

# ============================================================================
# Data Processing
# ============================================================================

def match_stat(text: str) -> str | None:
    """Map a market name fragment onto a canonical stat name."""
    lowered = (text or "").lower()
    for pattern, stat in _STAT_PATTERNS:
        if pattern.search(lowered):
            return stat
    return None

def is_milestone_market(market_name: str) -> bool:
    """True for a threshold board such as ``8+ Rebounds`` or ``55+ Pts + Reb + Ast``.

    The runner on these boards is the player, and the handicap is 0. The
    number in the market name is the alternate, not the full-game main.
    """
    return bool(re.search(r"(?:^|\s)\d+(?:\.\d+)?\s*\+", market_name or ""))


def is_game_market(market_name: str) -> bool:
    """True for game-level markets (moneyline, totals, innings) rather than props."""
    lowered = (market_name or "").lower()
    return any(pattern.search(lowered) for pattern in _GAME_MARKET_PATTERNS)

def split_market_name(market_name: str) -> tuple[str, str]:
    """
    Split a market name into (player, stat phrase).

    FanDuel writes both "Aaron Judge - Total Bases" and "Alternate Total Bases -
    Aaron Judge", so the stat side is whichever half a stat pattern matches; the
    trailing half wins ties because player names occasionally contain stat words.
    """
    parts = [p.strip() for p in _NAME_SPLIT.split(market_name or "") if p.strip()]
    if len(parts) < 2:
        return "", (market_name or "").strip()

    candidates = (
        (parts[0], " ".join(parts[1:])),
        (parts[-1], " ".join(parts[:-1])),
    )
    for player, stat in candidates:
        if match_stat(stat) and not match_stat(player):
            return player, stat
    for player, stat in candidates:
        if match_stat(stat):
            return player, stat
    return "", (market_name or "").strip()

def parse_runner_selection(runner_name: str, handicap: Any) -> tuple[str, float | None]:
    """
    Derive (choice, stat_value) from a runner.

    An empty choice means the runner names a player instead of a side, which is how
    FanDuel models player-listed markets such as "To Record a Double Double".
    """
    text = (runner_name or "").strip()
    lowered = text.lower()
    line = _to_float(handicap)

    if lowered in ("yes", "no"):
        # A yes/no prop is a 0.5 line: "yes" pays if the player records at least one.
        return _CHOICE_MAP[lowered], line if line is not None else 0.5

    for token in ("over", "under"):
        if (
            lowered == token
            or lowered.startswith(f"{token} ")
            or lowered.endswith(f" {token}")
        ):
            value = _first_number(text)
            return _CHOICE_MAP[token], value if value is not None else line

    # "2+ Hits" style alternates: the equivalent line is one half below the threshold.
    threshold = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\+", text)
    if threshold:
        return "over", float(threshold.group(1)) - 0.5

    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return "exact", float(text)

    return "", line

def extract_prices(runner: dict[str, Any]) -> tuple[int | None, float | None, float | None]:
    """
    Pull (american, decimal, implied_probability) from a runner's odds block.

    The implied probability is vig-inclusive — it is the book's price, not a fair
    probability, so it sits above the true number by roughly the hold.
    """
    odds = runner.get("winRunnerOdds") or {}

    american = _to_float(_dig(odds, "americanDisplayOdds", "americanOddsInt"))
    if american is None:
        american = _to_float(_dig(odds, "trueOdds", "americanDisplayOdds", "americanOddsInt"))
    if american is None:
        american = _first_number(str(_dig(odds, "americanDisplayOdds", "americanOdds") or ""))

    decimal = _to_float(_dig(odds, "trueOdds", "decimalOdds", "decimalOdds"))
    if decimal is None:
        decimal = _to_float(_dig(odds, "decimalOdds", "decimalOdds"))
    if decimal is None:
        decimal = _to_float(odds.get("decimalOdds"))

    american_int = int(american) if american is not None else None
    if decimal is None and american_int is not None:
        decimal = american_to_decimal(american_int)
    if american_int is None and decimal is not None:
        american_int = decimal_to_american(decimal)

    implied = round(1.0 / decimal, 6) if decimal and decimal > 1.0 else None
    return american_int, decimal, implied

def team_names(event_name: str) -> set[str]:
    """Team names from an event title, used to reject team runners in prop markets."""
    return {p.strip().lower() for p in _TEAM_SPLIT.split(event_name or "") if p.strip()}

def looks_like_person(name: str, teams: set[str]) -> bool:
    """Reject team names, side labels and other non-player runner text."""
    cleaned = (name or "").strip()
    if len(cleaned) < 3 or any(c.isdigit() for c in cleaned):
        return False
    if cleaned.lower() in teams:
        return False
    if any(cleaned.lower() in team for team in teams):
        return False
    return 2 <= len(cleaned.split()) <= 5

def _team_market_kind(market_name: str, market_type: str) -> str | None:
    """Map a full-game board onto moneyline, spread, or total."""
    lowered = (market_name or "").strip().lower()
    if not lowered or "alternate" in lowered or "team total" in lowered:
        return None
    if _PERIOD_MARKET.search(lowered):
        return None
    kind = _TEAM_LINE_TYPES.get((market_type or "").strip())
    if kind:
        return kind
    return _TEAM_LINE_NAMES.get(lowered)

def _game_line_sides(
    market: dict[str, Any],
    kind: str,
    event: Event,
) -> tuple[list[GameLine], float] | None:
    """Both priced sides of one board, plus how far the prices sit from even."""
    teams = team_names(event.name)
    rows: list[GameLine] = []
    implieds: list[float] = []
    for runner in _iter_records(market.get("runners")):
        status = str(runner.get("runnerStatus") or "").upper()
        if status in ("SUSPENDED", "CLOSED", "REMOVED"):
            continue
        american, _decimal, implied = extract_prices(runner)
        if american is None or american == 0:
            continue
        name = str(runner.get("runnerName") or "").strip()
        if kind == "total":
            choice, value = parse_runner_selection(name, runner.get("handicap"))
            if choice not in ("over", "under"):
                continue
            line = value if value is not None else _to_float(runner.get("handicap"))
            if line is None:
                continue
            side = choice
            number: float | None = abs(line)
        else:
            if name.lower() not in teams:
                continue
            side = name
            if kind == "moneyline":
                number = None
            else:
                number = _to_float(runner.get("handicap"))
                if number is None:
                    number = _first_number(name)
                if number is None:
                    continue
        rows.append(
            GameLine(
                market=kind,
                side=side,
                line=number,
                american=american,
                event_name=event.name,
                start_time=event.start_time,
                sport_id=(event.competition or "NBA").upper(),
            )
        )
        implieds.append(implied if implied is not None else 1.0)

    kept: list[GameLine] = []
    kept_implied: list[float] = []
    seen: set[str] = set()
    for row, implied in zip(rows, implieds, strict=True):
        token = row.side.lower()
        if token in seen:
            continue
        seen.add(token)
        kept.append(row)
        kept_implied.append(implied)
    if kind == "total":
        complete = seen == {"over", "under"}
    else:
        complete = len(kept) == 2
    if not complete:
        return None
    score = sum(abs(price - 0.5) for price in kept_implied)
    return kept, score

def extract_game_lines(
    markets: Any,
    events: list[Event],
    sport_allowlist: frozenset[str] | None = None,
) -> list[GameLine]:
    """
    Pull each event's main full-game moneyline, spread, and total.

    The league page lists one main board per game plus a futures event. When
    more than one full-game board is present, keep the prices closest to even,
    which is the number the other books post as the main line.
    """
    selected: list[Event] = []
    for event in events:
        sport_id = (event.competition or "NBA").upper()
        if sport_allowlist is not None and sport_id not in sport_allowlist:
            continue
        selected.append(event)
    by_id = {event.event_id: event for event in selected}
    chosen: dict[str, dict[str, tuple[float, int, list[GameLine]]]] = {}

    for market in _iter_records(markets):
        status = str(market.get("marketStatus") or "").upper()
        if status in ("SUSPENDED", "CLOSED", "RESULTED"):
            continue
        kind = _team_market_kind(
            str(market.get("marketName") or ""),
            str(market.get("marketType") or ""),
        )
        event_id = str(market.get("eventId") or "")
        event = by_id.get(event_id)
        if kind is None or event is None:
            continue
        built = _game_line_sides(market, kind, event)
        if built is None:
            continue
        rows, score = built
        name = str(market.get("marketName") or "").strip().lower()
        name_rank = 0 if name in _TEAM_LINE_NAMES else 1
        current = chosen.setdefault(event.event_id, {}).get(kind)
        if current is None or (score, name_rank) < (current[0], current[1]):
            chosen[event.event_id][kind] = (score, name_rank, rows)

    out: list[GameLine] = []
    for event in selected:
        boards = chosen.get(event.event_id) or {}
        for kind in ("moneyline", "spread", "total"):
            board = boards.get(kind)
            if board is not None:
                out.extend(board[2])
    logger.info(
        f"Extracted {len(out)} full-game team line(s) from {len(selected)} event(s)"
    )
    return out

def extract_event_picks(
    markets: list[dict[str, Any]],
    event: Event,
    event_record: dict[str, Any],
    fetched_at: str,
    sport_id: str,
    counters: dict[str, int],
    unmatched: set[str],
) -> list[Pick]:
    """Flatten one event's prop markets into individual picks."""
    event_name = str(event_record.get("name") or event.name or "")
    start_time = (
        event_record.get("openDate")
        or event_record.get("startTime")
        or event.start_time
    )
    teams = team_names(event_name)
    picks: list[Pick] = []

    for market in markets:
        market_name = str(market.get("marketName") or "")

        if str(market.get("marketStatus") or "").upper() in ("SUSPENDED", "CLOSED", "RESULTED"):
            counters["suspended_markets"] += 1
            continue
        if is_game_market(market_name):
            counters["game_markets"] += 1
            continue
        if is_milestone_market(market_name):
            counters["milestone_markets"] = counters.get("milestone_markets", 0) + 1
            continue

        market_player, stat_phrase = split_market_name(market_name)
        stat_name = match_stat(stat_phrase)
        if not stat_name:
            counters["no_stat"] += 1
            unmatched.add(market_name)
            continue

        updated_at = market.get("lastUpdated") or market.get("marketTime") or fetched_at

        for runner in _iter_records(market.get("runners")):
            if str(runner.get("runnerStatus") or "").upper() in ("SUSPENDED", "CLOSED", "REMOVED"):
                counters["suspended_runners"] += 1
                continue

            runner_name = str(runner.get("runnerName") or "")
            choice, stat_value = parse_runner_selection(runner_name, runner.get("handicap"))

            if choice == "exact":
                counters["exact_markets"] += 1
                continue

            if choice:
                full_name = market_player
            else:
                # Player-listed market: the runner is the player and the bet is "yes".
                full_name = runner_name
                choice = "over"
                if stat_value is None:
                    stat_value = 0.5

            if not looks_like_person(full_name, teams):
                counters["no_player"] += 1
                continue

            american, decimal, implied = extract_prices(runner)
            if american is None and decimal is None:
                counters["no_price"] += 1
                continue

            picks.append(
                Pick(
                    full_name=full_name,
                    stat_name=stat_name,
                    stat_value=stat_value,
                    updated_at=updated_at,
                    choice=choice,
                    american_price=american,
                    decimal_price=decimal,
                    implied_probability=implied,
                    market_name=market_name,
                    event_name=event_name,
                    start_time=start_time,
                    sport_id=sport_id,
                )
            )
            counters["added"] += 1

    return picks

def dedupe_picks(picks: list[Pick]) -> list[Pick]:
    """
    Collapse duplicate prices for the same wager.

    Standard and "Alternate" markets overlap — over 27.5 points is also listed as
    28+ — so keep one row per wager, preferring the standard market's wording.
    """
    best: dict[tuple[str, str, float | None, str, str], Pick] = {}
    dropped = 0

    for pick in picks:
        key = (pick.full_name, pick.stat_name, pick.stat_value, pick.choice, pick.event_name)
        current = best.get(key)
        if current is None:
            best[key] = pick
            continue
        dropped += 1
        if "alternate" in current.market_name.lower() and "alternate" not in pick.market_name.lower():
            best[key] = pick

    if dropped:
        logger.info(f"Deduped {dropped} overlapping alternate-market price(s)")
    return list(best.values())

def extract_picks(
    session: requests.Session,
    cfg: dict[str, Any],
    events: list[Event],
    sport_allowlist: frozenset[str] | None,
) -> list[Pick]:
    """
    Fetch each event's markets and flatten them into picks.

    Event×tab combinations are scheduled through a bounded pool (default 8).
    """
    logger.info(f"Extracting picks from {len(events)} event(s)...")
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    counters = {
        "added": 0,
        "suspended_markets": 0,
        "suspended_runners": 0,
        "game_markets": 0,
        "exact_markets": 0,
        "no_stat": 0,
        "no_player": 0,
        "no_price": 0,
        "skipped_sport": 0,
        "milestone_markets": 0,
    }
    unmatched: set[str] = set()
    picks: list[Pick] = []
    counters_lock = threading.Lock()

    work_events = []
    for event in events:
        sport_id = (event.competition or "NBA").upper()
        if sport_allowlist is not None and sport_id not in sport_allowlist:
            counters["skipped_sport"] += 1
            continue
        work_events.append((event, sport_id))

    tabs: list[str | None] = list(cfg.get("fd_event_tabs") or []) or [None]
    jobs = [(event, sport_id, tab) for event, sport_id in work_events for tab in tabs]
    concurrency = max(1, int(cfg.get("fd_concurrency", 8) or 8))
    logger.info(
        f"Scheduling {len(jobs)} event/tab request(s) with concurrency={concurrency}"
    )

    thread_local = threading.local()

    def _worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = build_session(dict(session.headers))
            thread_local.session = sess
        return sess

    # event_id -> (markets_by_id, event_record, sport_id, event)
    merged: dict[str, tuple[dict[str, dict[str, Any]], dict[str, Any], str, Event]] = {}
    merge_lock = threading.Lock()

    def _one(job: tuple[Event, str, str | None]) -> None:
        event, sport_id, tab = job
        tab_markets, tab_event = fetch_event_tab_markets(
            _worker_session(), cfg, event, tab
        )
        with merge_lock:
            markets_by_id, event_record, sid, ev = merged.get(
                event.event_id, ({}, {}, sport_id, event)
            )
            if tab_event:
                event_record = tab_event
            for market in tab_markets:
                market_id = str(market.get("marketId") or market.get("id") or "")
                if market_id and market_id not in markets_by_id:
                    markets_by_id[market_id] = market
            merged[event.event_id] = (markets_by_id, event_record, sid, ev)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one, job) for job in jobs]
        for fut in as_completed(futures):
            fut.result()

    for event_id, (markets_by_id, event_record, sport_id, event) in merged.items():
        markets = list(markets_by_id.values())
        if not markets:
            logger.warning(f"event {event_id}: no markets returned")
            continue
        with counters_lock:
            event_picks = extract_event_picks(
                markets,
                event,
                event_record,
                fetched_at,
                sport_id,
                counters,
                unmatched,
            )
        logger.info(
            f"{event.name or event_id}: markets={len(markets)}, picks={len(event_picks)}"
        )
        picks.extend(event_picks)

    picks = dedupe_picks(picks)

    logger.info(
        f"Extraction complete: added={counters['added']}, kept={len(picks)}, "
        f"game_markets={counters['game_markets']}, exact={counters['exact_markets']}, "
        f"suspended_markets={counters['suspended_markets']}, "
        f"suspended_runners={counters['suspended_runners']}, "
        f"no_stat={counters['no_stat']}, no_player={counters['no_player']}, "
        f"no_price={counters['no_price']}, skipped_sport={counters['skipped_sport']}"
    )
    if unmatched:
        sample = sorted(unmatched)[:25]
        logger.debug(f"Market names with no stat match ({len(unmatched)} distinct): {sample}")

    return picks

# ============================================================================
# File Export
# ============================================================================

def resolve_output_path(sport: str) -> str:
    """
    Resolve output file path for a single sport.

    Checks:
    1. FANDUEL_OUTPUT env var (if .json file) — used as-is for a single sport
    2. Default: data/props/fanduel/{sport}/fanduel_{sport}_YYYY-MM-DD_HHMMSS.json

    Returns:
        Absolute path to output file
    """
    env_path = os.environ.get("FANDUEL_OUTPUT", "").strip()
    sport_slug = sport.strip().lower() or "unknown"

    if env_path and env_path.lower().endswith((".json", ".parquet")):
        expanded = os.path.expanduser(env_path)
        if not expanded.endswith(("/", "\\")) and not os.path.isdir(expanded):
            # When env points at a single file and we have multiple sports, stamp sport in.
            root, ext = os.path.splitext(expanded)
            if sport_slug not in os.path.basename(root).lower():
                expanded = f"{root}_{sport_slug}{ext}"
            from src.scrapers.snapshot_io import parquet_path

            expanded = str(parquet_path(expanded))
            logger.info(f"Using FANDUEL_OUTPUT: {expanded}")
            return expanded

    now = datetime.now(_OUTPUT_TZ)
    filename = now.strftime(f"fanduel_{sport_slug}_%Y-%m-%d_%H%M%S.parquet")
    path = os.path.join(_BOOK_DIR, sport_slug, filename)
    logger.info(f"Using default output path: {path}")
    return path

def group_picks_by_sport(picks: list[Pick]) -> dict[str, list[Pick]]:
    """Group picks by sport_id (empty → unknown)."""
    grouped: dict[str, list[Pick]] = {}
    for pick in picks:
        key = pick.sport_id or "unknown"
        grouped.setdefault(key, []).append(pick)
    return grouped

def group_game_lines_by_sport(lines: list[GameLine]) -> dict[str, list[GameLine]]:
    """Group team lines by sport_id (empty → unknown)."""
    grouped: dict[str, list[GameLine]] = {}
    for line in lines:
        key = line.sport_id or "unknown"
        grouped.setdefault(key, []).append(line)
    return grouped

def sport_to_league(sport: str) -> str | None:
    """Map FanDuel competition name to odds league slug (nba only)."""
    normalized = sport.strip().upper()
    if normalized == "NBA":
        return "nba"
    return None

def save_picks(
    picks: list[Pick],
    path: str,
    game_lines: list[GameLine] | None = None,
) -> None:
    """
    Save picks and full-game team lines to one JSON file.

    Args:
        picks: List of Pick objects
        path: Output file path
        game_lines: Moneyline, spread, and total sides for the same games
    """
    lines = game_lines or []
    logger.info(f"Saving {len(picks)} picks and {len(lines)} game lines to {path}...")

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
        logger.debug(f"Ensured directory exists: {parent}")

    pick_dicts = [p.to_dict() for p in picks]
    export = ExportData(
        picks=pick_dicts,
        game_lines=[line.to_dict() for line in lines],
    )

    try:
        from src.scrapers.snapshot_io import write_snapshot

        path = str(write_snapshot(path, export.to_dict()))
        logger.info(f"✓ Saved successfully to {path}")
    except IOError as e:
        logger.error(f"Failed to write file: {e}")
        raise

# ============================================================================
# Main Scraper
# ============================================================================

class FanDuelScraper:
    """Main scraper orchestrator."""

    def __init__(self) -> None:
        logger.info("Initializing FanDuelScraper...")
        self.config = load_config()
        self.output_paths: list[str] = []
        self.picks: list[Pick] = []
        self.game_lines: list[GameLine] = []
        self.scraped_at: datetime | None = None
        self._db_failed = False
        self._db_rows = 0
        logger.info("Initialization complete")

    def _load_sport_to_supabase(self, sport: str, sport_picks: list[Pick]) -> None:
        """Upsert one sport batch to odds.player_props; JSON save is already done."""
        league = sport_to_league(sport)
        if league is None:
            logger.info(f"Skipping Supabase load for unmapped sport {sport!r}")
            return
        try:
            from src.odds.load_snapshots import load_fanduel_snapshot

            n = load_fanduel_snapshot(
                [p.to_dict() for p in sport_picks],
                league=league,
                scraped_at=self.scraped_at,
            )
            self._db_rows += int(n)
            logger.info(f"Supabase odds.player_props upserted {n} rows ({sport})")
        except Exception as e:
            self._db_failed = True
            logger.error(f"Supabase fanduel load failed (JSON kept): {e}")

    def run(self) -> int:
        """Execute the full scrape pipeline. Returns process exit code."""
        try:
            from src.scrapers.stage_report import StageReport, stage_timer
        except ImportError:
            StageReport = None  # type: ignore[misc, assignment]
            stage_timer = None  # type: ignore[assignment]

        report = StageReport(book="fanduel", league="nba") if StageReport else None
        logger.info("=" * 70)
        logger.info("STARTING FANDUEL SCRAPER (NBA)")
        logger.info("=" * 70)

        try:
            logger.info("\n[Step 1/3] Discovering events...")
            session = build_session(self.config.get("headers", {}))
            sport_allowlist = get_sport_allowlist(self.config)

            def _download() -> None:
                page = fetch_page(session, self.config)
                events = events_from_page(page, self.config)
                self.game_lines = extract_game_lines(
                    _dig(page, "attachments", "markets"),
                    events,
                    sport_allowlist,
                )
                logger.info("\n[Step 2/3] Extracting picks...")
                self.picks = extract_picks(
                    session, self.config, events, sport_allowlist
                )

            if report and stage_timer:
                with stage_timer(report, "download"):
                    _download()
            else:
                _download()

            logger.info("\n[Step 3/3] Saving to file...")
            self.scraped_at = datetime.now(timezone.utc)
            grouped = group_picks_by_sport(self.picks)
            lines_grouped = group_game_lines_by_sport(self.game_lines)
            self.output_paths = []

            def _save_and_load() -> None:
                sports = sorted(set(grouped) | set(lines_grouped))
                if not sports:
                    fallback = "NBA"
                    if sport_allowlist:
                        fallback = sorted(sport_allowlist)[0]
                    path = resolve_output_path(fallback)
                    save_picks([], path)
                    self._load_sport_to_supabase(fallback, [])
                    self.output_paths.append(path)
                else:
                    for sport in sports:
                        path = resolve_output_path(sport)
                        save_picks(
                            grouped.get(sport, []),
                            path,
                            game_lines=lines_grouped.get(sport, []),
                        )
                        self._load_sport_to_supabase(
                            sport, grouped.get(sport, [])
                        )
                        self.output_paths.append(path)

            if report and stage_timer:
                with stage_timer(report, "upsert"):
                    _save_and_load()
            else:
                _save_and_load()

            if report:
                report.mark_json(
                    ok=True, rows=len(self.picks) + len(self.game_lines)
                )
                report.mark_db(ok=not self._db_failed, rows=self._db_rows)
                report.set_stage("total", sum(report.stages_s.values()))

            logger.info("=" * 70)
            if self._db_failed:
                logger.error(
                    f"JSON saved ({len(self.picks)} picks, "
                    f"{len(self.game_lines)} game lines) but Supabase load failed"
                )
            else:
                logger.info(
                    f"✓ SUCCESS: {len(self.picks)} picks and "
                    f"{len(self.game_lines)} game lines saved across "
                    f"{len(self.output_paths)} file(s)"
                )
            logger.info("=" * 70)
            return report.log_and_exit_code() if report else (1 if self._db_failed else 0)

        except Exception as e:
            logger.error("=" * 70)
            logger.error(f"✗ FAILED: {type(e).__name__}: {e}")
            logger.error("=" * 70)
            if report:
                report.mark_json(ok=False)
                report.error = str(e)
                return report.log_and_exit_code()
            raise


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    raise SystemExit(FanDuelScraper().run())
