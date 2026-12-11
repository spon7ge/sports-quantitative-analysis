"""
DraftKings Sportsbook prop odds scraper — NBA edition.

Fetches NBA player props and full-game team lines (moneyline, spread, total)
from the DraftKings Sportsbook API and exports clean JSON.

Includes detailed logging at each step to make debugging easy.

Usage:

    python -m src.scrapers.nba.nba_draftking

Environment variables:

    DK_OUTPUT: Override default output path (must end in .parquet);
               sport slug is appended when saving multiple leagues
    DK_EVENT_GROUP: Override the NBA event group id (default: 42648)
    DK_LEAGUE_PAGE: Override the NBA sportsbook page used to discover prop tabs
    DK_MAX_SUBCATEGORIES: Only scrape the first N prop subcategories (debugging)
    DK_DUMP_RAW: Set to 1 to write raw API payloads under <output_dir>/raw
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
from curl_cffi.requests import Session as CurlSession
from curl_cffi.requests.exceptions import RequestException as CurlRequestException

try:
    from src.scrapers.stage_report import retry_after_seconds
except ImportError:  # loose script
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
except ImportError:  # python nba_draftking.py from this directory
    from paths import ensure_repo_on_path

_ROOT = str(ensure_repo_on_path(__file__))
from src.scrapers.game_clock import game_has_started  # noqa: E402

_BOOK_DIR = os.path.join(_ROOT, "data", "props", "draftkings")
_DEFAULT_OUTPUT_DIR = os.path.join(_BOOK_DIR, "nba")
_OUTPUT_TZ = ZoneInfo("America/Los_Angeles")
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

_DEFAULT_CONFIG: dict[str, Any] = {
    "sport_allowlist": ["NBA"],
    # DraftKings groups a whole league under one event group; 42648 is NBA.
    "dk_event_group": "42648",
    "dk_league_page": "https://sportsbook.draftkings.com/leagues/basketball/nba",
    # Nash controldata BFF (v5 eventgroups on sportsbook-nash-usnj is dead / 403).
    "dk_api_base": (
        "https://sportsbook-nash.draftkings.com/sites/US-SB/api/sportscontent/controldata"
    ),
    # Explicit pregame prop tab titles (exact, case-insensitive). Avoids substring
    # matches like "prop" → Live Player Props or "point" → 1st Point.
    "dk_subcategory_names": [
        "Points",
        "Threes",
        "Rebounds",
        "Assists",
        "Pts + Reb + Ast",
        "Pts + Reb",
        "Pts + Ast",
        "Reb + Ast",
        "Steals",
        "Blocks",
        "Turnovers",
        "Steals + Blocks",
    ],
    # Legacy substring allowlist (used only when dk_subcategory_names is empty).
    "dk_category_allowlist": [],
    "dk_request_delay": 0.0,
    "dk_concurrency": 8,
    "dk_max_retries": 3,
    "dk_timeout": 30,
    "headers": {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.7778.280 Safari/537.36"
        ),
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://sportsbook.draftkings.com/",
        "Origin": "https://sportsbook.draftkings.com",
    },
}

_BASE_PARAMS: dict[str, str] = {"format": "json"}

# "Yes" on a milestone market is the same wager as over 0.5, so mapping
# yes/no onto over/under makes DraftKings rows directly comparable to Underdog rows.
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
# Player tabs are named "Points", so only bare game totals match.
_GAME_MARKET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"money\s*line|\bspread\b|handicap|point\s+spread"),
    re.compile(r"^(?:alternate\s+)?(?:total\s+points|game\s+total)(?:\s*\([^)]*\))?$"),
    re.compile(r"team\s+total|over/under"),
    re.compile(r"\bto\s+win\b|winning\s+margin|\bseries\b|\bdraw\b"),
    re.compile(r"\bquarter\b|\b1st\s+half\b|\bfirst\s+half\b|\bhalftime\b"),
    re.compile(r"both\s+teams|either\s+team|\brace\s+to\b|\bmargin\b"),
)

# Full-game names on the Game Lines tab. Alternates and period boards stay out.
_PERIOD_MARKET = re.compile(
    r"\bquarter\b|\b1st\s+half\b|\bfirst\s+half\b|"
    r"\b2nd\s+half\b|\bsecond\s+half\b|\bhalftime\b"
)
_TEAM_LINE_NAMES = {
    "moneyline": "moneyline",
    "spread": "spread",
    "point spread": "spread",
    "total": "total",
    "total points": "total",
}

_TEAM_SPLIT = re.compile(r"\s+(?:@|v|vs\.?|at)\s+", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# DraftKings sends American odds as display strings, sometimes with a unicode minus.
_MINUS_CHARS = str.maketrans({"−": "-", "–": "-", "—": "-"})

_DUMP_RAW = os.environ.get("DK_DUMP_RAW", "").strip().lower() in ("1", "true", "yes")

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
    """One scheduled game, used to attach event context to each offer."""

    event_id: str
    name: str
    start_time: str | None
    competition: str

@dataclass
class Subcategory:
    """One prop tab to fetch (category + subcategory pair)."""

    category_id: str
    subcategory_id: str
    category_name: str
    name: str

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

    source: str = "DraftKings Sportsbook"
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

    group = os.environ.get("DK_EVENT_GROUP", "").strip()
    if group:
        logger.info(f"Overriding event group from DK_EVENT_GROUP: {group}")
        cfg["dk_event_group"] = group

    page = os.environ.get("DK_LEAGUE_PAGE", "").strip()
    if page:
        logger.info(f"Overriding league page from DK_LEAGUE_PAGE: {page}")
        cfg["dk_league_page"] = page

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
    """Yield dict records from a DraftKings collection, which may be a dict or a list."""
    if isinstance(node, dict):
        values: Any = node.values()
    elif isinstance(node, list):
        values = node
    else:
        return
    for value in values:
        if isinstance(value, dict):
            yield value

def _iter_offers(node: Any) -> Iterator[dict[str, Any]]:
    """
    Yield offers from a subcategory's ``offers`` field.

    DraftKings nests offers one level deeper than everything else — ``offers`` is a
    list of lists, one inner list per event — so this flattens arbitrarily.
    """
    if isinstance(node, dict):
        node = list(node.values())
    if not isinstance(node, list):
        return
    for item in node:
        if isinstance(item, dict):
            yield item
        elif isinstance(item, list):
            yield from _iter_offers(item)

def _to_float(value: Any) -> float | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, str):
            value = value.translate(_MINUS_CHARS).replace(",", "").replace("+", "").strip()
            if not value:
                return None
        return float(value)
    except (TypeError, ValueError):
        return None

def _first_number(text: str) -> float | None:
    match = _NUMBER.search((text or "").translate(_MINUS_CHARS))
    return float(match.group()) if match else None

def _maybe_dump(payload: dict[str, Any], name: str) -> None:
    """Write a raw payload to disk when DK_DUMP_RAW is set."""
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

# Akamai (AkamaiGHost) 403s the requests/curl TLS fingerprint on the Nash
# markets API. A Chrome impersonation profile is what returns JSON.
_REQUEST_ERRORS = (requests.RequestException, CurlRequestException)
_FETCH_ERRORS = (*_REQUEST_ERRORS, ValueError)


def build_session(headers: dict[str, str]) -> CurlSession:
    session = CurlSession(impersonate="chrome")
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
    GET a DraftKings endpoint and return parsed JSON, retrying transient failures.

    Raises:
        requests.RequestException: On HTTP error after the final attempt
        ValueError: On invalid JSON after the final attempt
    """
    logger.info(f"Fetching {label}: {url}")
    last_error: Exception | None = None

    for attempt in range(1, max(1, max_retries) + 1):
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
        except _FETCH_ERRORS as e:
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


def fetch_text(
    session: requests.Session,
    url: str,
    *,
    timeout: int,
    max_retries: int,
    label: str,
) -> str:
    """GET a page and return the response body, retrying transient failures."""
    logger.info(f"Fetching {label}: {url}")
    last_error: Exception | None = None

    for attempt in range(1, max(1, max_retries) + 1):
        try:
            response = session.get(url, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"HTTP {response.status_code} (transient)", response=response
                )
            response.raise_for_status()
            return response.text
        except _REQUEST_ERRORS as e:
            last_error = e
            if attempt >= max(1, max_retries):
                break
            backoff = 2 ** (attempt - 1)
            logger.warning(
                f"{label}: attempt {attempt}/{max_retries} failed ({e}); retrying in {backoff}s"
            )
            time.sleep(backoff)

    logger.error(f"{label}: giving up after {max_retries} attempt(s): {last_error}")
    assert last_error is not None
    raise last_error


def _extract_nav_root(html: str) -> dict[str, Any]:
    """Pull the inlined sportsbook nav tree from the league HTML page."""
    marker = '{"id":"NavRoot"'
    start = html.find(marker)
    if start < 0:
        alt = html.find('"id":"NavRoot"')
        if alt < 0:
            raise ValueError("NavRoot not found in league page HTML")
        start = html.rfind("{", 0, alt)
    depth = 0
    for index, char in enumerate(html[start:], start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                parsed = json.loads(html[start : index + 1])
                if not isinstance(parsed, dict):
                    raise ValueError("NavRoot JSON is not an object")
                return parsed
    raise ValueError("NavRoot JSON unterminated")


_LIVE_OR_FIRST_RE = re.compile(
    r"\blive\b|\b1st\b|\bfirst\b|\bearly\s+exit\b",
    re.IGNORECASE,
)


def subcategory_allowed(
    *,
    category_name: str,
    name: str,
    names: list[str] | None = None,
    allow: list[str] | None = None,
) -> bool:
    """True when a nav tab should be fetched (explicit names preferred)."""
    hay = f"{category_name} {name}".lower()
    if _LIVE_OR_FIRST_RE.search(hay):
        return False
    name_set = {str(n).strip().lower() for n in (names or []) if str(n).strip()}
    if name_set:
        return name.strip().lower() in name_set
    allow_l = [str(token).lower() for token in (allow or []) if str(token).strip()]
    if not allow_l:
        return True
    return any(token in hay for token in allow_l)


def subcategories_from_nav(
    html: str,
    allow: list[str] | None = None,
    *,
    names: list[str] | None = None,
) -> list[Subcategory]:
    """
    Walk the league nav tree and keep player-prop tabs.

    Prefer ``names`` (exact subcategory titles). Legacy ``allow`` is substring match
    on category/title. Live / first-event tabs are always excluded.
    Duplicate subcategory ids keep the first occurrence.
    """
    nav = _extract_nav_root(html)
    allow_l = [str(token).lower() for token in (allow or []) if str(token).strip()]
    name_list = list(names or [])
    seen: set[str] = set()
    subcategories: list[Subcategory] = []

    def walk(node: dict[str, Any], category_name: str) -> None:
        title = str(node.get("title") or "")
        seo = str(node.get("seoId") or "")
        params = node.get("parameters") if isinstance(node.get("parameters"), dict) else {}
        next_category = category_name
        # Folder nodes (no subcategoryId) become the category label for children.
        if not params.get("subcategoryId") and title:
            next_category = title

        subcategory_id = str(params.get("subcategoryId") or "")
        category_id = str(params.get("categoryId") or "")
        tags = {str(tag).lower() for tag in (node.get("tags") or [])}
        if (
            subcategory_id
            and category_id
            and subcategory_id not in seen
            and "playerprops" in tags
            and subcategory_allowed(
                category_name=next_category or title,
                name=title,
                names=name_list,
                allow=allow_l,
            )
        ):
            seen.add(subcategory_id)
            subcategories.append(
                Subcategory(
                    category_id=category_id,
                    subcategory_id=subcategory_id,
                    category_name=next_category or title,
                    name=title,
                )
            )

        for child in node.get("children") or []:
            if isinstance(child, dict):
                walk(child, next_category)

    walk(nav, "")
    return subcategories


def game_line_subcategory_from_nav(html: str) -> Subcategory | None:
    """Return the full-game Game Lines tab. Player-prop discovery leaves it out."""
    nav = _extract_nav_root(html)
    found: list[tuple[bool, Subcategory]] = []

    def walk(node: dict[str, Any], category_name: str) -> None:
        title = str(node.get("title") or "")
        params = node.get("parameters") if isinstance(node.get("parameters"), dict) else {}
        next_category = category_name
        if not params.get("subcategoryId") and title:
            next_category = title
        subcategory_id = str(params.get("subcategoryId") or "")
        category_id = str(params.get("categoryId") or "")
        tags = {str(tag).lower() for tag in (node.get("tags") or [])}
        if subcategory_id and category_id and title.strip().lower() == "game lines":
            found.append(
                (
                    "primarymarket" in tags,
                    Subcategory(
                        category_id=category_id,
                        subcategory_id=subcategory_id,
                        category_name=next_category or title,
                        name=title,
                    ),
                )
            )
        for child in node.get("children") or []:
            if isinstance(child, dict):
                walk(child, next_category)

    walk(nav, "")
    if not found:
        return None
    found.sort(key=lambda item: not item[0])
    return found[0][1]


def _selection_player(selection: dict[str, Any]) -> str:
    """Prefer the SEO player name; fall back to the display name."""
    for participant in selection.get("participants") or []:
        if not isinstance(participant, dict):
            continue
        if str(participant.get("type") or "").lower() not in ("", "player"):
            continue
        name = str(participant.get("seoIdentifier") or participant.get("name") or "").strip()
        if name:
            return name
    return ""


def payload_to_offers(
    payload: dict[str, Any],
    *,
    competition: str = "NBA",
) -> tuple[list[dict[str, Any]], dict[str, Event]]:
    """Flatten a Nash markets payload into the offer/outcome shape extract_offer_picks expects."""
    events: dict[str, Event] = {}
    for rec in payload.get("events") or []:
        if not isinstance(rec, dict):
            continue
        event_id = rec.get("id") or rec.get("eventId")
        if not event_id:
            continue
        events[str(event_id)] = Event(
            event_id=str(event_id),
            name=str(rec.get("name") or ""),
            start_time=rec.get("startEventDate") or rec.get("startDate") or rec.get("eventDate"),
            competition=competition,
        )

    by_market: dict[str, list[dict[str, Any]]] = {}
    for selection in payload.get("selections") or []:
        if not isinstance(selection, dict):
            continue
        market_id = str(selection.get("marketId") or "")
        if market_id:
            by_market.setdefault(market_id, []).append(selection)

    offers: list[dict[str, Any]] = []
    for market in payload.get("markets") or []:
        if not isinstance(market, dict):
            continue
        market_id = str(market.get("id") or "")
        outcomes: list[dict[str, Any]] = []
        for selection in by_market.get(market_id, []):
            odds = selection.get("displayOdds") if isinstance(selection.get("displayOdds"), dict) else {}
            outcomes.append(
                {
                    "label": str(selection.get("label") or ""),
                    "line": (
                        selection.get("milestoneValue")
                        if selection.get("milestoneValue") is not None
                        else selection.get("points")
                    ),
                    "oddsAmerican": odds.get("american"),
                    "oddsDecimal": odds.get("decimal") or selection.get("trueOdds"),
                    "participant": _selection_player(selection),
                }
            )
        offers.append(
            {
                "label": str(market.get("name") or ""),
                "eventId": str(market.get("eventId") or ""),
                "outcomes": outcomes,
                "isOpen": True,
            }
        )
    return offers, events


def fetch_league(
    session: requests.Session,
    cfg: dict[str, Any],
) -> tuple[dict[str, Event], list[Subcategory], Subcategory | None]:
    """
    Discover NBA prop tabs and the Game Lines tab from the league page.

    Events are filled in later from each subcategory markets payload.
    The subcategory cap applies only to prop tabs.
    """
    page = str(cfg.get("dk_league_page") or _DEFAULT_CONFIG["dk_league_page"])
    html = fetch_text(
        session,
        page,
        timeout=int(cfg.get("dk_timeout", 30)),
        max_retries=int(cfg.get("dk_max_retries", 3)),
        label="NBA league page",
    )
    names = [str(c) for c in (cfg.get("dk_subcategory_names") or [])]
    allow = [str(c).lower() for c in (cfg.get("dk_category_allowlist") or [])]
    subcategories = subcategories_from_nav(html, allow, names=names or None)
    game_lines = game_line_subcategory_from_nav(html)
    game_label = game_lines.subcategory_id if game_lines else "missing"

    logger.info(
        "League nav: events=0 (loaded with markets), "
        f"prop subcategories={len(subcategories)}, game_lines={game_label}"
    )

    cap = os.environ.get("DK_MAX_SUBCATEGORIES", "").strip()
    if cap.isdigit() and int(cap) > 0:
        logger.info(
            f"DK_MAX_SUBCATEGORIES set — limiting to first {cap} subcategory(ies)"
        )
        subcategories = subcategories[: int(cap)]

    return {}, subcategories, game_lines


def fetch_event_group(
    session: requests.Session,
    cfg: dict[str, Any],
) -> tuple[dict[str, Event], list[Subcategory]]:
    """Discover NBA prop tabs from the league page nav tree."""
    events, subcategories, _game_lines = fetch_league(session, cfg)
    return events, subcategories


def _without_started_offers(
    offers: list[dict[str, Any]],
    events: dict[str, Event],
    raw_events: Any,
) -> tuple[list[dict[str, Any]], dict[str, Event]]:
    """Drop offers for games that have already started."""
    status_by_id: dict[str, object] = {}
    for rec in raw_events or []:
        if not isinstance(rec, dict):
            continue
        event_id = str(rec.get("id") or rec.get("eventId") or "")
        if not event_id:
            continue
        status_by_id[event_id] = rec.get("eventStatus") or rec.get("status") or rec.get("state")
    started = {
        event_id
        for event_id, event in events.items()
        if game_has_started(event.start_time, status=status_by_id.get(event_id))
    }
    if not started:
        return offers, events
    logger.info("Skipping %s DraftKings game(s) that already started", len(started))
    kept_offers = [
        offer for offer in offers if str(offer.get("eventId") or "") not in started
    ]
    kept_events = {
        event_id: event for event_id, event in events.items() if event_id not in started
    }
    return kept_offers, kept_events


def fetch_subcategory_offers(
    session: requests.Session,
    cfg: dict[str, Any],
    sub: Subcategory,
    events: dict[str, Event] | None = None,
) -> list[dict[str, Any]]:
    """Fetch every offer under one prop subcategory from the Nash markets API."""
    group_id = str(cfg.get("dk_event_group") or "42648")
    url = (
        f"{str(cfg['dk_api_base']).rstrip('/')}/league/leagueSubcategory/v1/markets"
    )
    params = {
        "isBatchable": "false",
        "templateVars": f"{group_id},{sub.subcategory_id}",
        "eventsQuery": (
            f"$filter=leagueId eq '{group_id}' AND "
            f"clientMetadata/Subcategories/any(s: s/Id eq '{sub.subcategory_id}')"
        ),
        "marketsQuery": (
            f"$filter=clientMetadata/subCategoryId eq '{sub.subcategory_id}' "
            f"AND tags/all(t: t ne 'SportcastBetBuilder')"
        ),
        "include": "Events",
        "entity": "events",
    }
    try:
        payload = fetch_json(
            session,
            url,
            params,
            timeout=int(cfg.get("dk_timeout", 30)),
            max_retries=int(cfg.get("dk_max_retries", 3)),
            label=f"subcategory {sub.category_name}/{sub.name}",
        )
    except _FETCH_ERRORS as e:
        logger.warning(f"subcategory {sub.name!r} unavailable ({e}); continuing")
        return []

    _maybe_dump(payload, f"sub_{sub.category_id}_{sub.subcategory_id}")
    offers, payload_events = payload_to_offers(payload, competition="NBA")
    offers, payload_events = _without_started_offers(
        offers, payload_events, payload.get("events")
    )
    if events is not None:
        events.update(payload_events)

    delay = float(cfg.get("dk_request_delay", 0) or 0)
    if delay:
        time.sleep(delay)
    return offers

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

def is_game_market(market_name: str) -> bool:
    """True for game-level markets (moneyline, totals, quarters) rather than props."""
    lowered = (market_name or "").lower()
    return any(pattern.search(lowered) for pattern in _GAME_MARKET_PATTERNS)

def resolve_stat(offer_label: str, sub: Subcategory) -> str | None:
    """
    Resolve the canonical stat for an offer.

    DraftKings names the stat on the subcategory ("Points") and uses the offer
    label for the player, so the subcategory wins; the offer label is only a fallback
    for tabs whose name is generic ("Player Props").
    """
    return match_stat(sub.name) or match_stat(offer_label) or match_stat(sub.category_name)

def parse_outcome_selection(label: str, line: Any) -> tuple[str, float | None]:
    """
    Derive (choice, stat_value) from an outcome.

    An empty choice means the outcome names a player instead of a side, which is how
    DraftKings models player-listed markets such as "First Basket".
    """
    text = (label or "").strip()
    lowered = text.lower()
    numeric_line = _to_float(line)

    if lowered in ("yes", "no"):
        # A yes/no prop is a 0.5 line: "yes" pays if the player records at least one.
        return _CHOICE_MAP[lowered], numeric_line if numeric_line is not None else 0.5

    for token in ("over", "under"):
        if lowered.startswith(token):
            value = _first_number(text)
            return _CHOICE_MAP[token], value if value is not None else numeric_line

    # "28+" style alternates: the equivalent line is one half below the threshold.
    threshold = re.match(r"(\d+(?:\.\d+)?)\s*\+", text)
    if threshold:
        return "over", float(threshold.group(1)) - 0.5

    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return "exact", float(text)

    return "", numeric_line

def extract_prices(outcome: dict[str, Any]) -> tuple[int | None, float | None, float | None]:
    """
    Pull (american, decimal, implied_probability) from an outcome.

    The implied probability is vig-inclusive — it is the book's price, not a fair
    probability, so it sits above the true number by roughly the hold.
    """
    american = _to_float(outcome.get("oddsAmerican"))
    if american is None:
        american = _first_number(str(outcome.get("oddsAmericanDisplay") or ""))

    decimal = _to_float(outcome.get("oddsDecimal"))
    if decimal is None:
        decimal = _to_float(outcome.get("oddsDecimalDisplay"))

    american_int = int(american) if american is not None else None
    if decimal is None and american_int is not None:
        decimal = american_to_decimal(american_int)
    if american_int is None and decimal is not None:
        american_int = decimal_to_american(decimal)

    implied = round(1.0 / decimal, 6) if decimal and decimal > 1.0 else None
    return american_int, decimal, implied

def team_names(event_name: str) -> set[str]:
    """Team names from an event title, used to reject team outcomes in prop markets."""
    return {p.strip().lower() for p in _TEAM_SPLIT.split(event_name or "") if p.strip()}

def looks_like_person(name: str, teams: set[str]) -> bool:
    """Reject team names, side labels and other non-player outcome text."""
    cleaned = (name or "").strip()
    if len(cleaned) < 3 or any(c.isdigit() for c in cleaned):
        return False
    if cleaned.lower() in teams:
        return False
    if any(cleaned.lower() in team for team in teams):
        return False
    return 2 <= len(cleaned.split()) <= 5

def is_offer_open(offer: dict[str, Any]) -> bool:
    """
    True when an offer is actually bettable.

    DraftKings carries suspended offers in the payload with stale prices, and signals
    state three different ways depending on endpoint version.
    """
    if offer.get("isSuspended") or offer.get("isSuspendedLive"):
        return False
    if offer.get("isOpen") is False:
        return False
    status = str(offer.get("offerStatus") or offer.get("status") or "").upper()
    return status not in ("SUSPENDED", "CLOSED", "SETTLED", "RESULTED")

def _team_market_kind(market_name: str) -> str | None:
    """Map a full-game board onto moneyline, spread, or total."""
    lowered = (market_name or "").strip().lower()
    if not lowered or "alternate" in lowered or "team total" in lowered:
        return None
    if _PERIOD_MARKET.search(lowered):
        return None
    return _TEAM_LINE_NAMES.get(lowered)

def _game_line_sides(
    offer: dict[str, Any],
    kind: str,
    event: Event,
) -> tuple[list[GameLine], float] | None:
    """Both priced sides of one board, plus how far the prices sit from even."""
    teams = team_names(event.name)
    rows: list[GameLine] = []
    implieds: list[float] = []
    for outcome in _iter_records(offer.get("outcomes")):
        american, _decimal, implied = extract_prices(outcome)
        if american is None or american == 0:
            continue
        label = str(outcome.get("label") or "").strip()
        if kind == "total":
            choice, value = parse_outcome_selection(label, outcome.get("line"))
            if choice not in ("over", "under"):
                continue
            line = value if value is not None else _to_float(outcome.get("line"))
            if line is None:
                continue
            side = choice
            number: float | None = abs(line)
        else:
            if label.lower() not in teams:
                continue
            side = label
            if kind == "moneyline":
                number = None
            else:
                number = _to_float(outcome.get("line"))
                if number is None:
                    number = _first_number(label)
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

def game_lines_from_offers(
    offers: list[dict[str, Any]],
    events: dict[str, Event],
    sport_allowlist: frozenset[str] | None = None,
) -> list[GameLine]:
    """
    Pull each event's main full-game moneyline, spread, and total.

    When more than one full-game board is present, keep the prices closest
    to even, which is the number the other books post as the main line.
    """
    chosen: dict[str, dict[str, tuple[float, int, list[GameLine]]]] = {}
    for offer in offers:
        if not is_offer_open(offer):
            continue
        kind = _team_market_kind(str(offer.get("label") or ""))
        event = events.get(str(offer.get("eventId") or ""))
        if kind is None or event is None:
            continue
        sport_id = (event.competition or "NBA").upper()
        if sport_allowlist is not None and sport_id not in sport_allowlist:
            continue
        built = _game_line_sides(offer, kind, event)
        if built is None:
            continue
        rows, score = built
        name = str(offer.get("label") or "").strip().lower()
        name_rank = 0 if name in _TEAM_LINE_NAMES else 1
        current = chosen.setdefault(event.event_id, {}).get(kind)
        if current is None or (score, name_rank) < (current[0], current[1]):
            chosen[event.event_id][kind] = (score, name_rank, rows)

    out: list[GameLine] = []
    for event in events.values():
        boards = chosen.get(event.event_id) or {}
        for kind in ("moneyline", "spread", "total"):
            board = boards.get(kind)
            if board is not None:
                out.extend(board[2])
    logger.info(
        f"Extracted {len(out)} full-game team line(s) from {len(events)} event(s)"
    )
    return out

def extract_game_lines(
    payload: dict[str, Any],
    sport_allowlist: frozenset[str] | None = None,
) -> list[GameLine]:
    """Flatten a Nash Game Lines payload into full-game team lines."""
    offers, events = payload_to_offers(payload, competition="NBA")
    return game_lines_from_offers(offers, events, sport_allowlist)

def extract_offer_picks(
    offers: list[dict[str, Any]],
    sub: Subcategory,
    events: dict[str, Event],
    fetched_at: str,
    counters: dict[str, int],
    unmatched: set[str],
    sport_allowlist: frozenset[str] | None,
) -> list[Pick]:
    """Flatten one subcategory's offers into individual picks."""
    picks: list[Pick] = []

    for offer in offers:
        offer_label = str(offer.get("label") or "")
        market_name = f"{sub.name} - {offer_label}".strip(" -") or sub.name

        if not is_offer_open(offer):
            counters["suspended_offers"] += 1
            continue
        if is_game_market(sub.name) or is_game_market(offer_label):
            counters["game_markets"] += 1
            continue

        stat_name = resolve_stat(offer_label, sub)
        if not stat_name:
            counters["no_stat"] += 1
            unmatched.add(f"{sub.name} | {offer_label}")
            continue

        event = events.get(str(offer.get("eventId") or ""))
        sport_id = (event.competition if event else "NBA").upper()
        if sport_allowlist is not None and sport_id not in sport_allowlist:
            counters["skipped_sport"] += 1
            continue

        event_name = event.name if event else ""
        teams = team_names(event_name)
        updated_at = offer.get("lastModifiedDate") or fetched_at

        for outcome in _iter_records(offer.get("outcomes")):
            label = str(outcome.get("label") or "")
            choice, stat_value = parse_outcome_selection(label, outcome.get("line"))

            if choice == "exact":
                counters["exact_markets"] += 1
                continue

            participant = str(outcome.get("participant") or "")
            if choice:
                # Side-labelled outcome: the player is named on the outcome when
                # present, else on the offer (a per-player offer).
                full_name = participant or offer_label
            else:
                # Player-listed market: the outcome is the player and the bet is "yes".
                full_name = participant or label
                choice = "over"
                if stat_value is None:
                    stat_value = 0.5

            if not looks_like_person(full_name, teams):
                counters["no_player"] += 1
                continue

            american, decimal, implied = extract_prices(outcome)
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
                    start_time=event.start_time if event else None,
                    sport_id=sport_id,
                )
            )
            counters["added"] += 1

    return picks

def dedupe_picks(picks: list[Pick]) -> list[Pick]:
    """
    Collapse duplicate prices for the same wager.

    Standard and "Alternate" subcategories overlap — over 27.5 points is also
    listed as 2+ — so keep one row per wager, preferring the standard tab's wording.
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
    events: dict[str, Event],
    subcategories: list[Subcategory],
    sport_allowlist: frozenset[str] | None,
) -> list[Pick]:
    """
    Fetch each prop subcategory and flatten it into picks.

    Args:
        events: Events discovered from the event group, keyed by event id
        subcategories: Prop tabs to fetch
        sport_allowlist: Set of sport IDs to keep (None = keep all)

    Returns:
        List of Pick objects
    """
    logger.info(f"Extracting picks from {len(subcategories)} subcategory(ies)...")
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    counters = {
        "added": 0,
        "suspended_offers": 0,
        "game_markets": 0,
        "exact_markets": 0,
        "no_stat": 0,
        "no_player": 0,
        "no_price": 0,
        "skipped_sport": 0,
    }
    unmatched: set[str] = set()
    picks: list[Pick] = []
    counters_lock = threading.Lock()
    events_lock = threading.Lock()
    concurrency = max(1, int(cfg.get("dk_concurrency", 8) or 8))
    logger.info(
        f"Scheduling {len(subcategories)} subcategory request(s) "
        f"with concurrency={concurrency}"
    )

    thread_local = threading.local()

    def _worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = build_session(dict(session.headers))
            thread_local.session = sess
        return sess

    def _one(sub: Subcategory) -> list[Pick]:
        with events_lock:
            offers = fetch_subcategory_offers(_worker_session(), cfg, sub, events)
        if not offers:
            logger.warning(f"subcategory {sub.name!r}: no offers returned")
            return []
        with counters_lock:
            sub_picks = extract_offer_picks(
                offers, sub, events, fetched_at, counters, unmatched, sport_allowlist
            )
        logger.info(
            f"{sub.category_name} / {sub.name}: offers={len(offers)}, "
            f"picks={len(sub_picks)}"
        )
        return sub_picks

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one, sub) for sub in subcategories]
        for fut in as_completed(futures):
            picks.extend(fut.result())

    picks = dedupe_picks(picks)

    logger.info(
        f"Extraction complete: added={counters['added']}, kept={len(picks)}, "
        f"game_markets={counters['game_markets']}, exact={counters['exact_markets']}, "
        f"suspended_offers={counters['suspended_offers']}, "
        f"no_stat={counters['no_stat']}, no_player={counters['no_player']}, "
        f"no_price={counters['no_price']}, skipped_sport={counters['skipped_sport']}"
    )
    if unmatched:
        sample = sorted(unmatched)[:25]
        logger.debug(f"Markets with no stat match ({len(unmatched)} distinct): {sample}")

    return picks

# ============================================================================
# File Export
# ============================================================================

def resolve_output_path(sport: str) -> str:
    """
    Resolve output file path for a single sport.

    Checks:
    1. DK_OUTPUT env var (if .json file) — used as-is for a single sport
    2. Default: data/props/draftkings/{sport}/draftkings_{sport}_YYYY-MM-DD_HHMMSS.json

    Returns:
        Absolute path to output file
    """
    env_path = os.environ.get("DK_OUTPUT", "").strip()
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
            logger.info(f"Using DK_OUTPUT: {expanded}")
            return expanded

    now = datetime.now(_OUTPUT_TZ)
    filename = now.strftime(f"draftkings_{sport_slug}_%Y-%m-%d_%H%M%S.parquet")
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
    """Map DraftKings event group name to odds league slug (nba only)."""
    if sport.strip().upper() == "NBA":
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

class DraftKingsScraper:
    """Main scraper orchestrator."""

    def __init__(self) -> None:
        logger.info("Initializing DraftKingsScraper...")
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
            from src.odds.load_snapshots import load_draftkings_snapshot

            n = load_draftkings_snapshot(
                [p.to_dict() for p in sport_picks],
                league=league,
                scraped_at=self.scraped_at,
            )
            self._db_rows += int(n)
            logger.info(f"Supabase odds.player_props upserted {n} rows ({sport})")
        except Exception as e:
            self._db_failed = True
            logger.error(f"Supabase draftkings load failed (JSON kept): {e}")

    def run(self) -> int:
        """Execute the full scrape pipeline. Returns process exit code."""
        try:
            from src.scrapers.stage_report import StageReport, stage_timer
        except ImportError:
            StageReport = None  # type: ignore[misc, assignment]
            stage_timer = None  # type: ignore[assignment]

        report = StageReport(book="draftking", league="nba") if StageReport else None
        logger.info("=" * 70)
        logger.info("STARTING DRAFTKINGS SCRAPER (NBA)")
        logger.info("=" * 70)

        try:
            logger.info("\n[Step 1/3] Discovering events and prop subcategories...")
            session = build_session(self.config.get("headers", {}))
            sport_allowlist = get_sport_allowlist(self.config)

            def _download() -> None:
                events, subcategories, game_sub = fetch_league(
                    session, self.config
                )
                logger.info("\n[Step 2/3] Extracting picks...")
                self.picks = extract_picks(
                    session, self.config, events, subcategories, sport_allowlist
                )
                if game_sub is None:
                    logger.warning("NBA nav has no Game Lines tab; team lines skipped")
                    self.game_lines = []
                    return
                offers = fetch_subcategory_offers(
                    session, self.config, game_sub, events
                )
                self.game_lines = game_lines_from_offers(
                    offers, events, sport_allowlist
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
    raise SystemExit(DraftKingsScraper().run())
