"""Guest Arcadia access for the Pinnacle scrapers.

Discovery still uses one Chrome so the guest API key is whatever the site
issued for that session. Game payloads then come from HTTP. The browser
performance-log path remains as a per-game fallback and must keep bodies
across polls: Chrome clears that log on every read.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

ARCADIA_ORIGIN = "https://guest.api.arcadia.pinnacle.com/0.1"
_GUEST_HEADER_NAMES = ("x-api-key", "x-device-uuid")
_RETRY_STATUSES = (429, 500, 502, 503, 504)


@dataclass
class MatchupCapture:
    straight: list[dict[str, Any]] = field(default_factory=list)
    related: list[dict[str, Any]] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)

    @property
    def ready(self) -> bool:
        return bool(self.straight) and bool(self.related)


@dataclass
class MatchupFetch:
    matchup_id: str
    straight: list[dict[str, Any]] | None
    related: list[dict[str, Any]] | None
    error: str | None
    latencies_s: list[float] = field(default_factory=list)


@dataclass
class FetchBatch:
    results: list[MatchupFetch]
    requests: int
    rate_limits: int
    latencies_s: list[float]


@dataclass
class CollectStats:
    mode: str
    http_ok: int
    http_fallback: int
    requests: int
    rate_limits: int
    latencies_s: list[float]
    parse_s: float


def classify_arcadia_path(url: str, matchup_id: str) -> str | None:
    """Return ``straight`` or ``related`` for one matchup, else None.

    ``/markets/related/straight`` contains the word "related" but is not the
    related-markets payload. Match the straight path first.
    """
    path = urlparse(url).path.replace("//", "/")
    if f"/matchups/{matchup_id}/markets/related/straight" in path:
        return "straight"
    if f"/matchups/{matchup_id}/related" in path:
        return "related"
    return None


def absorb_matchup_bodies(
    state: MatchupCapture,
    finished: dict[str, str],
    matchup_id: str,
    get_body: Callable[[str], Any],
) -> None:
    """Merge newly finished Arcadia responses into ``state``.

    A body that cannot be read (``None``) stays eligible for the next poll.
    Request ids already stored are not fetched again.
    """
    for request_id, url in finished.items():
        if request_id in state.seen:
            continue
        kind = classify_arcadia_path(url, matchup_id)
        if kind is None:
            state.seen.add(request_id)
            continue
        data = get_body(request_id)
        if data is None:
            continue
        state.seen.add(request_id)
        if not isinstance(data, list):
            continue
        rows = [row for row in data if isinstance(row, dict)]
        if not rows:
            continue
        if kind == "straight":
            state.straight = rows
        else:
            state.related = rows


def guest_headers_from_mapping(headers: dict[str, Any] | None) -> dict[str, str]:
    """Keep the guest Arcadia credential headers. Drop cookies and auth."""
    found: dict[str, str] = {}
    for key, value in (headers or {}).items():
        name = str(key).lower()
        if name in _GUEST_HEADER_NAMES and value:
            found[name] = str(value)
    return found


def remember_guest_headers(store: dict[str, str], headers: dict[str, Any] | None) -> None:
    store.update(guest_headers_from_mapping(headers))


def build_guest_session(guest_headers: dict[str, str]) -> requests.Session:
    if not guest_headers.get("x-api-key"):
        raise ValueError("guest Arcadia session requires x-api-key")
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        status=2,
        backoff_factor=0.3,
        status_forcelist=_RETRY_STATUSES,
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
        # A long Retry-After would hold the slate past the next scrape.
        retry_after_max=2,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=2)
    session = requests.Session()
    session.mount("https://", adapter)
    session.headers["Accept"] = "application/json"
    session.headers["Origin"] = "https://www.pinnacle.com"
    session.headers["Referer"] = "https://www.pinnacle.com/"
    session.headers["User-Agent"] = "Mozilla/5.0"
    session.headers["X-API-Key"] = guest_headers["x-api-key"]
    device = guest_headers.get("x-device-uuid")
    if device:
        session.headers["X-Device-UUID"] = device
    return session


def _json_list(session: Any, url: str, timeout: tuple[float, float], latencies: list[float]) -> list:
    started = time.perf_counter()
    try:
        response = session.get(url, timeout=timeout)
    finally:
        latencies.append(time.perf_counter() - started)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("arcadia payload was not a list")
    return payload


def fetch_matchup(session: Any, matchup_id: str, timeout: tuple[float, float] = (5.0, 20.0)) -> MatchupFetch:
    """GET straight and related payloads for one numeric matchup id."""
    latencies: list[float] = []
    matchup_id = str(matchup_id)
    if not matchup_id.isdigit():
        return MatchupFetch(matchup_id, None, None, "invalid_matchup_id", latencies)
    try:
        straight = _json_list(
            session,
            f"{ARCADIA_ORIGIN}/matchups/{matchup_id}/markets/related/straight",
            timeout,
            latencies,
        )
        related = _json_list(
            session,
            f"{ARCADIA_ORIGIN}/matchups/{matchup_id}/related",
            timeout,
            latencies,
        )
    except requests.HTTPError as exc:
        response = getattr(exc, "response", None)
        code = getattr(response, "status_code", 0) or 0
        return MatchupFetch(matchup_id, None, None, f"http_{code}", latencies)
    except requests.RequestException:
        return MatchupFetch(matchup_id, None, None, "network_error", latencies)
    except ValueError:
        return MatchupFetch(matchup_id, None, None, "invalid_json", latencies)
    return MatchupFetch(matchup_id, straight, related, None, latencies)


def http_concurrency(n_games: int) -> int:
    raw = os.environ.get("PINNACLE_HTTP_CONCURRENCY", "8").strip()
    try:
        configured = max(1, int(raw))
    except ValueError:
        configured = 8
    return min(configured, max(1, n_games))


def fetch_matchups(
    matchup_ids: list[str],
    guest_headers: dict[str, str],
    *,
    workers: int | None = None,
    timeout: tuple[float, float] = (5.0, 20.0),
) -> FetchBatch:
    """Fetch many matchups. One Session per worker; results keep input order."""
    if not matchup_ids:
        return FetchBatch([], 0, 0, [])
    pool_size = workers if workers is not None else http_concurrency(len(matchup_ids))
    pool_size = max(1, min(pool_size, len(matchup_ids)))

    def one(matchup_id: str) -> MatchupFetch:
        session = build_guest_session(guest_headers)
        try:
            return fetch_matchup(session, matchup_id, timeout=timeout)
        finally:
            session.close()

    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        results = list(pool.map(one, matchup_ids))
    latencies = [sample for result in results for sample in result.latencies_s]
    rate_limits = sum(1 for result in results if result.error == "http_429")
    return FetchBatch(
        results=results,
        requests=len(latencies),
        rate_limits=rate_limits,
        latencies_s=latencies,
    )


def _participants_from_slug(slug: str | None) -> list[str]:
    if not slug or "-vs-" not in slug.lower():
        return []
    away, home = re.split(r"-vs-", slug, maxsplit=1, flags=re.IGNORECASE)
    return [part.replace("-", " ").title() for part in (away, home)]


def _describe_matchup(
    raw_markets: list[dict[str, Any]],
    matchup_id: str,
    slug: str | None,
) -> tuple[str, list[str], str | None]:
    label = slug.replace("-", " ").title().replace(" Vs ", " vs ") if slug else ""
    parts = _participants_from_slug(slug)
    start_time: str | None = None
    try:
        mid_int = int(matchup_id)
    except (TypeError, ValueError):
        return label, parts, None
    for market in raw_markets:
        if market.get("type") != "matchup":
            continue
        try:
            if int(market.get("id")) != mid_int:
                continue
        except (TypeError, ValueError):
            continue
        ordered = sorted(
            [
                participant
                for participant in (market.get("participants") or [])
                if isinstance(participant, dict) and participant.get("name")
            ],
            key=lambda participant: (
                0 if participant.get("alignment") == "away" else 1,
                participant.get("order") if participant.get("order") is not None else 99,
            ),
        )
        names = [str(participant["name"]) for participant in ordered]
        if len(names) >= 2:
            parts = names
            label = f"{names[0]} vs {names[1]}"
        started = market.get("startTime")
        if isinstance(started, str) and started:
            start_time = started
        break
    return label, parts, start_time


def build_game_record(
    scraper: Any,
    *,
    game_url: str,
    current_url: str,
    matchup_id: str,
    slug: str | None,
    straight: list[dict[str, Any]],
    raw_markets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Shape one game the way the Selenium scrapers already persist it."""
    props = scraper.props_from_arcadia_arrays(straight, raw_markets)
    label, parts, start_time = _describe_matchup(raw_markets, matchup_id, slug)
    team_markets = scraper.team_markets_from_arcadia_arrays(
        straight, raw_markets, matchup_id, parts
    )
    parsed = urlparse(current_url or game_url)
    return {
        "matchup_id": int(matchup_id),
        "source_url": current_url or game_url,
        "path": parsed.path,
        "league": scraper.league.upper(),
        "start_time": start_time,
        "label": label,
        "participants": parts,
        "props": props,
        "team_markets": team_markets,
    }


def latency_percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil((pct / 100) * len(ordered)) - 1
    return ordered[min(max(rank, 0), len(ordered) - 1)]


def _http_enabled() -> bool:
    return os.environ.get("PINNACLE_HTTP", "1").strip().lower() not in {"0", "false", "no"}


def _browser_games(scraper: Any, urls: list[str]) -> list[dict[str, Any]]:
    if len(urls) <= 1 or scraper.parallel_workers <= 1:
        return scraper._scrape_games_sequential(urls)
    workers = scraper._effective_parallel_workers(len(urls))
    scraper._last_effective_parallel = workers
    print(
        f"[{scraper.league}] scraping {len(urls)} game(s) in Chrome with {workers} worker(s)…",
        flush=True,
    )
    return scraper._scrape_games_parallel(urls)


def collect_games(
    scraper: Any,
    urls: list[str],
    *,
    guest_headers: dict[str, str],
    parse_url: Callable[[str], tuple[str, str | None]],
    fetcher: Callable[..., FetchBatch] = fetch_matchups,
) -> tuple[list[dict[str, Any]], CollectStats]:
    """Fill ``urls`` from guest HTTP, then browser-fetch only the misses."""
    merged: list[dict[str, Any] | None] = [None] * len(urls)
    http_ok = 0
    requests_made = 0
    rate_limits = 0
    latencies: list[float] = []
    parse_s = 0.0
    failed: list[str] = []
    use_http = _http_enabled() and bool(guest_headers.get("x-api-key"))

    if use_http:
        parsed = [parse_url(url) for url in urls]
        ids = [mid for mid, _slug in parsed if mid]
        print(
            f"[{scraper.league}] Collected {len(urls)} game URL(s); "
            f"fetching Arcadia with {http_concurrency(len(ids))} HTTP worker(s)…",
            flush=True,
        )
        batch = fetcher(ids, guest_headers, workers=http_concurrency(len(ids)))
        requests_made = batch.requests
        rate_limits = batch.rate_limits
        latencies = list(batch.latencies_s)
        by_id = {result.matchup_id: result for result in batch.results}
        for index, (url, (mid, slug)) in enumerate(zip(urls, parsed)):
            result = by_id.get(mid)
            if (
                result is None
                or result.error
                or not result.straight
                or not result.related
            ):
                if result is not None and result.error:
                    logger.warning(
                        "pinnacle http matchup %s failed: %s",
                        mid,
                        result.error,
                    )
                failed.append(url)
                continue
            started = time.perf_counter()
            merged[index] = build_game_record(
                scraper,
                game_url=url,
                current_url=url,
                matchup_id=mid,
                slug=slug,
                straight=result.straight,
                raw_markets=result.related,
            )
            parse_s += time.perf_counter() - started
            http_ok += 1
    else:
        failed = list(urls)
        if urls:
            print(
                f"[{scraper.league}] Collected {len(urls)} game URL(s); "
                "guest HTTP unavailable, scraping in Chrome…",
                flush=True,
            )

    if failed:
        if use_http:
            print(
                f"[{scraper.league}] HTTP missed {len(failed)} game(s); browser fallback…",
                flush=True,
            )
        browser_games = _browser_games(scraper, failed)
        positions = {url: index for index, url in enumerate(urls)}
        for url, game in zip(failed, browser_games):
            merged[positions[url]] = game

    for index, url in enumerate(urls):
        if merged[index] is None:
            mid, slug = parse_url(url)
            merged[index] = {
                "matchup_id": int(mid) if str(mid).isdigit() else None,
                "source_url": url,
                "slug": slug,
                "error": "no pinnacle payload",
                "props": [],
                "team_markets": {},
                "league": scraper.league.upper(),
            }

    if not use_http:
        mode = "browser"
    elif failed:
        mode = "mixed"
    else:
        mode = "http"
    stats = CollectStats(
        mode=mode,
        http_ok=http_ok,
        http_fallback=len(failed) if use_http else 0,
        requests=requests_made,
        rate_limits=rate_limits,
        latencies_s=latencies,
        parse_s=parse_s,
    )
    return [game for game in merged if game is not None], stats
