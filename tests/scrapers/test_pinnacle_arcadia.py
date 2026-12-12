"""Pinnacle Arcadia fetch: split browser logs must not drop odds, and HTTP is primary."""

from __future__ import annotations

import requests

from src.scrapers.nba.nba_pinnacle import PinnacleScraper
from src.scrapers.pinnacle_arcadia import (
    MatchupCapture,
    MatchupFetch,
    absorb_matchup_bodies,
    build_game_record,
    build_guest_session,
    classify_arcadia_path,
    collect_games,
    fetch_matchup,
    guest_headers_from_mapping,
)


STRAIGHT_URL = (
    "https://guest.api.arcadia.pinnacle.com/0.1/matchups/7/markets/related/straight"
)
RELATED_URL = "https://guest.api.arcadia.pinnacle.com/0.1/matchups/7/related"


def test_straight_and_related_paths_are_not_confused() -> None:
    assert classify_arcadia_path(STRAIGHT_URL, "7") == "straight"
    assert classify_arcadia_path(RELATED_URL, "7") == "related"
    assert classify_arcadia_path(
        "https://guest.api.arcadia.pinnacle.com/0.1/leagues/487/matchups",
        "7",
    ) is None


def test_split_performance_log_batches_keep_both_payloads() -> None:
    """Chrome clears the performance log on every read. Bodies seen in an earlier
    poll have to stay available when the other payload arrives later."""
    state = MatchupCapture()
    bodies = {
        "straight-id": [{"matchupId": 99, "type": "total"}],
        "related-id": [{"type": "matchup", "id": 7}],
    }
    calls: list[str] = []

    def get_body(request_id: str):
        calls.append(request_id)
        return bodies[request_id]

    absorb_matchup_bodies(state, {"straight-id": STRAIGHT_URL}, "7", get_body)
    assert state.straight and not state.related

    absorb_matchup_bodies(state, {"related-id": RELATED_URL}, "7", get_body)
    assert state.straight == bodies["straight-id"]
    assert state.related == bodies["related-id"]

    absorb_matchup_bodies(
        state,
        {"straight-id": STRAIGHT_URL, "related-id": RELATED_URL},
        "7",
        get_body,
    )
    assert calls == ["straight-id", "related-id"]


def test_unreadable_body_is_retried_on_the_next_poll() -> None:
    state = MatchupCapture()
    replies: list = [None, [{"type": "total"}]]

    def get_body(_request_id: str):
        return replies.pop(0)

    absorb_matchup_bodies(state, {"rid": STRAIGHT_URL}, "7", get_body)
    assert state.straight == []
    absorb_matchup_bodies(state, {"rid": STRAIGHT_URL}, "7", get_body)
    assert state.straight == [{"type": "total"}]


def test_guest_headers_drop_cookies_and_authorization() -> None:
    captured = guest_headers_from_mapping(
        {
            "X-API-Key": "guest-key",
            "X-Device-UUID": "device-1",
            "Cookie": "session=secret",
            "Authorization": "Bearer secret",
        }
    )
    assert captured == {"x-api-key": "guest-key", "x-device-uuid": "device-1"}


def test_guest_session_retries_throttle_and_gateway_errors() -> None:
    session = build_guest_session({"x-api-key": "guest-key", "x-device-uuid": "device-1"})
    retry = session.get_adapter("https://").max_retries
    assert retry.total == 2
    assert 429 in retry.status_forcelist
    assert 503 in retry.status_forcelist
    assert "GET" in retry.allowed_methods
    assert session.headers["X-API-Key"] == "guest-key"
    assert "Cookie" not in session.headers


class _Response:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"{self.status_code}")
            error.response = self
            raise error

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _Session:
    def __init__(self, responses: dict[str, _Response]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def get(self, url: str, timeout=None):
        self.calls.append(url)
        return self.responses[url]


def test_fetch_matchup_reads_straight_then_related() -> None:
    session = _Session(
        {
            STRAIGHT_URL: _Response([{"type": "total"}]),
            RELATED_URL: _Response([{"type": "matchup"}]),
        }
    )
    fetched = fetch_matchup(session, "7", timeout=(1, 2))
    assert fetched.error is None
    assert fetched.straight == [{"type": "total"}]
    assert fetched.related == [{"type": "matchup"}]
    assert session.calls == [STRAIGHT_URL, RELATED_URL]


def test_fetch_matchup_rejects_non_numeric_ids_without_requesting() -> None:
    session = _Session({})
    fetched = fetch_matchup(session, "7/related?x=1", timeout=(1, 2))
    assert fetched.error == "invalid_matchup_id"
    assert session.calls == []


def test_fetch_matchup_records_http_status_without_the_response_body() -> None:
    session = _Session({STRAIGHT_URL: _Response([], status_code=429)})
    fetched = fetch_matchup(session, "7", timeout=(1, 2))
    assert fetched == MatchupFetch("7", None, None, "http_429", fetched.latencies_s)


def test_build_game_record_uses_arcadia_participants_and_prices() -> None:
    scraper = PinnacleScraper("nba")
    straight = [
        {
            "matchupId": 99,
            "type": "total",
            "period": 0,
            "prices": [
                {"price": -110, "points": 20.5, "participantId": 1, "designation": "over"},
                {"price": -110, "points": 20.5, "participantId": 2, "designation": "under"},
            ],
        }
    ]
    related = [
        {
            "type": "special",
            "units": "Points",
            "id": 99,
            "special": {"description": "Jane Doe Total Points"},
        },
        {
            "type": "matchup",
            "id": 7,
            "startTime": "2026-12-13T03:10:00Z",
            "participants": [
                {"alignment": "away", "name": "Away Team", "order": 0},
                {"alignment": "home", "name": "Home Team", "order": 1},
            ],
        },
    ]
    game = build_game_record(
        scraper,
        game_url="https://www.pinnacle.com/en/basketball/nba/a-vs-b/7/#all",
        current_url="https://www.pinnacle.com/en/basketball/nba/a-vs-b/7/",
        matchup_id="7",
        slug="a-vs-b",
        straight=straight,
        raw_markets=related,
    )
    assert game["label"] == "Away Team vs Home Team"
    assert game["participants"] == ["Away Team", "Home Team"]
    assert game["start_time"] == "2026-12-13T03:10:00Z"
    assert game["props"][0]["player"] == "Jane Doe"
    assert game["props"][0]["line"] == 20.5
    assert game["props"][0]["american_over"] == -110


class _Browser:
    league = "nba"
    parallel_workers = 1
    games_per_worker = 2
    odds_format = "both"

    def __init__(self) -> None:
        self.browser_urls: list[str] = []
        self._last_effective_parallel = None

    def props_from_arcadia_arrays(self, straight, _related):
        return [{"player": "From HTTP", "line": straight[0]["line"]}]

    def team_markets_from_arcadia_arrays(self, *_args):
        return {"moneyline": [{"period": 0}], "spread": [], "total": []}

    def _effective_parallel_workers(self, _n: int) -> int:
        return 1

    def _scrape_games_sequential(self, urls):
        self.browser_urls.extend(urls)
        return [
            {
                "matchup_id": int(url.rstrip("/").split("/")[-1]),
                "source_url": url,
                "props": [{"player": "From browser"}],
                "team_markets": {"moneyline": [{"period": 0}]},
                "participants": ["A", "B"],
                "label": "A vs B",
                "league": "NBA",
                "start_time": None,
            }
            for url in urls
        ]

    def _scrape_games_parallel(self, urls):
        return self._scrape_games_sequential(urls)


def _parse(url: str):
    mid = url.rstrip("/").split("/")[-1]
    return mid, "a-vs-b"


def test_disabling_http_uses_the_browser_for_every_game(monkeypatch) -> None:
    monkeypatch.setenv("PINNACLE_HTTP", "0")
    scraper = _Browser()
    urls = ["https://www.pinnacle.com/en/basketball/nba/a-vs-b/7/"]

    def fetcher(*_args, **_kwargs):
        raise AssertionError("HTTP fetcher should not run when PINNACLE_HTTP=0")

    games, stats = collect_games(
        scraper,
        urls,
        guest_headers={"x-api-key": "guest-key"},
        parse_url=_parse,
        fetcher=fetcher,
    )
    assert scraper.browser_urls == urls
    assert games[0]["props"][0]["player"] == "From browser"
    assert stats.mode == "browser"
    assert stats.http_ok == 0
    assert stats.requests == 0


def test_http_success_does_not_open_game_browsers(monkeypatch) -> None:
    monkeypatch.setenv("PINNACLE_HTTP", "1")
    scraper = _Browser()
    urls = [
        "https://www.pinnacle.com/en/basketball/nba/a-vs-b/7/",
        "https://www.pinnacle.com/en/basketball/nba/a-vs-b/8/",
    ]

    def fetcher(ids, _headers, **_kwargs):
        from src.scrapers.pinnacle_arcadia import FetchBatch

        return FetchBatch(
            results=[
                MatchupFetch(mid, [{"line": 1.5}], [{"type": "matchup", "id": int(mid)}], None)
                for mid in ids
            ],
            requests=len(ids) * 2,
            rate_limits=0,
            latencies_s=[0.04, 0.05],
        )

    games, stats = collect_games(
        scraper,
        urls,
        guest_headers={"x-api-key": "guest-key"},
        parse_url=_parse,
        fetcher=fetcher,
    )
    assert scraper.browser_urls == []
    assert [game["props"][0]["player"] for game in games] == ["From HTTP", "From HTTP"]
    assert stats.http_ok == 2
    assert stats.http_fallback == 0
    assert stats.requests == 4


def test_failed_http_game_falls_back_to_browser_without_refetching_successes(monkeypatch) -> None:
    monkeypatch.setenv("PINNACLE_HTTP", "1")
    scraper = _Browser()
    urls = [
        "https://www.pinnacle.com/en/basketball/nba/a-vs-b/7/",
        "https://www.pinnacle.com/en/basketball/nba/a-vs-b/8/",
    ]

    def fetcher(ids, _headers, **_kwargs):
        from src.scrapers.pinnacle_arcadia import FetchBatch

        results = []
        for mid in ids:
            if mid == "8":
                results.append(MatchupFetch(mid, None, None, "http_500"))
            else:
                results.append(
                    MatchupFetch(mid, [{"line": 1.5}], [{"type": "matchup", "id": int(mid)}], None)
                )
        return FetchBatch(results=results, requests=2, rate_limits=0, latencies_s=[0.02])

    games, stats = collect_games(
        scraper,
        urls,
        guest_headers={"x-api-key": "guest-key"},
        parse_url=_parse,
        fetcher=fetcher,
    )
    assert scraper.browser_urls == [urls[1]]
    assert games[0]["props"][0]["player"] == "From HTTP"
    assert games[1]["props"][0]["player"] == "From browser"
    assert stats.http_ok == 1
    assert stats.http_fallback == 1
