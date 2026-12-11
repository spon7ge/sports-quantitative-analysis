"""Unified odds rows keep every source field and the PrizePicks odds type."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.odds.change_filter import filter_unchanged_quotes
from src.odds.quote_specs import get_quote_spec
from src.odds.unified import (
    PLAYER_CONFLICT,
    TEAM_CONFLICT,
    sportsbook_for_source,
    to_player_props,
    to_team_lines,
)
from src.utils.db import _NULLABLE_UPSERT_CONFLICT_COLS

_WHEN = datetime(2026, 10, 17, 0, 12, 6, tzinfo=timezone.utc)


def test_prizepicks_odds_type_is_its_own_column() -> None:
    frame = pd.DataFrame(
        [
            {
                "league": "nba",
                "player_name": "Ja Morant",
                "stat_type": "Points",
                "line_score": 19.5,
                "odds_type": "demon",
                "line_updated_at": _WHEN,
                "scraped_at": _WHEN,
            }
        ]
    )
    out = to_player_props(frame, source_table="nba_prizepicks")
    row = out.iloc[0]
    assert row["sportsbook"] == "prizepicks"
    assert row["odds_type"] == "demon"
    assert row["stats_category"] is None
    assert row["side"] is None
    assert row["american_price"] is None
    assert row["source_game_id"] is None
    assert row["market"] == "Points"
    assert row["player"] == "Ja Morant"
    assert row["extra"] == {"line_updated_at": _WHEN.isoformat()}
    assert "game_id" not in out.columns


def test_underdog_packs_payout_into_extra_and_uses_singular_book() -> None:
    frame = pd.DataFrame(
        [
            {
                "league": "nba",
                "player_name": "Nikola Jokic",
                "stat_name": "points",
                "line_score": 28.5,
                "side": "over",
                "american_price": -115,
                "payout_multiplier": 1.5,
                "line_updated_at": _WHEN,
                "scraped_at": _WHEN,
            }
        ]
    )
    row = to_player_props(frame, source_table="wnba_underdogs").iloc[0]
    assert row["sportsbook"] == "underdog"
    assert row["league"] == "nba"
    assert row["market"] == "points"
    assert row["odds_type"] is None
    assert row["extra"]["payout_multiplier"] == 1.5
    assert "line_updated_at" in row["extra"]


def test_exchange_props_copy_event_id_and_leave_home_away_in_extra() -> None:
    frame = pd.DataFrame(
        [
            {
                "league": "nba",
                "event_id": 36402274,
                "away_team": "MEM",
                "home_team": "DEN",
                "start_time": _WHEN,
                "player_name": "Ja Morant",
                "stat_name": "assists",
                "line_score": 6.5,
                "side": "over",
                "american_price": -120,
                "stake": 250,
                "market_id": "m1",
                "sub_type": None,
                "is_main": True,
                "scraped_at": _WHEN,
            }
        ]
    )
    row = to_player_props(frame, source_table="mlb_novig").iloc[0]
    assert row["league"] == "nba"
    assert row["sportsbook"] == "novig"
    assert row["source_game_id"] == "36402274"
    assert row["market"] == "assists"
    assert row["extra"]["away_team"] == "MEM"
    assert row["extra"]["home_team"] == "DEN"
    assert row["extra"]["stake"] == 250
    assert row["extra"]["is_main"] is True
    assert "sub_type" not in row["extra"]


def test_parlay_sportsbook_comes_from_the_row() -> None:
    frame = pd.DataFrame(
        [
            {
                "sportsbook": "fanduel",
                "league": "wnba",
                "player_name": "A'ja Wilson",
                "market_type": "player_points",
                "stat_category": "Points",
                "side": "over",
                "line_score": 22.5,
                "american_price": -110,
                "scraped_at": _WHEN,
            }
        ]
    )
    row = to_player_props(frame, source_table="wnba_parlay_api_odds").iloc[0]
    assert row["sportsbook"] == "fanduel"
    assert row["stats_category"] == "Points"
    assert row["extra"] == {}


def test_pinnacle_team_keeps_period_and_packs_decimal_price() -> None:
    frame = pd.DataFrame(
        [
            {
                "league": "nba",
                "matchup_id": 99,
                "away_team": "MEM",
                "home_team": "DEN",
                "start_time": _WHEN,
                "market_type": "spread",
                "period": 1,
                "is_alternate": True,
                "side": "home",
                "team": "DEN",
                "points": -3.5,
                "american_price": -108,
                "decimal_price": 1.926,
                "scraped_at": _WHEN,
            }
        ]
    )
    row = to_team_lines(frame, source_table="wnba_pinnacle_team").iloc[0]
    assert row["sportsbook"] == "pinnacle"
    assert row["league"] == "nba"
    assert row["source_game_id"] == "99"
    assert row["period"] == 1
    assert row["is_alternate"] is True
    assert row["line"] == -3.5
    assert row["extra"]["decimal_price"] == 1.926
    assert "start_time" in row["extra"]
    assert "period" not in row["extra"]


def test_exchange_team_stake_is_extra_and_period_is_null() -> None:
    frame = pd.DataFrame(
        [
            {
                "league": "nfl",
                "event_id": "abc",
                "away_team": "KC",
                "home_team": "BUF",
                "start_time": _WHEN,
                "market_type": "total",
                "side": "over",
                "team": "Over 47.5",
                "points": 47.5,
                "american_price": -110,
                "stake": 80,
                "scraped_at": _WHEN,
            }
        ]
    )
    row = to_team_lines(frame, source_table="mlb_novig_team").iloc[0]
    assert row["league"] == "nfl"
    assert row["sportsbook"] == "novig"
    assert row["source_game_id"] == "abc"
    assert row["team"] == "Over 47.5"
    assert row["period"] is None
    assert row["is_alternate"] is None
    assert row["extra"] == {"stake": 80, "start_time": _WHEN.isoformat()}


def test_moneyline_line_stays_null() -> None:
    frame = pd.DataFrame(
        [
            {
                "league": "mlb",
                "matchup_id": 7,
                "away_team": "ATL",
                "home_team": "NYM",
                "market_type": "moneyline",
                "period": 0,
                "is_alternate": False,
                "side": "draw",
                "team": None,
                "points": None,
                "american_price": 220,
                "decimal_price": None,
                "start_time": None,
                "scraped_at": _WHEN,
            }
        ]
    )
    row = to_team_lines(frame, source_table="mlb_pinnacle_team").iloc[0]
    assert row["line"] is None
    assert row["team"] is None
    assert row["extra"] == {}


def test_quote_identity_includes_odds_type_and_source_game_id() -> None:
    props = get_quote_spec("player_props")
    assert "odds_type" in props.identity_cols
    assert "source_game_id" in props.identity_cols
    assert "sportsbook" in props.identity_cols
    assert props.extra_compare_keys == ("payout_multiplier", "stake")
    team = get_quote_spec("team_lines")
    assert "period" in team.identity_cols
    assert "is_alternate" in team.identity_cols
    assert "source_game_id" in team.identity_cols


def test_conflict_keys_match_the_unique_indexes() -> None:
    assert "odds_type" in PLAYER_CONFLICT
    assert "stats_category" not in PLAYER_CONFLICT
    assert "source_game_id" in PLAYER_CONFLICT
    assert "period" in TEAM_CONFLICT
    assert "is_alternate" in TEAM_CONFLICT
    for column in ("source_game_id", "odds_type", "side", "line", "period", "is_alternate"):
        assert column in _NULLABLE_UPSERT_CONFLICT_COLS


def test_change_filter_keeps_a_row_when_extra_payout_changes() -> None:
    spec = get_quote_spec("player_props")
    incoming = to_player_props(
        pd.DataFrame(
            [
                {
                    "league": "nba",
                    "player_name": "Nikola Jokic",
                    "stat_name": "points",
                    "line_score": 28.5,
                    "side": "over",
                    "american_price": -115,
                    "payout_multiplier": 1.8,
                    "scraped_at": _WHEN,
                }
            ]
        ),
        source_table="nba_underdogs",
    )
    prior = incoming.copy()
    extras = prior["extra"].tolist()
    extras[0] = {"payout_multiplier": 1.5}
    prior["extra"] = extras
    kept, skipped = filter_unchanged_quotes(incoming, latest=prior, spec=spec)
    assert len(kept) == 1
    assert skipped == 0

    same = incoming.copy()
    kept_same, skipped_same = filter_unchanged_quotes(incoming, latest=same, spec=spec)
    assert len(kept_same) == 0
    assert skipped_same == 1


def test_write_upserts_every_scrape_row_without_a_lookup(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ODDS_QUOTE_STATE_DIR", str(tmp_path))
    sent: dict[str, object] = {}

    def capture(table, df, **kwargs):
        sent["table"] = table
        sent["rows"] = len(df)

    def queried(*args, **kwargs):
        raise AssertionError("change filter queried the database")

    monkeypatch.setattr("src.odds.load_snapshots.upsert_df", capture)
    monkeypatch.setattr("src.odds.change_filter.fetch_latest_quotes", queried)
    from src.odds.load_snapshots import _write_unified

    frame = pd.DataFrame(
        [
            {
                "league": "nba",
                "player_name": "Ja Morant",
                "stat_type": "Points",
                "line_score": 19.5,
                "odds_type": "demon",
                "scraped_at": _WHEN,
            },
            {
                "league": "nba",
                "player_name": "Ja Morant",
                "stat_type": "Points",
                "line_score": 18.5,
                "odds_type": "standard",
                "scraped_at": _WHEN,
            },
        ]
    )
    written = _write_unified(
        frame, source_table="nba_prizepicks", league="nba", kind="player"
    )
    assert sent["table"] == "player_props"
    assert sent["rows"] == 2
    assert len(written) == 2


def test_sportsbook_for_source_strips_league_and_team_suffix() -> None:
    assert sportsbook_for_source("nba_draftkings") == "draftkings"
    assert sportsbook_for_source("wnba_pinnacle_team") == "pinnacle"
    assert sportsbook_for_source("mlb_underdogs") == "underdog"
    assert sportsbook_for_source("wnba_parlay_api_odds") is None
