"""Map per-book snapshot rows onto odds.player_props and odds.team_lines."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

PLAYER_PROPS = "player_props"
TEAM_LINES = "team_lines"

# Matches the unique indexes in sql/odds/001_player_props_and_team_lines.sql.
PLAYER_CONFLICT = (
    "league",
    "sportsbook",
    "source_game_id",
    "player",
    "market",
    "odds_type",
    "side",
    "line",
    "scraped_at",
)
TEAM_CONFLICT = (
    "league",
    "sportsbook",
    "source_game_id",
    "away_team",
    "home_team",
    "market",
    "period",
    "is_alternate",
    "side",
    "line",
    "scraped_at",
)

_PLAYER_COLUMNS = (
    "league",
    "sportsbook",
    "source_game_id",
    "player",
    "market",
    "stats_category",
    "side",
    "line",
    "american_price",
    "odds_type",
    "extra",
    "scraped_at",
)
_TEAM_COLUMNS = (
    "league",
    "sportsbook",
    "source_game_id",
    "home_team",
    "away_team",
    "market",
    "team",
    "side",
    "line",
    "american_price",
    "period",
    "is_alternate",
    "extra",
    "scraped_at",
)

_EXCHANGE_PROP_EXTRA = (
    "away_team",
    "home_team",
    "start_time",
    "stake",
    "market_id",
    "sub_type",
    "is_main",
)
_UNDERDOG_EXTRA = ("payout_multiplier", "line_updated_at")
_PRIZEPICKS_EXTRA = ("line_updated_at",)
_PINNACLE_TEAM_EXTRA = ("decimal_price", "start_time")
_EXCHANGE_TEAM_EXTRA = ("stake", "start_time")


def sportsbook_for_source(table: str) -> str | None:
    """Book slug from a legacy table name. Parlay tables store it on the row."""
    name = table.strip().lower()
    for prefix in ("mlb_", "nba_", "wnba_", "nfl_"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if name.endswith("_team"):
        name = name[: -len("_team")]
    if name == "parlay_api_odds":
        return None
    if name == "underdogs":
        return "underdog"
    return name


def to_player_props(df: pd.DataFrame, *, source_table: str) -> pd.DataFrame:
    if df.empty:
        return _empty(_PLAYER_COLUMNS)
    family = _player_family(set(df.columns))
    fixed_book = sportsbook_for_source(source_table)
    rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        book = fixed_book if fixed_book is not None else _row_book(rec, source_table)
        if family == "prizepicks":
            market, side, price = rec.get("stat_type"), None, None
            odds_type, category, game = rec.get("odds_type"), None, None
            extra_keys = _PRIZEPICKS_EXTRA
        elif family == "underdog":
            market, side, price = rec.get("stat_name"), rec.get("side"), rec.get("american_price")
            odds_type, category, game = None, None, None
            extra_keys = _UNDERDOG_EXTRA
        elif family == "exchange":
            market, side, price = rec.get("stat_name"), rec.get("side"), rec.get("american_price")
            odds_type, category = None, None
            game = _source_id(rec.get("event_id"))
            extra_keys = _EXCHANGE_PROP_EXTRA
        else:
            market = rec.get("market_type")
            side, price = rec.get("side"), rec.get("american_price")
            odds_type, category, game = None, rec.get("stat_category"), None
            extra_keys = ()
        rows.append(
            {
                "league": _text(rec.get("league")),
                "sportsbook": book,
                "source_game_id": game,
                "player": _text(rec.get("player_name")),
                "market": _text(market),
                "stats_category": _text(category),
                "side": _text(side),
                "line": _number(rec.get("line_score")),
                "american_price": _number(price),
                "odds_type": _text(odds_type),
                "extra": _extra(rec, extra_keys),
                "scraped_at": rec.get("scraped_at"),
            }
        )
    return _frame(rows, _PLAYER_COLUMNS)


def to_team_lines(df: pd.DataFrame, *, source_table: str) -> pd.DataFrame:
    if df.empty:
        return _empty(_TEAM_COLUMNS)
    pinnacle = "matchup_id" in df.columns or "period" in df.columns
    fixed_book = sportsbook_for_source(source_table)
    rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        book = fixed_book if fixed_book is not None else _row_book(rec, source_table)
        if pinnacle:
            game = _source_id(rec.get("matchup_id"))
            period = _number(rec.get("period"))
            alternate = _bool(rec.get("is_alternate"))
            extra_keys = _PINNACLE_TEAM_EXTRA
        else:
            game = _source_id(rec.get("event_id"))
            period = None
            alternate = None
            extra_keys = _EXCHANGE_TEAM_EXTRA
        rows.append(
            {
                "league": _text(rec.get("league")),
                "sportsbook": book,
                "source_game_id": game,
                "home_team": _text(rec.get("home_team")),
                "away_team": _text(rec.get("away_team")),
                "market": _text(rec.get("market_type")),
                "team": _text(rec.get("team")),
                "side": _text(rec.get("side")),
                "line": _number(rec.get("points")),
                "american_price": _number(rec.get("american_price")),
                "period": period,
                "is_alternate": alternate,
                "extra": _extra(rec, extra_keys),
                "scraped_at": rec.get("scraped_at"),
            }
        )
    return _frame(rows, _TEAM_COLUMNS)


def _player_family(columns: set[str]) -> str:
    if "odds_type" in columns and "stat_type" in columns:
        return "prizepicks"
    if "event_id" in columns:
        return "exchange"
    if "stat_name" in columns and "market_type" not in columns:
        return "underdog"
    return "book"


def _row_book(rec: dict[str, Any], source_table: str) -> str:
    raw = rec.get("sportsbook")
    if _is_null(raw) or not str(raw).strip():
        raise ValueError(f"{source_table} row is missing sportsbook")
    return str(raw).strip().lower()


def _extra(rec: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    packed: dict[str, Any] = {}
    for key in keys:
        value = rec.get(key)
        if _is_null(value):
            continue
        packed[key] = _json_value(value)
    return packed


def _frame(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    frame = frame.loc[:, list(columns)].copy()
    for column in columns:
        if column in {"extra", "scraped_at"}:
            continue
        frame[column] = pd.Series(
            [_null_plain(value) for value in frame[column]],
            dtype=object,
            index=frame.index,
        )
    return frame


def _empty(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _null_plain(value: Any) -> Any:
    if _is_null(value):
        return None
    return _plain(value)


def _text(value: Any) -> str | None:
    if _is_null(value):
        return None
    return str(_plain(value))


def _number(value: Any) -> int | float | None:
    if _is_null(value):
        return None
    plain = _plain(value)
    if isinstance(plain, bool):
        return int(plain)
    return plain


def _bool(value: Any) -> bool | None:
    if _is_null(value):
        return None
    return bool(value)


def _source_id(value: Any) -> str | None:
    if _is_null(value):
        return None
    plain = _plain(value)
    if isinstance(plain, float):
        if plain.is_integer():
            return str(int(plain))
        return str(plain)
    if isinstance(plain, int) and not isinstance(plain, bool):
        return str(plain)
    text = str(plain).strip()
    return text or None


def _json_value(value: Any) -> Any:
    plain = _plain(value)
    if isinstance(plain, datetime):
        return plain.isoformat()
    if isinstance(plain, pd.Timestamp):
        return plain.isoformat()
    if isinstance(plain, date):
        return plain.isoformat()
    return plain


def _plain(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        if number.is_integer() and not math.isnan(number):
            return int(number)
        return number
    return value


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
