"""Normalize comparable contracts and enforce point-in-time quote selection."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite

import numpy as np
import pandas as pd
from contract_pricing_engine.contract_pricing import ContractPricingEngine
from src.scrapers.arbitrage import canonical_stat

from .models import Selection

EPSILON = 1e-12
PICKEM = frozenset({"underdog", "underdogs", "prizepicks", "prizepick"})
REQUIRED_COLUMNS = {"book", "market", "side", "line", "market_american", "fetched_at"}
MARKETS = {"moneyline", "spread", "total", "team_total", "player_prop"}


@dataclass(frozen=True)
class Quote:
    book: str
    selection: Selection
    decimal: float
    fetched_at: datetime
    is_main: bool = True

    @property
    def implied(self) -> float:
        return 1 / self.decimal


@dataclass(frozen=True)
class SkippedQuote:
    source: str
    book: str | None
    selection: Selection | tuple[Selection, ...] | None
    fetched_at: datetime | None
    row: int | None
    reason: str


def _is_main(row: dict) -> bool:
    value = row.get("is_main", True)
    if value is None or missing(value):
        return True
    if isinstance(value, str):
        return value.strip().casefold() not in {"false", "0", "no"}
    return bool(value)


def timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO datetime") from exc
    if not isinstance(value, datetime) or pd.isna(value) or value.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone offset")
    return value.astimezone(UTC)


def text(value: object) -> str | None:
    return value.strip().casefold() or None if isinstance(value, str) else None


def missing(value: object) -> bool:
    return pd.api.types.is_scalar(value) and bool(pd.isna(value))


def number(value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("expected a finite number")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("expected a finite number") from exc
    if not isfinite(result):
        raise ValueError("expected a finite number")
    return result


def american_decimal(value: object) -> float:
    try:
        if isinstance(value, str):
            value = value.strip().translate(str.maketrans("−–—", "---"))
        odds = number(value)
        if abs(odds) < 100 or not odds.is_integer():
            raise ValueError
    except ValueError as exc:
        raise ValueError("invalid American odds") from exc
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


def normalize(selection: Selection, pricing: ContractPricingEngine) -> Selection:
    market, side = text(selection.market), text(selection.side)
    if market not in MARKETS:
        raise ValueError("unsupported market")
    line = None if missing(selection.line) else number(selection.line)
    if market == "moneyline":
        if line is not None:
            raise ValueError("moneyline does not take a line")
    elif line is None or line % 0.5:
        raise ValueError("line must be a finite whole or half-point")

    if market in {"moneyline", "spread"}:
        return Selection(market, pricing.team_side(side), line)
    if side not in {"over", "under"}:
        raise ValueError("side must be over or under")
    if market == "team_total":
        return Selection(
            market, side, line, team=pricing.team_side(text(selection.team))
        )
    if market == "player_prop":
        stat = canonical_stat(text(selection.stat) or "")
        if not stat or missing(selection.player_id):
            raise ValueError("player props require a player ID and stat")
        player_id = number(selection.player_id)
        if not player_id.is_integer():
            raise ValueError("player ID must be an integer")
        return Selection(market, side, line, player_id=int(player_id), stat=stat)
    return Selection(market, side, line)


def read_board(
    board: pd.DataFrame,
    pricing: ContractPricingEngine,
    cutoff: datetime,
    max_age: timedelta | None,
    source: str,
    skipped: list[SkippedQuote],
) -> list[Quote]:
    if not isinstance(board, pd.DataFrame):
        raise ValueError(f"{source} must be a DataFrame")
    if len(board.index) == 0:
        return []
    if not board.columns.is_unique:
        raise ValueError(f"{source} has duplicate columns")
    if absent := REQUIRED_COLUMNS - set(board.columns):
        raise ValueError(f"{source} is missing columns: {', '.join(sorted(absent))}")

    versions: dict[tuple[str, Selection, datetime], set[float]] = defaultdict(set)
    mains: dict[tuple[str, Selection, datetime], bool] = {}
    for row_index, row in enumerate(board.to_dict("records")):
        selected = None
        fetched = None
        book = text(row["book"])
        try:
            if not book:
                raise ValueError("book must be a non-empty name")
            if book in PICKEM or text(row.get("odds_type")) not in (None, "standard"):
                raise ValueError("not a standalone sportsbook quote")
            fetched = timestamp(row["fetched_at"], "fetched_at")
            check_age(fetched, cutoff, max_age)
            decimal = american_decimal(row["market_american"])
            selected = normalize(
                Selection(
                    row["market"],
                    row["side"],
                    row["line"],
                    row.get("team"),
                    row.get("player_id"),
                    row.get("stat"),
                ),
                pricing,
            )
        except ValueError as exc:
            skipped.append(
                SkippedQuote(source, book, selected, fetched, row_index, str(exc))
            )
            continue
        versions[book, selected, fetched].add(decimal)
        # An alternate and a standard quote of the same bet keep the alternate mark.
        flagged = _is_main(row)
        key = (book, selected, fetched)
        mains[key] = mains.get(key, True) and flagged

    latest: dict[tuple[str, Selection], datetime] = {}
    if source == "board":
        for book, selected, fetched in versions:
            key = (book, selected)
            latest[key] = max(latest.get(key, fetched), fetched)
    quotes = []
    for (book, selected, fetched), prices in versions.items():
        if latest and fetched != latest[book, selected]:
            continue
        if len(prices) != 1:
            skipped.append(
                SkippedQuote(
                    source,
                    book,
                    selected,
                    fetched,
                    None,
                    "conflicting prices at the same timestamp",
                )
            )
            continue
        quotes.append(
            Quote(
                book,
                selected,
                next(iter(prices)),
                fetched,
                mains[book, selected, fetched],
            )
        )
    return quotes


def check_age(fetched: datetime, cutoff: datetime, max_age: timedelta | None) -> None:
    if fetched > cutoff:
        raise ValueError("quote after cutoff")
    if max_age is not None and cutoff - fetched > max_age:
        raise ValueError("stale quote")
