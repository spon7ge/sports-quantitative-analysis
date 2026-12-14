"""Inputs and outputs for one full-game NBA matchup."""

from dataclasses import dataclass
from datetime import datetime

import pandas as pd


@dataclass(frozen=True)
class Selection:
    market: str
    side: str
    line: float | None = None
    team: str | None = None
    player_id: int | None = None
    stat: str | None = None


@dataclass(frozen=True)
class ParlayQuote:
    """An actual two-leg price. Settlement must be confirmed by the caller."""

    book: str
    legs: tuple[Selection, Selection]
    decimal_odds: float
    fetched_at: datetime | str
    settlement: str


@dataclass(frozen=True)
class DiscrepancyReport:
    as_of: datetime
    missing_books: tuple[str, ...]
    individual_mispricing: pd.DataFrame
    cross_market_inconsistencies: pd.DataFrame
    correlated_opportunities: pd.DataFrame
    sportsbook_differences: pd.DataFrame
    price_movements: pd.DataFrame
    skipped_quotes: pd.DataFrame
