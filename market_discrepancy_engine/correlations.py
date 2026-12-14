"""Joint pricing from paired simulation outcomes, never from multiplied marginals."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations
from math import sqrt

import numpy as np
import pandas as pd
from contract_pricing_engine.contract_pricing import ContractPricingEngine

from .comparisons import expected_value, family
from .models import ParlayQuote, Selection
from .quotes import (
    EPSILON,
    PICKEM,
    Quote,
    SkippedQuote,
    check_age,
    normalize,
    number,
    text,
    timestamp,
)


@dataclass(frozen=True)
class _Joint:
    n_both_decisive: int
    p_both_win_given_both_decisive: float
    p_independent_given_both_decisive: float
    correlation: float


@dataclass(frozen=True)
class _Parlay:
    book: str
    legs: tuple[Selection, Selection]
    decimal: float
    fetched_at: datetime


def _joint(a: np.ndarray, b: np.ndarray, min_decisions: int) -> _Joint | None:
    decisive = (np.abs(a) == 1) & (np.abs(b) == 1)
    n = int(decisive.sum())
    if n < min_decisions:
        return None
    a_win, b_win = a[decisive] == 1, b[decisive] == 1
    p_a, p_b = float(a_win.mean()), float(b_win.mean())
    scale = sqrt(p_a * (1 - p_a) * p_b * (1 - p_b))
    if not scale:
        return None
    both = float((a_win & b_win).mean())
    independent = p_a * p_b
    return _Joint(n, both, independent, (both - independent) / scale)


def read_parlays(
    quotes: Iterable[ParlayQuote],
    pricing: ContractPricingEngine,
    cutoff: datetime,
    max_age: timedelta,
    skipped: list[SkippedQuote],
) -> list[_Parlay]:
    latest: dict[tuple[str, frozenset[Selection]], tuple[_Parlay, set[float]]] = {}
    for i, quote in enumerate(quotes):
        book, legs, fetched = None, None, None
        try:
            if not isinstance(quote, ParlayQuote):
                raise ValueError("expected a ParlayQuote")
            book = text(quote.book)
            if not book or book in PICKEM:
                raise ValueError("parlay must be quoted by a sportsbook")
            fetched = timestamp(quote.fetched_at, "fetched_at")
            check_age(fetched, cutoff, max_age)
            if quote.settlement != "refund_unless_loss":
                raise ValueError("unsupported parlay settlement")
            if (
                not isinstance(quote.legs, tuple)
                or len(quote.legs) != 2
                or not all(isinstance(leg, Selection) for leg in quote.legs)
            ):
                raise ValueError("parlay must have two Selection legs")
            a, b = legs = tuple(normalize(leg, pricing) for leg in quote.legs)
            if a == b:
                raise ValueError("parlay must have distinct legs")
            decimal = number(quote.decimal_odds)
            if decimal <= 1:
                raise ValueError("decimal odds must exceed 1")
        except ValueError as exc:
            skipped.append(SkippedQuote("parlay", book, legs, fetched, i, str(exc)))
            continue
        key = (book, frozenset(legs))
        existing = latest.get(key)
        if existing is None or existing[0].fetched_at < fetched:
            latest[key] = (_Parlay(book, (a, b), decimal, fetched), {decimal})
        elif existing[0].fetched_at == fetched:
            existing[1].add(decimal)
    parlays = []
    for quote, prices in latest.values():
        if len(prices) == 1:
            parlays.append(quote)
        else:
            skipped.append(
                SkippedQuote(
                    "parlay",
                    quote.book,
                    quote.legs,
                    quote.fetched_at,
                    None,
                    "conflicting prices at the same timestamp",
                )
            )
    return parlays


def correlated_opportunities(
    candidates: list[Quote],
    parlays: list[_Parlay],
    draws: Callable[[Selection], np.ndarray],
    min_decisions: int,
    min_correlation: float,
    min_ev: float,
    skipped: list[SkippedQuote],
) -> pd.DataFrame:
    rows = []
    for a, b in combinations(candidates, 2):
        if family(a.selection) == family(b.selection):
            continue
        sample = _joint(draws(a.selection), draws(b.selection), min_decisions)
        if sample and abs(sample.correlation) >= max(
            min_correlation - EPSILON, EPSILON
        ):
            rows.append(
                {
                    "kind": "unquoted_pair",
                    "leg_a": a.selection,
                    "leg_b": b.selection,
                    "leg_a_book": a.book,
                    "leg_b_book": b.book,
                    "leg_a_fetched_at": a.fetched_at,
                    "leg_b_fetched_at": b.fetched_at,
                    **vars(sample),
                }
            )

    for quote in parlays:
        try:
            a, b = (draws(leg) for leg in quote.legs)
        except ValueError as exc:
            skipped.append(
                SkippedQuote(
                    "parlay", quote.book, quote.legs, quote.fetched_at, None, str(exc)
                )
            )
            continue
        sample = _joint(a, b, min_decisions)
        if not sample or abs(sample.correlation) < max(
            min_correlation - EPSILON, EPSILON
        ):
            continue
        win = float(((a == 1) & (b == 1)).mean())
        loss = float(((a == -1) | (b == -1)).mean())
        refund = float(((a != -1) & (b != -1) & ~((a == 1) & (b == 1))).mean())
        ev = expected_value(quote.decimal, win, loss)
        if ev < max(min_ev - EPSILON, EPSILON):
            continue
        rows.append(
            {
                "kind": "quoted_parlay",
                "leg_a": quote.legs[0],
                "leg_b": quote.legs[1],
                "book": quote.book,
                "fetched_at": quote.fetched_at,
                "market_decimal": quote.decimal,
                "p_win": win,
                "p_loss": loss,
                "p_refund": refund,
                "fair_decimal": (win + loss) / win,
                "expected_value": ev,
                **vars(sample),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "kind",
            "leg_a",
            "leg_b",
            "leg_a_book",
            "leg_b_book",
            "leg_a_fetched_at",
            "leg_b_fetched_at",
            "book",
            "fetched_at",
            "n_both_decisive",
            "p_both_win_given_both_decisive",
            "p_independent_given_both_decisive",
            "correlation",
            "market_decimal",
            "p_win",
            "p_loss",
            "p_refund",
            "fair_decimal",
            "expected_value",
        ],
    ).sort_values("expected_value", ascending=False, ignore_index=True)
