"""Screen sportsbook prices against one matchup's simulated fair prices."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta
from functools import cache

import numpy as np
import pandas as pd
from contract_pricing_engine.contract_pricing import ContractPricingEngine

from .comparisons import (
    cross_market,
    expected_value,
    price_movements,
    sportsbook_differences,
)
from .correlations import correlated_opportunities, read_parlays
from .models import DiscrepancyReport, ParlayQuote, Selection
from .quotes import EPSILON, Quote, SkippedQuote, number, read_board, timestamp


class MarketDiscrpancyEngine:
    """Analyze the pregame board for the matchup supplied to ``pricing``."""

    def __init__(
        self,
        pricing: ContractPricingEngine,
        *,
        min_ev: float = 0.01,
        max_quote_age: timedelta = timedelta(minutes=30),
        min_peer_books: int = 2,
        min_move: float = 0.02,
        min_correlation: float = 0.15,
        min_joint_decisions: int = 100,
    ) -> None:
        self._pricing = pricing
        self._min_ev = number(min_ev)
        self._min_move = number(min_move)
        self._min_correlation = number(min_correlation)
        if self._min_ev < 0:
            raise ValueError("min_ev must be non-negative")
        if not (0 <= self._min_move <= 1 and 0 <= self._min_correlation <= 1):
            raise ValueError("min_move and min_correlation must lie between 0 and 1")
        if not isinstance(max_quote_age, timedelta) or max_quote_age < timedelta(0):
            raise ValueError("max_quote_age must be a non-negative timedelta")
        for field, value in (
            ("min_peer_books", min_peer_books),
            ("min_joint_decisions", min_joint_decisions),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        self._max_quote_age = max_quote_age
        self._min_peer_books = min_peer_books
        self._min_joint_decisions = min_joint_decisions

    def analyze(
        self,
        board: pd.DataFrame,
        *,
        as_of: datetime | str,
        history: pd.DataFrame | None = None,
        parlays: Iterable[ParlayQuote] = (),
    ) -> DiscrepancyReport:
        """Analyze a priced board, optional older snapshots, and quoted two-leg parlays.

        All inputs must refer to the same event, full-game terms (including OT),
        and pregame model. Times must be timezone aware; report times are UTC.
        """
        cutoff = timestamp(as_of, "as_of")
        skipped: list[SkippedQuote] = []
        current = read_board(
            board, self._pricing, cutoff, self._max_quote_age, "board", skipped
        )
        prior = (
            read_board(history, self._pricing, cutoff, None, "history", skipped)
            if history is not None
            else []
        )
        bundles = read_parlays(
            parlays, self._pricing, cutoff, self._max_quote_age, skipped
        )

        @cache
        def fair_price(selection: Selection) -> dict[str, int | float | None]:
            return self._pricing.price(**vars(selection))

        @cache
        def settlement_draws(selection: Selection) -> np.ndarray:
            return self._pricing.settlement_draws(**vars(selection))

        groups: dict[Selection, list[Quote]] = defaultdict(list)
        accepted = []
        best_positive: dict[Selection, Quote] = {}
        mispricing = []
        for quote in current:
            try:
                model = fair_price(quote.selection)
            except ValueError as exc:
                skipped.append(
                    SkippedQuote(
                        "board",
                        quote.book,
                        quote.selection,
                        quote.fetched_at,
                        None,
                        str(exc),
                    )
                )
                continue
            groups[quote.selection].append(quote)
            accepted.append(quote)
            if model["fair_probability"] is None:
                continue
            ev = expected_value(quote.decimal, model["p_win"], model["p_loss"])
            if abs(ev) < max(self._min_ev - EPSILON, EPSILON):
                continue
            edge = model["fair_probability"] - quote.implied
            mispricing.append(
                {
                    "book": quote.book,
                    "selection": quote.selection,
                    "fetched_at": quote.fetched_at,
                    "market_decimal": quote.decimal,
                    "market_implied_probability": quote.implied,
                    "probability_edge": edge,
                    "expected_value": ev,
                    "direction": "underpriced" if ev > 0 else "overpriced",
                    "is_main": quote.is_main,
                    **model,
                }
            )
            previous = best_positive.get(quote.selection)
            if ev > 0 and (previous is None or quote.decimal > previous.decimal):
                best_positive[quote.selection] = quote

        correlated = correlated_opportunities(
            list(best_positive.values()),
            bundles,
            settlement_draws,
            self._min_joint_decisions,
            self._min_correlation,
            self._min_ev,
            skipped,
        )
        individual = pd.DataFrame(
            mispricing,
            columns=[
                "book",
                "selection",
                "fetched_at",
                "market_decimal",
                "market_implied_probability",
                "fair_probability",
                "fair_decimal",
                "fair_american",
                "probability_edge",
                "expected_value",
                "direction",
                "is_main",
                "n_simulations",
                "p_win",
                "p_loss",
                "p_push",
                "p_void",
            ],
        ).sort_values("expected_value", ascending=False, ignore_index=True)
        return DiscrepancyReport(
            as_of=cutoff,
            missing_books=tuple(board.attrs.get("missing_books", ())),
            individual_mispricing=individual,
            cross_market_inconsistencies=cross_market(accepted),
            correlated_opportunities=correlated,
            sportsbook_differences=sportsbook_differences(groups),
            price_movements=price_movements(
                groups, prior, self._min_peer_books, self._min_move
            ),
            skipped_quotes=pd.DataFrame(
                [vars(quote) for quote in skipped],
                columns=list(SkippedQuote.__annotations__),
            ),
        )
