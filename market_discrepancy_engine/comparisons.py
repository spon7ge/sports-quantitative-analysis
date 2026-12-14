"""Price, payout-dominance, and movement checks for standalone offers."""

from collections import defaultdict
from itertools import combinations
from math import ceil, floor
from statistics import median

import pandas as pd

from .models import Selection
from .quotes import EPSILON, Quote


def expected_value(decimal: float, p_win: float, p_loss: float) -> float:
    """Return expected profit per unit staked, with zero profit on refunds."""
    return p_win * (decimal - 1) - p_loss


def family(selection: Selection) -> tuple:
    market = selection.market
    if market in {"moneyline", "spread"}:
        return ("margin", selection.side)
    return (market, selection.side, selection.team, selection.player_id, selection.stat)


def _settlement_bounds(selection: Selection) -> tuple[int, int]:
    """Last losing and first winning integer scores in the favorable direction."""
    line = selection.line or 0
    if selection.market == "spread" or selection.side == "under":
        line = -line
    last_loss, first_win = ceil(line) - 1, floor(line) + 1
    if selection.market in {"moneyline", "spread"}:
        # An NBA final score with overtime cannot have a zero margin.
        last_loss = -1 if last_loss == 0 else last_loss
        first_win = 1 if first_win == 0 else first_win
    return last_loss, first_win


def _linked_totals(a: Selection, b: Selection) -> bool:
    # Game points are at least either team's points. The ordering reverses for unders.
    ordered = ("total", "team_total") if a.side == "over" else ("team_total", "total")
    return (a.market, b.market) == ordered


def cross_market(offers: list[Quote]) -> pd.DataFrame:
    groups: dict[tuple, list[Quote]] = defaultdict(list)
    for offer in offers:
        selection = offer.selection
        group = (
            ("score_total", selection.side)
            if selection.market in {"total", "team_total"}
            else family(selection)
        )
        groups[offer.book, group].append(offer)
    rows = []
    for group in groups.values():
        bounds = {quote: _settlement_bounds(quote.selection) for quote in group}
        for left, right in combinations(group, 2):
            for better, worse in ((left, right), (right, left)):
                a, b = better.selection, worse.selection
                linked = _linked_totals(a, b)
                if not linked and family(a) != family(b):
                    continue
                a_loss, a_win = bounds[better]
                b_loss, b_win = bounds[worse]
                gap = better.decimal - worse.decimal
                if a_loss > b_loss or a_win > b_win or gap < -EPSILON:
                    continue
                if (
                    not linked
                    and bounds[better] == bounds[worse]
                    and (a.market == b.market or gap <= EPSILON)
                ):
                    continue
                rows.append(
                    (
                        better.book,
                        better.selection,
                        worse.selection,
                        better.decimal,
                        worse.decimal,
                        better.fetched_at,
                        worse.fetched_at,
                    )
                )
                break
    return pd.DataFrame(
        rows,
        columns=[
            "book",
            "better_selection",
            "worse_selection",
            "better_decimal",
            "worse_decimal",
            "better_fetched_at",
            "worse_fetched_at",
        ],
    )


def sportsbook_differences(groups: dict[Selection, list[Quote]]) -> pd.DataFrame:
    rows = []
    for selection, quotes in groups.items():
        if len(quotes) < 2:
            continue
        worst, *_, best = sorted(quotes, key=lambda quote: (quote.decimal, quote.book))
        if best.decimal - worst.decimal <= EPSILON:
            continue
        rows.append(
            (
                selection,
                len(quotes),
                best.book,
                best.decimal,
                best.fetched_at,
                worst.book,
                worst.decimal,
                worst.fetched_at,
                best.decimal - worst.decimal,
                worst.implied - best.implied,
                "informational_price_spread",
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "selection",
            "book_count",
            "best_book",
            "best_decimal",
            "best_fetched_at",
            "worst_book",
            "worst_decimal",
            "worst_fetched_at",
            "decimal_spread",
            "implied_probability_spread",
            "category",
        ],
    ).sort_values("implied_probability_spread", ascending=False, ignore_index=True)


def _direction(change: float | None, threshold: float) -> str | None:
    if change is None or abs(change) < max(threshold - EPSILON, EPSILON):
        return None
    return "shorten" if change > 0 else "lengthen"


def price_movements(
    groups: dict[Selection, list[Quote]],
    history: list[Quote],
    min_peers: int,
    min_move: float,
) -> pd.DataFrame:
    historical: dict[tuple[str, Selection], list[Quote]] = defaultdict(list)
    for quote in history:
        historical[quote.book, quote.selection].append(quote)
    rows = []
    for selection, quotes in groups.items():
        for quote in quotes:
            peers = [other.implied for other in quotes if other.book != quote.book]
            consensus = median(peers) if len(peers) >= min_peers else None
            gap = consensus - quote.implied if consensus is not None else None
            previous = max(
                (
                    past
                    for past in historical[quote.book, selection]
                    if past.fetched_at < quote.fetched_at
                ),
                key=lambda past: past.fetched_at,
                default=None,
            )
            change = quote.implied - previous.implied if previous is not None else None
            observed = _direction(change, min_move)
            potential = _direction(gap, min_move)
            if potential or observed:
                rows.append(
                    (
                        quote.book,
                        selection,
                        quote.fetched_at,
                        quote.implied,
                        len(peers),
                        consensus,
                        gap,
                        potential,
                        previous.fetched_at if previous else None,
                        previous.implied if previous else None,
                        change,
                        observed,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "book",
            "selection",
            "fetched_at",
            "market_implied_probability",
            "peer_count",
            "peer_implied_probability",
            "peer_gap",
            "potential_direction",
            "previous_fetched_at",
            "previous_implied_probability",
            "observed_implied_change",
            "observed_direction",
        ],
    )
