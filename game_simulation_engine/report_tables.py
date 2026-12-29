"""Compact notebook views of pricing, discrepancy, and sizing results."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class Selection:
    market: str
    side: str
    line: float | None = None
    team: str | None = None
    player_id: int | None = None
    stat: str | None = None


class DiscrepancyReport(Protocol):
    individual_mispricing: pd.DataFrame
    cross_market_inconsistencies: pd.DataFrame
    correlated_opportunities: pd.DataFrame
    sportsbook_differences: pd.DataFrame
    price_movements: pd.DataFrame
    skipped_quotes: pd.DataFrame

_ODDS = "Odds (Decimal)"
_TERMS = ["Player", "Market", "Side", "Line"]
_COMBO_MARKETS = {
    "points_rebounds_assists": "Points + Rebounds + Assists",
    "points_rebounds": "Points + Rebounds",
    "points_assists": "Points + Assists",
    "rebounds_assists": "Rebounds + Assists",
}


def _title(value: str | None) -> str:
    return value.replace("_", " ").title() if isinstance(value, str) else ""


def _metrics(frame: pd.DataFrame, fields: Mapping[str, str]) -> pd.DataFrame:
    view = frame.filter(items=fields).rename(columns=fields)
    for column in view.select_dtypes(include="number"):
        if column.endswith(" %") or column.endswith(" (pp)"):
            view[column] = view[column] * 100
    return view.round(2)


class BetReportTables:
    """Make display-only tables without changing modeled odds or position sizes."""

    def __init__(
        self, player_names: Mapping[int, str], *, home: str, away: str
    ) -> None:
        self._names = player_names
        self._teams = {"home": home, "away": away}

    def player_name(self, player_id: int) -> str:
        return self._names.get(player_id) or f"Player #{player_id}"

    def pricing(self, board: pd.DataFrame) -> pd.DataFrame:
        selections = (
            Selection(
                row.market, row.side, row.line, player_id=row.player_id, stat=row.stat
            )
            for row in board.itertuples(index=False)
        )
        terms = pd.DataFrame(
            (self._terms(selection) for selection in selections),
            index=board.index,
            columns=_TERMS,
        )
        if "player" in board and "player_id" in board:
            names = board["player_id"].map(self._names)
            terms["Player"] = names.combine_first(board["player"]).fillna(
                terms["Player"]
            )
        american = pd.to_numeric(board["market_american"], errors="coerce")
        # Pick'em multipliers are not the offered decimal odds of standalone bets.
        if "payout_multiplier" in board:
            american = american.mask(board["payout_multiplier"].notna())
        american = american.where(american.abs().ge(100))
        decimal = 1 + (american / 100).where(american.gt(0), 100 / -american)
        return self._with_terms(
            board.assign(market_decimal=decimal),
            terms,
            {
                "market_decimal": _ODDS,
                "payout_multiplier": "Pick’em Payout (×)",
                "fair_decimal": "Fair Odds (Decimal)",
                "p_win": "Win %",
                "p_push": "Push %",
                "p_void": "Void %",
            },
        )

    def discrepancies(self, report: DiscrepancyReport) -> dict[str, pd.DataFrame]:
        offers = report.individual_mispricing
        odds = {
            (row.selection, row.book): row.market_decimal
            for row in offers.itertuples(index=False)
        }
        pairs = report.correlated_opportunities
        if not pairs.empty:
            pairs = pairs.assign(
                leg_a_decimal=[
                    odds.get((r.leg_a, r.leg_a_book)) for r in pairs.itertuples()
                ],
                leg_b_decimal=[
                    odds.get((r.leg_b, r.leg_b_book)) for r in pairs.itertuples()
                ],
            )
        movements = report.price_movements
        if "market_implied_probability" in movements:
            movements = movements.assign(
                market_decimal=1 / movements["market_implied_probability"]
            )
        return {
            "individual_mispricing": self._single(
                offers,
                {
                    "market_decimal": _ODDS,
                    "fair_decimal": "Fair Odds (Decimal)",
                    "expected_value": "EV %",
                    "p_win": "Win %",
                    "direction": "Finding",
                },
            ),
            "cross_market_inconsistencies": self._multiple(
                report.cross_market_inconsistencies,
                {"better_selection": "Better Bet", "worse_selection": "Worse Bet"},
                {
                    "better_decimal": "Better Odds (Decimal)",
                    "worse_decimal": "Worse Odds (Decimal)",
                },
            ),
            "correlated_opportunities": self._multiple(
                pairs,
                {"leg_a": "Leg A", "leg_b": "Leg B"},
                {
                    "leg_a_book": "Leg A Book",
                    "leg_a_decimal": "Leg A Odds (Decimal)",
                    "leg_b_book": "Leg B Book",
                    "leg_b_decimal": "Leg B Odds (Decimal)",
                    "market_decimal": "Parlay Odds (Decimal)",
                    "correlation": "Correlation",
                    "expected_value": "EV %",
                    "kind": "Finding",
                },
            ),
            "sportsbook_differences": self._single(
                report.sportsbook_differences,
                {
                    "best_book": "Best Book",
                    "best_decimal": "Best Odds (Decimal)",
                    "worst_book": "Worst Book",
                    "worst_decimal": "Worst Odds (Decimal)",
                    "implied_probability_spread": "Gap (pp)",
                },
            ),
            "price_movements": self._single(
                movements,
                {
                    "market_decimal": _ODDS,
                    "market_implied_probability": "Implied %",
                    "peer_implied_probability": "Peer Implied %",
                    "peer_gap": "Gap (pp)",
                    "potential_direction": "Signal",
                    "observed_direction": "Observed Move",
                },
            ),
            "skipped_quotes": self._multiple(
                report.skipped_quotes,
                {"selection": "Selection"},
                {"reason": "Reason"},
            ),
        }

    def portfolio(self, positions: pd.DataFrame) -> pd.DataFrame:
        return self._single(
            positions,
            {
                "market_decimal": _ODDS,
                "expected_return_per_unit": "EV %",
                "weight": "Bankroll %",
                "stake": "Stake",
            },
        )

    def _single(self, frame: pd.DataFrame, fields: Mapping[str, str]) -> pd.DataFrame:
        terms = pd.DataFrame(
            [self._terms(selection) for selection in frame.get("selection", ())],
            index=frame.index,
            columns=_TERMS,
        )
        return self._with_terms(frame, terms, fields)

    def _multiple(
        self,
        frame: pd.DataFrame,
        selections: Mapping[str, str],
        fields: Mapping[str, str],
    ) -> pd.DataFrame:
        terms = frame.filter(items=selections).rename(columns=selections)
        for column in terms:
            terms[column] = terms[column].map(self._label)
        return self._with_terms(frame, terms, fields)

    @staticmethod
    def _with_terms(
        frame: pd.DataFrame, terms: pd.DataFrame, fields: Mapping[str, str]
    ) -> pd.DataFrame:
        return pd.concat(
            [_metrics(frame, {"book": "Book"}), terms, _metrics(frame, fields)], axis=1
        )

    def _terms(self, selection: Selection) -> tuple[str, str, str, float | None]:
        player = ""
        if pd.notna(selection.player_id):
            player = self.player_name(int(selection.player_id))
        side = self._teams.get(selection.side, _title(selection.side))
        market = _title(selection.market)
        if selection.market == "player_prop" and isinstance(selection.stat, str):
            market = _COMBO_MARKETS.get(selection.stat, _title(selection.stat))
        elif selection.market == "team_total" and selection.team:
            market = f"{self._teams.get(selection.team, selection.team)} Team Total"
        elif selection.market == "total":
            market = "Game Total"
        return player, market, side, selection.line

    def _label(self, selection: Selection | tuple | None) -> str:
        if isinstance(selection, tuple):
            return " / ".join(self._label(leg) for leg in selection)
        if not isinstance(selection, Selection):
            return ""
        player, market, side, line = self._terms(selection)
        if pd.notna(line):
            side += f" {line:+g}" if selection.market == "spread" else f" {line:g}"
        return " · ".join(part for part in (player, market, side) if part)
