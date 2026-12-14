import pandas as pd
import pytest
from market_discrepancy_engine import Selection
from market_discrepancy_engine.models import DiscrepancyReport


@pytest.fixture
def tables():
    from game_simulation_engine.report_tables import BetReportTables

    return BetReportTables({7: "Example Player"}, home="SAC", away="NOP")


def test_pricing_view_shows_player_and_distinguishes_odds_from_pickem_payout(tables):
    board = pd.DataFrame(
        [
            {
                "book": "pinnacle",
                "player_id": 7,
                "player": "Scraped Alias",
                "market": "player_prop",
                "stat": "points_rebounds_assists",
                "side": "over",
                "line": 25.5,
                "market_american": -110,
                "p_win": 0.6,
            },
            {
                "book": "prizepicks",
                "player_id": 8,
                "player": "Other Player",
                "market": "player_prop",
                "stat": "points",
                "side": "under",
                "line": 20.5,
                "payout_multiplier": 1.65,
            },
        ],
        index=[9, 3],
    )
    with_view = tables.pricing(board)

    assert with_view.index.tolist() == [9, 3]
    assert with_view.loc[9, ["Player", "Market", "Side", "Line"]].tolist() == [
        "Example Player",
        "Points + Rebounds + Assists",
        "Over",
        25.5,
    ]
    assert with_view.loc[9, "Odds (Decimal)"] == pytest.approx(1.91)
    assert with_view.loc[9, "Win %"] == 60
    assert with_view.loc[3, "Player"] == "Other Player"
    assert pd.isna(with_view.loc[3, "Odds (Decimal)"])
    assert with_view.loc[3, "Pick’em Payout (×)"] == 1.65
    assert "Odds (Decimal)" not in board


def test_discrepancy_views_show_single_bets_and_readable_pair_legs(tables):
    prop = Selection("player_prop", "under", 20.5, player_id=7, stat="points")
    spread = Selection("spread", "home", -3.5)
    report = DiscrepancyReport(
        as_of=pd.Timestamp("2026-12-13T23:00:00Z"),
        missing_books=(),
        individual_mispricing=pd.DataFrame(
            [
                {
                    "selection": prop,
                    "book": "one",
                    "market_decimal": 1.9,
                    "expected_value": 0.06,
                },
                {
                    "selection": spread,
                    "book": "two",
                    "market_decimal": 2.1,
                    "expected_value": 0.03,
                },
            ]
        ),
        cross_market_inconsistencies=pd.DataFrame(),
        correlated_opportunities=pd.DataFrame(
            [
                {
                    "leg_a": prop,
                    "leg_b": spread,
                    "leg_a_book": "one",
                    "leg_b_book": "two",
                    "kind": "unquoted_pair",
                    "correlation": 0.4,
                }
            ]
        ),
        sportsbook_differences=pd.DataFrame(),
        price_movements=pd.DataFrame(),
        skipped_quotes=pd.DataFrame([{"selection": (prop, spread), "reason": "stale"}]),
    )

    views = tables.discrepancies(report)
    single = views["individual_mispricing"]
    assert "selection" not in single
    assert single.loc[
        0, ["Player", "Market", "Side", "Line", "Odds (Decimal)", "EV %"]
    ].tolist() == ["Example Player", "Points", "Under", 20.5, 1.9, 6.0]
    assert single.loc[1, ["Market", "Side", "Line"]].tolist() == ["Spread", "SAC", -3.5]
    pair = views["correlated_opportunities"].iloc[0]
    assert pair["Leg A"] == "Example Player · Points · Under 20.5"
    assert pair["Leg B"] == "Spread · SAC -3.5"
    assert pair["Leg A Odds (Decimal)"] == 1.9
    assert pair["Leg B Odds (Decimal)"] == 2.1
    assert "Selection(" not in views["skipped_quotes"].iloc[0]["Selection"]
    assert report.individual_mispricing.loc[0, "selection"] is prop


def test_portfolio_view_shows_stake_bankroll_percent_and_unknown_player_id(tables):
    positions = pd.DataFrame(
        [
            {
                "selection": Selection(
                    "player_prop", "over", 4.5, player_id=8, stat="rebounds"
                ),
                "book": "one",
                "market_decimal": 1.85,
                "expected_return_per_unit": 0.0731,
                "weight": 0.00862,
                "stake": 8.623,
            }
        ]
    )
    view = tables.portfolio(positions)

    assert view.loc[0, ["Player", "Market", "Side", "Line"]].tolist() == [
        "Player #8",
        "Rebounds",
        "Over",
        4.5,
    ]
    assert view.loc[0, ["Odds (Decimal)", "EV %", "Bankroll %", "Stake"]].tolist() == [
        1.85,
        7.31,
        0.86,
        8.62,
    ]
    assert tables.portfolio(positions.iloc[:0]).empty
