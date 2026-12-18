from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from contract_pricing_engine.contract_pricing import ContractPricingEngine
from market_discrepancy_engine import MarketDiscrpancyEngine, ParlayQuote, Selection
from src.scrapers.snapshot_io import write_snapshot

AS_OF = datetime(2026, 12, 14, 1, 59, tzinfo=UTC)
RECENT = AS_OF - timedelta(minutes=2)


@pytest.fixture
def pricing():
    sims = range(8)
    games = pd.DataFrame(
        {
            "sim": sims,
            "home_pts": [110, 108, 99, 120, 110, 115, 98, 118],
            "away_pts": [100, 103, 105, 110, 115, 112, 106, 108],
        }
    )
    players = pd.DataFrame(
        {
            "sim": sims,
            "player_id": 7,
            "min": [30, 30, 0, 30, 0, 30, 30, 30],
            "pts": [24, 20, 0, 25, 0, 15, 12, 23],
        }
    ).iloc[::-1]
    return ContractPricingEngine(players, games, home="SAC", away="NOP")


@pytest.fixture
def engine(pricing):
    return MarketDiscrpancyEngine(pricing, min_joint_decisions=1)


def quote(book, market, side, line, american, *, at=RECENT, **terms):
    return {
        "book": book,
        "market": market,
        "side": side,
        "line": line,
        "market_american": american,
        "fetched_at": at,
        **terms,
    }


def test_settlement_draws_are_aligned_with_pushes_and_voids(pricing):
    states = pricing.settlement_draws(
        "player_prop", "over", 20, player_id=7, stat="points"
    )
    assert states[:2].tolist() == [1, 0]
    assert pd.isna(states[2])
    assert states[3] == 1


def test_alternate_lines_keep_their_flag_on_the_mispricing_report(engine):
    report = engine.analyze(
        pd.DataFrame(
            [
                quote(
                    "novig",
                    "player_prop",
                    "over",
                    10.5,
                    150,
                    player_id=7,
                    stat="points",
                    is_main=True,
                ),
                quote(
                    "novig",
                    "player_prop",
                    "over",
                    40.5,
                    1500,
                    player_id=7,
                    stat="points",
                    is_main=False,
                ),
            ]
        ),
        as_of=AS_OF,
    )

    flagged = report.individual_mispricing.set_index(
        report.individual_mispricing["selection"].map(lambda s: s.line)
    )
    assert bool(flagged.loc[10.5, "is_main"]) is True
    assert bool(flagged.loc[40.5, "is_main"]) is False


def test_individual_mispricing_uses_stake_refunds_and_real_payout(engine):
    report = engine.analyze(
        pd.DataFrame(
            [
                quote("one", "spread", "SAC", -5, "+200"),
                quote("two", "spread", "home", -5, -400),
                quote("three", "spread", "home", -5, "+133.333"),
            ]
        ),
        as_of=AS_OF,
    )
    positive, negative = (
        report.individual_mispricing.set_index("book").loc[book]
        for book in ("one", "two")
    )
    assert positive.fair_probability == pytest.approx(3 / 7)
    assert positive.fair_decimal == pytest.approx(7 / 3)
    assert positive.market_implied_probability == pytest.approx(1 / 3)
    assert positive.expected_value == pytest.approx(0.25)
    assert positive.p_push == pytest.approx(1 / 8)
    assert positive.direction == "underpriced"
    assert negative.expected_value == pytest.approx(-0.40625)
    assert negative.direction == "overpriced"
    assert report.skipped_quotes["reason"].tolist() == ["invalid American odds"]


def test_cross_market_inconsistency_uses_settlement_and_same_book(engine):
    report = engine.analyze(
        pd.DataFrame(
            [
                quote("one", "moneyline", "Sacramento Kings", None, 120),
                quote("one", "spread", "home", -3.5, 110),
                quote("one", "spread", "SAC", 0.5, 105),
                quote("one", "total", "under", 215, 120),
                quote("one", "total", "under", 214.5, 120),
                quote("two", "spread", "home", -4.5, 100),
            ]
        ),
        as_of=AS_OF,
    )
    pairs = {
        (
            row.better_selection.market,
            row.better_selection.line,
            row.worse_selection.line,
        )
        for row in report.cross_market_inconsistencies.itertuples()
    }
    # Including overtime, winning the moneyline also wins a +0.5 spread, and
    # the better-priced moneyline dominates both the equivalent and harder lines.
    assert pairs == {
        ("moneyline", None, -3.5),
        ("moneyline", None, 0.5),
        ("total", 215, 214.5),
    }
    assert set(report.cross_market_inconsistencies["book"]) == {"one"}


def test_game_and_team_total_dominance_respects_the_side(engine):
    report = engine.analyze(
        pd.DataFrame(
            [
                quote("one", "total", "over", 110, 110),
                quote("one", "team_total", "over", 110, 110, team="SAC"),
                quote("one", "team_total", "over", 110, 150, team="NOP"),
                quote("one", "total", "under", 110, 110),
                quote("one", "team_total", "under", 110, 110, team="SAC"),
            ]
        ),
        as_of=AS_OF,
    )
    assert {
        (row.better_selection, row.worse_selection)
        for row in report.cross_market_inconsistencies.itertuples()
    } == {
        (
            Selection("total", "over", 110),
            Selection("team_total", "over", 110, team="home"),
        ),
        (
            Selection("team_total", "under", 110, team="home"),
            Selection("total", "under", 110),
        ),
    }


def test_sportsbook_differences_match_exact_contract_and_use_latest_quote(engine):
    board = pd.DataFrame(
        [
            quote("one", "spread", "home", -5.5, 150, at=RECENT - timedelta(minutes=1)),
            quote("one", "spread", "SAC", -5.5, 100),
            quote("two", "spread", "Sacramento Kings", -5.5, 120),
            quote("two", "spread", "home", -4.5, 300),
            quote(
                "three", "spread", "home", -5.5, 400, at=AS_OF + timedelta(seconds=1)
            ),
            quote("four", "spread", "home", -5.5, 450, at=AS_OF - timedelta(hours=1)),
            quote("underdog", "spread", "home", -5.5, 500),
        ]
    )
    board.attrs["missing_books"] = ["pinnacle"]
    report = engine.analyze(board, as_of=AS_OF.isoformat())
    (difference,) = report.sportsbook_differences.itertuples()
    assert (difference.best_book, difference.worst_book, difference.book_count) == (
        "two",
        "one",
        2,
    )
    assert difference.decimal_spread == pytest.approx(0.2)
    assert difference.category == "informational_price_spread"
    assert report.as_of == AS_OF
    assert report.missing_books == ("pinnacle",)
    assert set(report.skipped_quotes["reason"]) == {
        "quote after cutoff",
        "stale quote",
        "not a standalone sportsbook quote",
    }
    assert board.loc[0, "market_american"] == 150


def test_historical_and_potential_moves_are_separate_and_point_in_time(engine):
    current = pd.DataFrame(
        [
            quote("one", "total", "over", 215.5, 150),
            quote("two", "total", "over", 215.5, -110),
            quote("three", "total", "over", 215.5, -120),
        ]
    )
    history = pd.DataFrame(
        [
            quote("one", "total", "over", 215.5, 200, at=RECENT - timedelta(hours=1)),
            quote("one", "total", "over", 215.5, 100, at=AS_OF),
            quote("one", "total", "over", 214.5, 100, at=RECENT - timedelta(seconds=1)),
            quote("one", "total", "over", 215.5, 100, at=RECENT),
        ]
    )
    report = engine.analyze(current, history=history, as_of=AS_OF)
    row = report.price_movements.set_index("book").loc["one"]
    assert row.potential_direction == "shorten"
    assert row.peer_count == 2
    assert row.peer_implied_probability == pytest.approx((110 / 210 + 120 / 220) / 2)
    assert row.observed_direction == "shorten"
    assert row.observed_implied_change == pytest.approx(0.4 - 1 / 3)
    assert row.previous_fetched_at == RECENT - timedelta(hours=1)
    no_peers = engine.analyze(current.iloc[:1], history=history, as_of=AS_OF)
    assert no_peers.price_movements.iloc[0].potential_direction is None


def test_correlated_pairs_use_paired_draws_and_only_price_quoted_parlays(engine):
    ml = Selection("moneyline", "home")
    total = Selection("total", "over", 215.5)
    board = pd.DataFrame(
        [
            quote("one", "moneyline", "SAC", None, 110),
            quote("two", "total", "over", 215.5, 110),
        ]
    )
    report = engine.analyze(
        board,
        as_of=AS_OF,
        parlays=[ParlayQuote("three", (ml, total), 3.2, RECENT, "refund_unless_loss")],
    )
    pairs = report.correlated_opportunities.set_index("kind")
    assert pairs.loc["unquoted_pair", "p_independent_given_both_decisive"] == 0.3125
    assert pairs.loc["unquoted_pair", "p_both_win_given_both_decisive"] == 0.375
    assert pairs.loc["unquoted_pair", "correlation"] == pytest.approx(0.25819889)
    assert pd.isna(pairs.loc["unquoted_pair", "expected_value"])
    assert pairs.loc["quoted_parlay", "expected_value"] == pytest.approx(0.2)
    assert pairs.loc["quoted_parlay", "fair_decimal"] == pytest.approx(8 / 3)


def test_parlay_refund_does_not_override_a_losing_leg(engine):
    ml = Selection("moneyline", "home")
    prop = Selection("player_prop", "over", 20, player_id=7, stat="Points")
    report = engine.analyze(
        pd.DataFrame(),
        as_of=AS_OF,
        parlays=[ParlayQuote("one", (ml, prop), 3, RECENT, "refund_unless_loss")],
    )
    (row,) = report.correlated_opportunities.itertuples()
    assert row.n_both_decisive == 5
    assert row.p_win == pytest.approx(3 / 8)
    assert row.p_loss == pytest.approx(4 / 8)
    assert row.p_refund == pytest.approx(1 / 8)
    assert row.expected_value == pytest.approx(0.25)


def test_bad_inputs_are_reported_without_reusing_conflicting_prices(engine):
    board = pd.DataFrame(
        [
            quote("one", "total", "over", 215.5, 110),
            quote("one", "total", "over", 215.5, 120),
            quote("two", "total", "over", 215.5, 130, at=RECENT.replace(tzinfo=None)),
            quote(
                "three", "player_prop", "over", 10, 200, player_id=999, stat="points"
            ),
            quote("four", "total", "under", 215.5, None, odds_type="promo"),
        ]
    )
    parlay = ParlayQuote(
        "one",
        (Selection("moneyline", "home"), Selection("total", "over", 215.5)),
        4,
        RECENT,
        "reprice_on_push",
    )
    with pytest.raises(ValueError, match="timezone"):
        engine.analyze(board, as_of=AS_OF.replace(tzinfo=None))
    with pytest.raises(ValueError, match="missing columns"):
        engine.analyze(pd.DataFrame({"book": ["one"]}), as_of=AS_OF)
    report = engine.analyze(board, as_of=AS_OF, parlays=[parlay])
    assert report.individual_mispricing.empty
    assert report.correlated_opportunities.empty
    assert report.sportsbook_differences.empty
    assert report.price_movements.empty
    assert set(report.skipped_quotes["reason"]) == {
        "conflicting prices at the same timestamp",
        "fetched_at must include a timezone offset",
        "player not simulated: 999",
        "not a standalone sportsbook quote",
        "unsupported parlay settlement",
    }


def test_scraped_contract_board_flows_into_discrepancy_report(
    engine, pricing, tmp_path
):
    filename = "pinnacle_nba_2026-12-13_175700_team.parquet"
    write_snapshot(
        tmp_path / "pinnacle" / "nba" / filename,
        {
            "fetched_at": RECENT.isoformat(),
            "games": [
                {
                    "name": "New Orleans Pelicans @ Sacramento Kings",
                    "scheduled": "2026-12-14T02:00:00Z",
                    "team_markets": {
                        "total": [
                            {
                                "period": 0,
                                "lines": [
                                    {"side": "over", "points": 215.5, "american": 120}
                                ],
                            }
                        ]
                    },
                }
            ],
        },
    )
    board = pricing.price_scraped_odds(
        tmp_path, slate_date="2026-12-13", as_of=AS_OF.isoformat()
    )
    report = engine.analyze(board, as_of=AS_OF)
    (row,) = report.individual_mispricing.itertuples()
    assert row.book == "pinnacle"
    assert row.fetched_at == RECENT
    assert row.fair_probability == 0.5
    assert row.expected_value == pytest.approx(0.1)
    assert "novig" in report.missing_books
