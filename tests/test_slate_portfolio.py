import numpy as np
import pandas as pd
import pytest
from contract_pricing_engine.contract_pricing import ContractPricingEngine
from game_simulation_engine.minutes.rotations_helper import load_rotowire_matchups
from market_discrepancy_engine.models import DiscrepancyReport, Selection
from portfolio_optimization_engine import PortfolioOptimizationEngine
from portfolio_optimization_engine.slate_portfolio import (
    best_quotes,
    net_returns,
    single_portfolio_books,
    size_slate,
    tip_times,
)
from src.scrapers.snapshot_io import write_snapshot


def _side(team, n=5, status="confirmed"):
    return {
        "team": team,
        "status": status,
        "lineup": [{"name": f"{team} {i}", "position": "G"} for i in range(n)],
        "may_not_play": [],
    }


def _lineups(*games):
    return {
        "source": "rotowire",
        "url": "https://example.test",
        "fetched_at": "2026-12-14T19:00:00-08:00",
        "games": [{"away": _side(a), "home": _side(h)} for a, h in games],
    }


def test_single_portfolio_books_leaves_pickem_platforms_on_dfs():
    assert single_portfolio_books(("novig", "fanduel", "prophetx")) == (
        "novig",
        "fanduel",
        "prophetx",
    )

    for books in (("novig", "prizepicks"), ("underdog",), ("Underdogs",)):
        with pytest.raises(ValueError, match="DFS"):
            single_portfolio_books(books)


def test_single_portfolio_books_requires_a_sportsbook():
    with pytest.raises(ValueError, match="sportsbook"):
        single_portfolio_books(())


def test_matchups_come_from_the_newest_snapshot_of_the_slate_date(tmp_path):
    write_snapshot(
        tmp_path / "rotowire_nba_2026-12-14_120000.parquet",
        _lineups(("BKN", "DET")),
    )
    newest = _lineups(("BKN", "DET"), ("NOP", "LAL"))
    newest["games"].append({"away": _side(None, 0), "home": _side(None, 0)})
    write_snapshot(tmp_path / "rotowire_nba_2026-12-14_190000.parquet", newest)
    write_snapshot(
        tmp_path / "rotowire_nba_2026-12-15_090000.parquet",
        _lineups(("MIA", "CHI")),
    )

    assert load_rotowire_matchups(tmp_path, "2026-12-14") == [
        ("BKN", "DET"),
        ("NOP", "LAL"),
    ]


def test_matchups_without_a_snapshot_for_the_date_raise(tmp_path):
    write_snapshot(
        tmp_path / "rotowire_nba_2026-12-13_190000.parquet",
        _lineups(("BKN", "DET")),
    )
    with pytest.raises(ValueError, match="2026-12-14"):
        load_rotowire_matchups(tmp_path, "2026-12-14")


def _pinnacle_team(*games):
    return {
        "source": "pinnacle",
        "fetched_at": "2026-12-14T14:00:00-08:00",
        "games": [
            {"start_time": start, "participants": list(teams), "team_markets": {}}
            for teams, start in games
        ],
    }


def test_tip_times_cover_games_that_left_later_boards(tmp_path):
    board_dir = tmp_path / "pinnacle" / "nba"
    board_dir.mkdir(parents=True)
    write_snapshot(
        board_dir / "pinnacle_nba_2026-12-14_140000_team.parquet",
        _pinnacle_team(
            (("Brooklyn Nets", "Detroit Pistons"), "2026-12-15T00:00:00Z"),
            (("New Orleans Pelicans", "Los Angeles Lakers"), "2026-12-15T03:00:00Z"),
        ),
    )
    # Started games drop off; a moved tip time is taken from the newer board.
    write_snapshot(
        board_dir / "pinnacle_nba_2026-12-14_190000_team.parquet",
        _pinnacle_team(
            (("New Orleans Pelicans", "Los Angeles Lakers"), "2026-12-15T03:10:00Z"),
        ),
    )
    write_snapshot(
        board_dir / "pinnacle_nba_2026-12-14_190000_props.parquet",
        {"source": "pinnacle", "games": []},
    )

    tips = tip_times(tmp_path, "2026-12-14")

    assert tips == {
        frozenset({"bkn", "det"}): pd.Timestamp("2026-12-15T00:00:00Z"),
        frozenset({"nop", "lal"}): pd.Timestamp("2026-12-15T03:10:00Z"),
    }


def test_tip_times_without_boards_are_empty(tmp_path):
    assert tip_times(tmp_path, "2026-12-14") == {}


def _pricing(home, away, home_pts, away_pts, points):
    sims = range(len(home_pts))
    games = pd.DataFrame({"sim": sims, "home_pts": home_pts, "away_pts": away_pts})
    players = pd.DataFrame(
        {
            "sim": sims,
            "player_id": points[0],
            "min": [0 if p is None else 34 for p in points[1]],
            "pts": [p or 0 for p in points[1]],
        }
    )
    return ContractPricingEngine(players, games, home=home, away=away)


@pytest.fixture
def pricers():
    return {
        "BKN @ DET": _pricing(
            "DET",
            "BKN",
            [110, 99, 108, 90],
            [98, 102, 100, 98],
            (7, [25, None, 18, 30]),
        ),
        "NOP @ LAL": _pricing(
            "LAL", "NOP", [101, 120, 95, 104], [100, 99, 110, 97], (9, [12, 15, 20, 8])
        ),
    }


def _report(rows):
    columns = ["book", "selection", "fetched_at", "market_decimal", "expected_value"]
    return DiscrepancyReport(
        as_of=pd.Timestamp("2026-12-15T03:00:00Z"),
        missing_books=(),
        individual_mispricing=pd.DataFrame(rows, columns=columns),
        cross_market_inconsistencies=pd.DataFrame(),
        correlated_opportunities=pd.DataFrame(),
        sportsbook_differences=pd.DataFrame(),
        price_movements=pd.DataFrame(),
        skipped_quotes=pd.DataFrame(),
    )


_HOME_ML = Selection("moneyline", "home")
_PTS_OVER = Selection("player_prop", "over", 19.5, player_id=7, stat="points")


def test_best_quotes_keep_the_same_selection_in_different_games():
    fetched = "2026-12-15T02:58:00Z"
    reports = {
        "BKN @ DET": _report(
            [
                ("fanduel", _HOME_ML, fetched, 1.9, 0.05),
                ("draftkings", _HOME_ML, fetched, 2.0, 0.10),
                ("bovada", _PTS_OVER, fetched, 3.0, 0.50),
                ("pinnacle", _PTS_OVER, fetched, 1.5, -0.20),
            ]
        ),
        "NOP @ LAL": _report([("FanDuel", _HOME_ML, fetched, 2.2, 0.08)]),
    }

    picked = best_quotes(reports, books=("fanduel", "draftkings", "pinnacle"))

    assert list(picked["game"]) == ["BKN @ DET", "NOP @ LAL"]
    assert list(picked["book"]) == ["draftkings", "FanDuel"]
    assert (picked["selection"] == _HOME_ML).all()
    assert list(picked.index) == [0, 1]


def test_best_quotes_cap_candidates_by_expected_value():
    fetched = "2026-12-15T02:58:00Z"
    reports = {
        "BKN @ DET": _report(
            [
                ("fanduel", _HOME_ML, fetched, 2.0, 0.05),
                ("fanduel", _PTS_OVER, fetched, 2.5, 0.30),
            ]
        ),
        "NOP @ LAL": _report([("fanduel", _HOME_ML, fetched, 2.2, 0.10)]),
    }

    picked = best_quotes(reports, books=("fanduel",), max_candidates=2)

    assert list(picked["expected_value"]) == [0.30, 0.10]


def test_best_quotes_leave_out_alternate_lines():
    fetched = "2026-12-15T02:58:00Z"
    alternate = Selection("player_prop", "over", 35.5, player_id=7, stat="points")
    rows = pd.DataFrame(
        [
            ("novig", _PTS_OVER, fetched, 1.91, 0.04, True),
            ("novig", alternate, fetched, 9.0, 2.50, False),
            ("fanduel", _HOME_ML, fetched, 1.87, 0.03, True),
        ],
        columns=[*_report([]).individual_mispricing.columns, "is_main"],
    )
    report = _report([])
    report = DiscrepancyReport(
        as_of=report.as_of,
        missing_books=(),
        individual_mispricing=rows,
        cross_market_inconsistencies=report.cross_market_inconsistencies,
        correlated_opportunities=report.correlated_opportunities,
        sportsbook_differences=report.sportsbook_differences,
        price_movements=report.price_movements,
        skipped_quotes=report.skipped_quotes,
    )

    picked = best_quotes({"BKN @ DET": report}, books=("novig", "fanduel"))

    assert list(picked["selection"]) == [_PTS_OVER, _HOME_ML]
    assert alternate not in set(picked["selection"])


def test_best_quotes_with_nothing_positive_is_empty_with_columns():
    picked = best_quotes({"BKN @ DET": _report([])}, books=("fanduel",))

    assert picked.empty
    assert {"game", "book", "selection", "market_decimal"} <= set(picked.columns)


def test_net_returns_settle_each_candidate_on_its_own_games_draws(pricers):
    candidates = pd.DataFrame(
        {
            "game": ["BKN @ DET", "NOP @ LAL", "BKN @ DET"],
            "selection": [_HOME_ML, _HOME_ML, _PTS_OVER],
            "market_decimal": [2.0, 2.2, 3.0],
        }
    )

    returns = net_returns(candidates, pricers)

    np.testing.assert_allclose(returns[0], [1, -1, 1, -1])
    np.testing.assert_allclose(returns[1], [1.2, 1.2, -1, 1.2])
    # The player sat out the second draw, which voids and refunds the bet.
    np.testing.assert_allclose(returns[2], [2, 0, -1, 2])


def test_net_returns_reject_games_with_different_draw_counts(pricers):
    pricers["NOP @ LAL"] = _pricing("LAL", "NOP", [101, 120], [100, 99], (9, [12, 15]))
    candidates = pd.DataFrame(
        {
            "game": ["BKN @ DET", "NOP @ LAL"],
            "selection": [_HOME_ML, _HOME_ML],
            "market_decimal": [2.0, 2.2],
        }
    )

    with pytest.raises(ValueError, match="same number of simulations"):
        net_returns(candidates, pricers)


def _slate_candidates(n_games=3, per_game=3, n_sims=400, seed=0):
    rng = np.random.default_rng(seed)
    rows, columns = [], {}
    for g in range(n_games):
        for k in range(per_game):
            i = len(rows)
            rows.append(
                {
                    "game": f"game {g}",
                    "book": "fanduel",
                    "selection": Selection(
                        "player_prop",
                        "over",
                        10.5,
                        player_id=100 * g + k % 2,
                        stat="points",
                    ),
                    "market_decimal": 2.0,
                }
            )
            # Each bet wins 60% of the time at even money.
            columns[i] = np.where(rng.random(n_sims) < 0.6, 1.0, -1.0)
    return pd.DataFrame(rows), pd.DataFrame(columns)


def test_size_slate_respects_position_player_game_and_total_caps():
    candidates, returns = _slate_candidates()
    limits = {
        "max_total_fraction": 0.05,
        "max_position_fraction": 0.01,
        "max_player_fraction": 0.015,
        "max_game_fraction": 0.02,
    }

    positions, result = size_slate(
        candidates,
        returns,
        PortfolioOptimizationEngine(),
        bankroll=1_000.0,
        risk_aversion=3.0,
        **limits,
    )

    tol = 1e-8
    assert result.weights.max() <= limits["max_position_fraction"] + tol
    assert result.weights.sum() <= limits["max_total_fraction"] + tol
    exposures = result.factor_exposures
    players = exposures[exposures.index.str.startswith("player:")]
    games = exposures[exposures.index.str.startswith("game:")]
    assert players.max() <= limits["max_player_fraction"] + tol
    assert games.max() <= limits["max_game_fraction"] + tol
    # Three games at the 2% game cap would exceed the 5% total, so the
    # total binds and money is spread across games.
    assert result.weights.sum() == pytest.approx(limits["max_total_fraction"], abs=1e-6)
    assert (games > 1e-6).sum() == 3
    assert result.positions.sum() + result.cash == pytest.approx(1_000.0)
    assert set(positions["game"]) == {"game 0", "game 1", "game 2"}
    assert positions["stake"].is_monotonic_decreasing
    assert positions["expected_return_per_unit"].iloc[0] == pytest.approx(
        returns[positions.index[0]].mean()
    )


def test_size_slate_counts_a_player_once_across_their_bets():
    candidates, returns = _slate_candidates(n_games=1, per_game=4)

    _, result = size_slate(
        candidates,
        returns,
        PortfolioOptimizationEngine(),
        bankroll=1_000.0,
        risk_aversion=3.0,
        max_total_fraction=0.10,
        max_position_fraction=0.01,
        max_player_fraction=0.012,
        max_game_fraction=0.10,
    )

    # Players 0 and 1 each have two bets; both together stay under 1.2%.
    assert result.factor_exposures["player:0"] <= 0.012 + 1e-8
    assert result.factor_exposures["player:1"] <= 0.012 + 1e-8


def test_size_slate_rejects_misaligned_returns():
    candidates, returns = _slate_candidates()

    with pytest.raises(ValueError, match="returns"):
        size_slate(
            candidates,
            returns.iloc[:, :-1],
            PortfolioOptimizationEngine(),
            bankroll=1_000.0,
            risk_aversion=3.0,
            max_total_fraction=0.05,
            max_position_fraction=0.01,
            max_player_fraction=0.02,
            max_game_fraction=0.02,
        )
