import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from contract_pricing_engine.contract_pricing import ContractPricingEngine
from game_simulation_engine.report_tables import BetReportTables
from market_discrepancy_engine import MarketDiscrpancyEngine

_NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "game_simulation_engine" / "main.ipynb"
)
_AS_OF = "2026-12-13T23:00:00+00:00"


@pytest.fixture
def pricing():
    sims = range(6)
    games = pd.DataFrame(
        {
            "sim": sims,
            "home_pts": [110, 99, 108, 90, 120, 115],
            "away_pts": [98, 102, 100, 98, 110, 110],
        }
    )
    players = pd.DataFrame(
        {
            "sim": sims,
            "player_id": 7,
            "min": [34, 34, 0, 34, 34, 34],
            "pts": [25, 20, 0, 10, 26, 30],
        }
    ).iloc[::-1]
    return ContractPricingEngine(players, games, home="SAC", away="NOP")


def _quotes():
    return pd.DataFrame(
        [
            {
                "book": book,
                "market": market,
                "side": side,
                "line": line,
                "market_american": american,
                "player_id": 7 if market == "player_prop" else None,
                "stat": "points" if market == "player_prop" else None,
                "fetched_at": "2026-12-13T22:58:00+00:00",
            }
            for book, market, side, line, american in [
                ("fanduel", "player_prop", "over", 20, 200),
                ("draftkings", "player_prop", "over", 20, 150),
                ("novig", "player_prop", "over", 20, 400),
                ("fanduel", "player_prop", "over", 20.5, 250),
                ("pinnacle", "player_prop", "over", 21.5, 240),
                ("draftkings", "moneyline", "home", None, 150),
            ]
        ]
    )


def _run_portfolio_cell(pricing, board, namespace=None):
    cells = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    matches = [
        source
        for source in sources
        if "from portfolio_optimization_engine import PortfolioOptimizationEngine"
        in source
    ]
    assert len(matches) == 1, "expected one portfolio optimization cell"
    if namespace is None:
        namespace = {
            "pd": pd,
            "pricing": pricing,
            "display": lambda _: None,
            "bet_tables": BetReportTables(
                {7: "Example Player"}, home="SAC", away="NOP"
            ),
        }
    namespace["discrepancies"] = MarketDiscrpancyEngine(pricing).analyze(
        board, as_of=_AS_OF
    )
    exec(compile(matches[0], str(_NOTEBOOK), "exec"), namespace)
    return namespace


def test_notebook_optimizes_current_quotes_using_aligned_net_payouts(pricing):
    state = _run_portfolio_cell(pricing, _quotes())
    candidates = state["portfolio_candidates"]
    returns = state["portfolio_returns"]
    result = state["portfolio_result"]

    assert candidates["selection"].is_unique
    assert set(candidates["book"]) <= {
        "fanduel",
        "draftkings",
        "pinnacle",
        "novig",
        "prophetx",
    }
    line_20 = candidates.index[candidates["selection"].map(lambda s: s.line == 20)][0]
    assert candidates.at[line_20, "book"] == "novig"
    np.testing.assert_array_equal(returns[line_20], [4, 0, 0, -1, 4, 4])
    assert result.expected_return == pytest.approx(returns.mean() @ result.weights)
    assert result.variance == pytest.approx(
        result.weights @ returns.cov() @ result.weights
    )
    assert result.factor_exposures["player_7"] == pytest.approx(
        state["PORTFOLIO_MAX_PER_PLAYER"]
    )
    assert result.weights.max() <= state["PORTFOLIO_MAX_POSITION"] + 1e-8
    assert result.weights.sum() <= state["PORTFOLIO_MAX_TOTAL"] + 1e-8
    assert result.positions.sum() + result.cash == pytest.approx(
        state["PORTFOLIO_BANKROLL"]
    )
    assert not state["portfolio_positions"].empty
    table = state["portfolio_table"]
    assert "selection" not in table
    assert {"Player", "Market", "Side", "Line", "Odds (Decimal)", "Stake"} <= set(
        table.columns
    )
    assert "Example Player" in set(table["Player"])


def test_notebook_portfolio_skips_alternate_lines(pricing):
    board = _quotes()
    board["is_main"] = True
    alternate = board.iloc[[0]].copy()
    alternate["book"] = "novig"
    alternate["line"] = 19.5
    alternate["market_american"] = 1500
    alternate["is_main"] = False
    state = _run_portfolio_cell(
        pricing, pd.concat([board, alternate], ignore_index=True)
    )

    lines = set(state["portfolio_candidates"]["selection"].map(lambda s: s.line))
    assert 19.5 not in lines
    assert 20 in lines


def test_no_eligible_quotes_clears_previous_notebook_positions(pricing):
    quotes = _quotes()
    state = _run_portfolio_cell(pricing, quotes)
    _run_portfolio_cell(pricing, quotes.iloc[:0], state)

    assert state["portfolio_result"] is None
    assert state["portfolio_positions"].empty
    assert state["portfolio_returns"].empty
    assert state["portfolio_table"].empty
