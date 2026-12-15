import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.team_outcome.team_outcome import TeamOutcome
from portfolio_optimization_engine import dfs_portfolio_optimization as dfs
from src.scrapers.snapshot_io import write_snapshot

_NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "game_simulation_engine" / "main.ipynb"
)
_NAMES = {1: "Home Guard", 2: "Away Wing", 3: "Home Big"}


@pytest.fixture
def outcome():
    sims = range(6)
    rows = []
    for sim in sims:
        rows.append({"sim": sim, "team": "home", "player_id": 1, "min": 34, "pts": 25, "reb": 4, "ast": 6, "fg3m": 3})
        rows.append({"sim": sim, "team": "away", "player_id": 2, "min": 30, "pts": 18, "reb": 7, "ast": 2, "fg3m": 2})
        rows.append({"sim": sim, "team": "home", "player_id": 3, "min": 0 if sim == 0 else 28,
                     "pts": 0 if sim == 0 else 12, "reb": 0 if sim == 0 else 10, "ast": 1, "fg3m": 0})
    games = pd.DataFrame({"sim": sims, "home_pts": 110, "away_pts": 100, "ot": 0})
    return TeamOutcome(pd.DataFrame(rows).iloc[::-1], games, names=_NAMES)


def _prizepicks_payload():
    projection = {"odds_type": "standard", "updated_at": "2026-12-14T10:00:00-05:00", "league": "NBA"}
    return {
        "source": "prizepicks",
        "league": "nba",
        "fetched_at": "2026-12-15T02:00:00Z",
        "projections": [
            {**projection, "player": "Home Guard", "stat_type": "Points", "line_score": 20.5},
            {**projection, "player": "Home Big", "stat_type": "Rebounds", "line_score": 8.5},
            {**projection, "player": "Away Wing", "stat_type": "Points", "line_score": 15.5},
            {**projection, "player": "Away Wing", "stat_type": "Rebounds", "line_score": 9.5, "odds_type": "demon"},
            {**projection, "player": "Someone Else", "stat_type": "Points", "line_score": 10.5},
            {**projection, "player": "Home Guard", "stat_type": "Steals", "line_score": 1.5},
        ],
    }


def _underdog_payload():
    pick = {"updated_at": "2026-12-15T01:00:00Z", "payout_multiplier": "1.0"}
    return {
        "source": "underdog",
        "fetched_at": "2026-12-15T02:00:00Z",
        "picks": [
            {**pick, "full_name": "Home Guard", "stat_name": "points", "stat_value": "20.5", "choice": "over", "american_price": "-120"},
            {**pick, "full_name": "Home Guard", "stat_name": "points", "stat_value": "20.5", "choice": "under", "american_price": "-100"},
            # The scraper can repeat a pick; it must not become two legs.
            {**pick, "full_name": "Home Guard", "stat_name": "points", "stat_value": "20.5", "choice": "under", "american_price": "-100"},
            {**pick, "full_name": "Away Wing", "stat_name": "rebounds", "stat_value": "5.5", "choice": "over", "american_price": "+110", "payout_multiplier": "1.1"},
        ],
    }


def test_load_prizepicks_reads_a_snapshot_path(tmp_path):
    path = write_snapshot(tmp_path / "prizepicks_nba_2026-12-14_180000.parquet", _prizepicks_payload())

    legs = dfs.load_prizepicks(path)

    guard = legs[legs["player"].eq("Home Guard") & legs["stat"].eq("pts")]
    assert set(guard["side"]) == {"over", "under"}
    demon = legs[legs["odds_type"].eq("demon")]
    assert list(demon["side"]) == ["over"]
    assert demon["mult"].isna().all()


def test_load_underdog_reads_a_snapshot_path_and_drops_repeated_picks(tmp_path):
    path = write_snapshot(tmp_path / "underdog_nba_2026-12-14_180000.parquet", _underdog_payload())

    legs = dfs.load_underdog(path)

    guard = legs[legs["player"].eq("Home Guard")]
    assert len(guard) == 2
    assert guard["market_p"].sum() == pytest.approx(1.0)
    wing = legs[legs["player"].eq("Away Wing")]
    assert wing["market_p"].isna().all()
    assert wing["mult"].iloc[0] == pytest.approx(1.1)


def test_price_legs_records_team_and_drops_unsimulated_legs(outcome):
    legs = dfs.load_prizepicks(pd.DataFrame([_prizepicks_payload()]))

    priced, win, void = dfs.price_legs(legs, dfs.Slate([outcome]))

    assert "Someone Else" not in set(priced["player"])
    assert "Steals" not in set(priced["stat_raw"])
    assert win.shape == void.shape == (6, len(priced))
    teams = priced.drop_duplicates("player").set_index("player")["team"]
    assert teams.to_dict() == {"Home Guard": "home", "Home Big": "home", "Away Wing": "away"}
    big_over = priced[priced["player"].eq("Home Big") & priced["side"].eq("over")].iloc[0]
    assert big_over["p_void"] == pytest.approx(1 / 6)
    assert big_over["p_cond"] == pytest.approx(1.0)


def test_price_legs_with_no_simulated_players_returns_empty_arrays(outcome):
    legs = dfs.load_prizepicks(pd.DataFrame([_prizepicks_payload()]))
    legs = legs[legs["player"].eq("Someone Else")]

    priced, win, void = dfs.price_legs(legs, dfs.Slate([outcome]))

    assert priced.empty
    assert win.shape == void.shape == (6, 0)


def test_build_entries_requires_two_teams(outcome):
    legs = dfs.load_prizepicks(pd.DataFrame([_prizepicks_payload()]))
    priced, win, void = dfs.price_legs(legs, dfs.Slate([outcome]))

    entries, payoff = dfs.build_entries(priced, win, void, sizes=(2, 3), leg_haircut=0.0)

    assert not entries.empty
    assert payoff.shape == (6, len(entries))
    for rows in entries["leg_rows"]:
        assert priced.loc[list(rows), "team"].nunique() >= 2
    assert ("Home Big", "Home Guard") not in {tuple(sorted(p)) for p in entries["players"]}


def _run_dfs_cell(namespace):
    cells = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    matches = [s for s in sources if "dfs_portfolio_optimization" in s]
    assert len(matches) == 1, "expected one DFS portfolio cell"
    exec(compile(matches[0], str(_NOTEBOOK), "exec"), namespace)
    return namespace


def test_notebook_cell_sizes_entries_from_the_boards_snapshots(tmp_path, outcome):
    pp = write_snapshot(
        tmp_path / "data" / "props" / "prizepicks" / "nba" / "prizepicks_nba_2026-12-14_180000.parquet",
        _prizepicks_payload(),
    )
    ud = write_snapshot(
        tmp_path / "data" / "props" / "underdogs" / "nba" / "underdog_nba_2026-12-14_180000.parquet",
        _underdog_payload(),
    )
    board = pd.DataFrame({"book": ["prizepicks", "underdog", "fanduel"], "snapshot": [pp.name, ud.name, "x"]})

    state = _run_dfs_cell(
        {"pd": pd, "root": tmp_path, "contract_board": board, "outcome": outcome, "display": lambda _: None}
    )

    result = state["dfs_result"]
    positions = state["dfs_positions"]
    assert result is not None and not positions.empty
    assert set(state["dfs_legs"]["platform"]) == {"prizepicks", "underdog"}
    assert result.weights.sum() <= state["DFS_MAX_TOTAL"] + 1e-8
    assert result.weights.max() <= state["DFS_MAX_ENTRY"] + 1e-8
    assert positions["stake"].sum() + result.cash == pytest.approx(state["DFS_BANKROLL"])
    assert np.all(positions["ev_adj"] > 0)
    table = state["dfs_table"]
    assert len(table) == positions["picks"].sum()
    assert {"Player", "Stat", "Side", "Line"} <= set(table.columns)
    assert table.index.get_level_values("Entry").nunique() == len(positions)


def test_notebook_cell_without_dfs_snapshots_clears_positions(tmp_path, outcome):
    board = pd.DataFrame({"book": ["fanduel"], "snapshot": ["x"]})
    state = {"pd": pd, "root": tmp_path, "contract_board": board, "outcome": outcome, "display": lambda _: None,
             "dfs_positions": pd.DataFrame({"stake": [1.0]}), "dfs_result": object()}

    _run_dfs_cell(state)

    assert state["dfs_result"] is None
    assert state["dfs_positions"].empty
    assert state["dfs_table"].empty
