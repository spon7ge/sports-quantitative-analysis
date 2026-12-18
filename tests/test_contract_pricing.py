import json

import pandas as pd
import pytest
from contract_pricing_engine.contract_pricing import ContractPricingEngine
from src.scrapers.snapshot_io import write_snapshot


@pytest.fixture
def engine():
    games = pd.DataFrame(
        {
            "sim": [0, 1, 2, 3],
            "home_pts": [110, 108, 99, 120],
            "away_pts": [100, 103, 105, 110],
            "ot": [0, 0, 0, 1],
        }
    )
    players = pd.DataFrame(
        {
            "sim": [3, 0, 1, 2],
            "player_id": [7] * 4,
            "min": [34, 30, 30, 0],
            "pts": [22, 20, 15, 0],
            "reb": [4, 5, 6, 0],
            "ast": [4, 4, 4, 0],
        }
    )
    return ContractPricingEngine(
        players, games, home="SAC", away="NOP", player_names={7: "Tést Player Jr."}
    )


def test_prices_all_team_markets_from_the_same_scores(engine):
    spread = engine.price("spread", "home", -5)
    assert (spread["p_win"], spread["p_loss"], spread["p_push"]) == (0.5, 0.25, 0.25)
    assert spread["fair_probability"] == pytest.approx(2 / 3)
    assert spread["fair_decimal"] == pytest.approx(1.5)
    assert spread["fair_american"] == -200
    away = engine.price("spread", "NOP", 5)
    assert away["p_win"] == spread["p_loss"]
    assert away["p_push"] == spread["p_push"]

    assert engine.price("moneyline", "SAC")["p_win"] == 0.75
    assert engine.price("moneyline", "away")["p_win"] == 0.25
    assert engine.price("total", "over", 210)["p_win"] == 0.5
    assert engine.price("total", "under", 210)["p_push"] == 0.25
    assert engine.price("team_total", "under", 110, team="home")["p_win"] == 0.5
    assert engine.price("team_total", "over", 110, team="away")["p_push"] == 0.25


def test_props_use_same_draw_combo_totals_and_distinguish_voids(engine):
    prop = engine.price("player_prop", "over", 29, player_id=7, stat="Pts+Rebs+Asts")
    assert (prop["p_win"], prop["p_loss"], prop["p_push"], prop["p_void"]) == (
        0.25,
        0.25,
        0.25,
        0.25,
    )
    assert prop["fair_probability"] == 0.5
    assert prop["fair_decimal"] == 2
    assert prop["fair_american"] == 100
    assert prop["n_simulations"] == 4
    with pytest.raises(ValueError, match="unsupported player stat"):
        engine.price("player_prop", "over", 0.5, player_id=7, stat="blocks")
    with pytest.raises(ValueError, match="not simulated"):
        engine.price("player_prop", "over", 20, player_id=8, stat="points")


def test_extreme_and_all_push_lines_do_not_invent_finite_prices(engine):
    losing = engine.price("total", "over", 250.5)
    assert losing["fair_probability"] == 0
    assert losing["fair_decimal"] == float("inf")
    assert losing["fair_american"] is None
    winning = engine.price("total", "under", 250.5)
    assert winning["fair_probability"] == 1
    assert winning["fair_decimal"] == 1
    assert winning["fair_american"] is None
    tied_line = ContractPricingEngine(
        pd.DataFrame(),
        pd.DataFrame({"sim": [0], "home_pts": [110], "away_pts": [105]}),
        home="SAC",
        away="NOP",
    ).price("spread", "home", -5)
    assert tied_line["p_push"] == 1
    assert tied_line["fair_probability"] is None
    assert tied_line["fair_decimal"] is None


def test_invalid_input_and_incomplete_player_draws_are_not_priced(engine):
    with pytest.raises(ValueError, match="whole or half-point"):
        engine.price("spread", "home", -5.25)
    with pytest.raises(ValueError, match="team"):
        engine.price("team_total", "over", 100)
    partial = ContractPricingEngine(
        pd.DataFrame({"sim": [0], "player_id": [7], "min": [30], "pts": [20]}),
        pd.DataFrame({"sim": [0, 1], "home_pts": [110, 118], "away_pts": [105, 100]}),
        home="SAC",
        away="NOP",
    )
    with pytest.raises(ValueError, match="one row per simulation"):
        partial.price("player_prop", "over", 19.5, player_id=7, stat="points")


def test_two_pointers_are_derived_from_field_goals_minus_threes():
    players = pd.DataFrame(
        {
            "sim": [0, 1],
            "player_id": [7, 7],
            "min": [30, 30],
            "fgm": [10, 5],
            "fg3m": [7, 0],
            "fga": [15, 11],
            "fg3a": [9, 0],
        }
    )
    games = pd.DataFrame(
        {"sim": [0, 1], "home_pts": [110, 118], "away_pts": [105, 100]}
    )
    engine = ContractPricingEngine(players, games, home="SAC", away="NOP")
    made = engine.price("player_prop", "over", 3, player_id=7, stat="Two Pointers Made")
    attempted = engine.price(
        "player_prop", "under", 10.5, player_id=7, stat="Two Pointers Attempted"
    )
    assert (made["p_win"], made["p_push"]) == (0.5, 0.5)
    assert (attempted["p_win"], attempted["p_loss"]) == (0.5, 0.5)


def test_price_scraped_odds_reads_all_books_and_honors_cutoff(engine, tmp_path):
    start = "2026-12-14T02:00:00Z"
    fetched = "2026-12-14T01:45:00Z"
    game = {"name": "New Orleans Pelicans @ Sacramento Kings", "scheduled": start}
    prop = {
        "player": "Test Player",
        "stat": "Points",
        "line": 20,
        "over": {"american": -110},
    }
    pick = {
        "full_name": "Test Player",
        "stat_name": "points",
        "stat_value": 20,
        "choice": "over",
        "event_name": game["name"],
        "start_time": start,
    }
    for book in ("pinnacle", "novig", "prophetx"):
        write_snapshot(
            tmp_path / book / "nba" / f"{book}_nba_2026-12-13_174500_props.parquet",
            {
                "fetched_at": fetched,
                "games": [
                    {**game, "props": [prop, {**prop, "stat": "Blocks"}]},
                    {
                        **game,
                        "name": "Chicago Bulls @ Boston Celtics",
                        "props": [{**prop, "line": 25}],
                    },
                    {
                        **game,
                        "scheduled": "2026-12-15T02:00:00Z",
                        "props": [{**prop, "line": 30}],
                    },
                ],
            },
        )
    write_snapshot(
        tmp_path / "pinnacle" / "nba" / "pinnacle_nba_2026-12-13_174500_team.parquet",
        {
            "fetched_at": fetched,
            "games": [
                {
                    **game,
                    "team_markets": {
                        "total": [
                            {
                                "period": 0,
                                "lines": [
                                    {"side": "over", "points": 210, "american": -110}
                                ],
                            },
                            {
                                "period": 1,
                                "lines": [
                                    {"side": "over", "points": 110, "american": -110}
                                ],
                            },
                        ]
                    },
                }
            ],
        },
    )
    for book in ("fanduel", "draftkings", "underdog"):
        folder = tmp_path / ("underdogs" if book == "underdog" else book) / "nba"
        write_snapshot(
            folder / f"{book}_nba_2026-12-13_174500.parquet",
            {
                "fetched_at": fetched,
                "picks": [
                    {**pick, "american_price": -110}
                    if book != "underdog"
                    else {
                        **pick,
                        "american_price": None,
                        "payout_multiplier": 1.0,
                        "event_name": None,
                        "start_time": None,
                    },
                ],
            },
        )
    # A legacy snapshot and a newer filename whose payload was fetched too late.
    folder = tmp_path / "prizepicks" / "nba"
    folder.mkdir(parents=True)
    projection = {
        "player": "Test Player",
        "stat_type": "Points",
        "line_score": 20,
        "odds_type": "standard",
    }
    (folder / "prizepicks_nba_2026-12-13_174500.json").write_text(
        json.dumps({"fetched_at": fetched, "projections": [projection]})
    )
    write_snapshot(
        folder / "prizepicks_nba_2026-12-13_175500.parquet",
        {
            "fetched_at": "2026-12-14T02:05:00Z",
            "projections": [
                {**projection, "line_score": 99},
            ],
        },
    )
    board = engine.price_scraped_odds(
        tmp_path, slate_date="2026-12-13", as_of="2026-12-13T17:59:00-08:00"
    )
    assert set(board["book"]) == {
        "pinnacle",
        "novig",
        "prophetx",
        "underdog",
        "prizepicks",
        "fanduel",
        "draftkings",
    }
    prop_overs = board.query(
        "market == 'player_prop' and side == 'over' and status == 'priced'"
    )
    assert len(prop_overs) == 7
    assert set(prop_overs["line"]) == {20}
    assert set(prop_overs["p_win"]) == {0.25}
    assert set(prop_overs["fair_decimal"]) == {2}
    assert (
        prop_overs.loc[
            prop_overs["book"].isin(["prizepicks", "underdog"]),
            "market_implied_probability",
        ]
        .isna()
        .all()
    )
    assert set(board.loc[board["market"].eq("total"), "line"]) == {210}
    assert set(board.loc[board["stat"].eq("blocks"), "status"]) == {
        "unsupported player stat: blocks"
    }
    assert board.attrs["missing_books"] == []
    assert board.attrs["as_of"] == "2026-12-13T17:59:00-08:00"


def test_price_scraped_odds_without_cutoff_uses_latest_snapshot(engine, tmp_path):
    game = {
        "name": "New Orleans Pelicans @ Sacramento Kings",
        "scheduled": "2026-12-14T02:00:00Z",
    }
    folder = tmp_path / "pinnacle" / "nba"
    for stamp, line, fetched in [
        ("2026-12-13_120000", 18, "2026-12-13T20:00:00Z"),
        ("2026-12-13_174500", 20, "2026-12-14T01:45:00Z"),
        ("2026-12-14_090000", 30, "2026-12-14T17:00:00Z"),
        ("2099-01-01_000000", 99, "2099-01-01T08:00:00Z"),
    ]:
        prop = {
            "player": "Test Player",
            "stat": "Points",
            "line": line,
            "over": {"american": -110},
        }
        write_snapshot(
            folder / f"pinnacle_nba_{stamp}_props.parquet",
            {"fetched_at": fetched, "games": [{**game, "props": [prop]}]},
        )

    board = engine.price_scraped_odds(tmp_path, slate_date="2026-12-13")

    pinnacle = board.loc[board["book"].eq("pinnacle")]
    assert set(pinnacle["line"]) == {30}
    assert set(pinnacle["snapshot"]) == {"pinnacle_nba_2026-12-14_090000_props.parquet"}
    assert pd.Timestamp(board.attrs["as_of"]).tzinfo is not None
