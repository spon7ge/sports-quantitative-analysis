"""The slate runner keeps upcoming games and turns usage sims into Stage 4 draws."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SIMULATOR = ROOT / "nba_simulator_v2"


def _load_main():
    spec = importlib.util.spec_from_file_location("slate_main", SIMULATOR / "main.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["slate_main"] = module
    spec.loader.exec_module(module)
    return module


def _usage_stats() -> tuple[str, ...]:
    spec = importlib.util.spec_from_file_location(
        "usage_layer_config_test",
        SIMULATOR / "03_usage_distribution" / "src" / "config.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["usage_layer_config_test"] = module
    spec.loader.exec_module(module)
    return tuple(module.STATS)


def _props_draw_columns() -> tuple[str, ...]:
    folder = SIMULATOR / "04_props"
    spec = importlib.util.spec_from_file_location("props_draw_columns", folder / "props.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["props_draw_columns"] = module
    sys.path.insert(0, str(folder))
    spec.loader.exec_module(module)
    return tuple(module.DRAW_COLUMNS)


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _slate_files(folder: Path) -> None:
    props = folder / "props"
    lineups = folder / "lineups"
    props.mkdir()
    lineups.mkdir()
    _write(
        props / "pinnacle_nba_2026-11-29_120000_props.json",
        {
            "fetched_at": "2026-11-29T20:00:00+00:00",
            "games": [
                {
                    "matchup_id": 99,
                    "start_time": "2026-11-29T23:10:00Z",
                    "participants": ["Atlanta Hawks", "New York Knicks"],
                    "props": [],
                },
                {
                    "matchup_id": 50,
                    "start_time": "2026-11-29T18:00:00Z",
                    "participants": ["Boston Celtics", "Chicago Bulls"],
                    "props": [],
                },
            ],
        },
    )
    _write(
        props / "pinnacle_nba_2026-11-29_120000_team.json",
        {
            "fetched_at": "2026-11-29T20:00:00+00:00",
            "games": [
                {
                    "matchup_id": 99,
                    "team_markets": {
                        "spread": [
                            {
                                "period": 0,
                                "lines": [
                                    {"side": "home", "team": "New York Knicks", "points": -5.0, "american": -106},
                                    {"side": "away", "team": "Atlanta Hawks", "points": 5.0, "american": -110},
                                ],
                            }
                        ],
                        "total": [
                            {
                                "period": 0,
                                "lines": [
                                    {"side": "over", "points": 218.0, "american": -107},
                                    {"side": "under", "points": 218.0, "american": -109},
                                ],
                            }
                        ],
                    },
                }
            ],
        },
    )
    _write(
        lineups / "rotowire_nba_2026-11-29_120000.json",
        {
            "fetched_at": "2026-11-29T19:30:00+00:00",
            "games": [
                {
                    "away": {"team": "ATL", "lineup": [{"name": "A Player"}], "may_not_play": []},
                    "home": {"team": "NYK", "lineup": [{"name": "B Player"}], "may_not_play": []},
                }
            ],
        },
    )


def test_load_slate_keeps_the_upcoming_game_and_names_the_tipped_one(tmp_path):
    main = _load_main()
    _slate_files(tmp_path)
    games, notes = main.load_slate(
        decision_ts="2026-11-29T20:31:42+00:00",
        props_dir=tmp_path / "props",
        lineup_dir=tmp_path / "lineups",
        abbreviations={"atlanta hawks": "ATL", "new york knicks": "NYK", "boston celtics": "BOS", "chicago bulls": "CHI"},
        team_ids={"ATL": 1, "NYK": 2, "BOS": 3, "CHI": 4},
    )
    assert [game.matchup_id for game in games] == ["99"]
    assert games[0].home_abbr == "NYK"
    assert games[0].away_abbr == "ATL"
    assert games[0].spread_home == -5.0
    assert games[0].total_line == 218.0
    assert games[0].slate_date == "2026-11-29"
    assert any("50" in note and "tipped" in note for note in notes)


def test_simulation_rows_match_the_stage4_draw_contract():
    main = _load_main()
    stats_index = {name: index for index, name in enumerate(_usage_stats())}
    values = np.zeros((2, 1, len(stats_index)), dtype=np.int16)
    values[0, 0, stats_index["pts"]] = 20
    values[1, 0, stats_index["pts"]] = 11
    values[:, 0, stats_index["fgm"]] = 8
    values[:, 0, stats_index["fga"]] = 15
    values[:, 0, stats_index["fg3m"]] = 3
    values[:, 0, stats_index["fg3a"]] = 7
    values[:, 0, stats_index["ftm"]] = 1
    values[:, 0, stats_index["fta"]] = 2
    values[:, 0, stats_index["reb"]] = 4
    values[:, 0, stats_index["ast"]] = 5
    simulation = type(
        "Sim",
        (),
        {"player_ids": np.array([1642844]), "stats": values},
    )()
    frame = main.simulation_to_draws(
        "99",
        simulation,
        minutes={1642844: 32.5},
        home_team_id=1610612752,
        away_team_id=1610612737,
        sides={1642844: "home"},
    )
    assert list(frame.columns) == list(_props_draw_columns())
    assert frame["draw_id"].tolist() == [0, 1]
    assert frame["PTS"].tolist() == [20, 11]
    assert frame["3PM"].tolist() == [3, 3]
    assert frame["3PA"].tolist() == [7, 7]
    assert frame["FGA"].tolist() == [15, 15]
    assert frame["FTA"].tolist() == [2, 2]
    assert frame["MIN"].tolist() == [32.5, 32.5]
    assert frame["PF"].tolist() == [0, 0]
    shifted = main.simulation_to_draws(
        "99",
        simulation,
        minutes={1642844: 18.0},
        home_team_id=1610612752,
        away_team_id=1610612737,
        sides={1642844: "home"},
        draw_offset=2,
    )
    assert shifted["draw_id"].tolist() == [2, 3]
    assert shifted["MIN"].tolist() == [18.0, 18.0]
    assert frame["team_id"].tolist() == ["1610612752", "1610612752"]
    assert frame["game_id"].tolist() == ["99", "99"]


def test_each_path_draws_its_own_minutes_from_the_quantile_model() -> None:
    main = _load_main()
    seen = []

    def retarget(record, rows, random_state, mode):
        seen.append((record["label"], mode, int(random_state), list(rows["player_id"])))
        edited = dict(record)
        edited["minutes"] = {int(rows["player_id"].iloc[0]): float(int(random_state) % 19)}
        return edited

    quantiles = pd.DataFrame({"team_id": [10, 20], "player_id": [1, 2]})
    first = main.retarget_paths(
        {"label": "home"},
        {"label": "away"},
        quantiles,
        10,
        20,
        n_paths=4,
        seed=7,
        retarget=retarget,
    )
    second = main.retarget_paths(
        {"label": "home"},
        {"label": "away"},
        quantiles,
        10,
        20,
        n_paths=4,
        seed=7,
        retarget=retarget,
    )
    assert [mode for _label, mode, _seed, _players in seen[:8]] == ["draw"] * 8
    assert len({seed for _label, _mode, seed, _players in seen[:8]}) == 8
    assert [row[3] for row in seen[:8]] == [[1], [2], [1], [2], [1], [2], [1], [2]]
    home_minutes = [path[0]["minutes"][1] for path in first]
    assert len(set(home_minutes)) > 1
    assert home_minutes == [path[0]["minutes"][1] for path in second]


def test_a_quoted_player_off_the_floor_is_not_priced():
    main = _load_main()
    quotes = pd.DataFrame(
        [
            {"game_id": "99", "player_id": "7", "stat": "PTS"},
            {"game_id": "99", "player_id": "8", "stat": "PTS"},
            {"game_id": "50", "player_id": "7", "stat": "PTS"},
        ]
    )
    draws = pd.DataFrame({"game_id": ["99"], "player_id": ["7"]})
    kept, notes = main.quotes_on_the_floor(quotes, draws)
    assert kept["player_id"].tolist() == ["7"]
    assert any("8" in note for note in notes)
    assert any("50" in note for note in notes)


def test_lineup_dir_sits_beside_the_book_folder():
    main = _load_main()
    found = main.lineup_dir(Path("data/props/pinnacle/nba"))
    assert found == Path("data/props/rotowire_nba_lineup")


def test_no_upcoming_game_is_an_error():
    main = _load_main()
    with pytest.raises(SystemExit, match="no upcoming"):
        main.require_games([])
