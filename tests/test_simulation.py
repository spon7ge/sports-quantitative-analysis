import numpy as np
import pandas as pd
from game_simulation_engine.assists.assists import Assists
from game_simulation_engine.minutes.minutes_distribution import MinutesDistribution
from game_simulation_engine.possessions.possessions import Possessions
from game_simulation_engine.rebounds.rebounds import Rebounds
from game_simulation_engine.scoring.scoring import Scoring
from game_simulation_engine.simulations.simulation import SimulateGame
from game_simulation_engine.team_outcome.team_outcome import TeamOutcome
from game_simulation_engine.usage.usage import Usage


def test_simulation_accepts_rotation_outputs_and_component_models():
    box = _box()
    usage = Usage(
        box[
            [
                "game_id",
                "game_date",
                "team_id",
                "player_id",
                "player_name",
                "min",
                "fga",
                "fta",
                "tov",
            ]
        ]
    )
    scoring = Scoring(
        box[
            [
                "game_id",
                "game_date",
                "player_id",
                "min",
                "fgm",
                "fga",
                "fg3_m",
                "fg3_a",
                "ftm",
                "fta",
                "tov",
            ]
        ]
    )
    assists = Assists(
        box[
            [
                "game_id",
                "game_date",
                "team_id",
                "player_id",
                "min",
                "fgm",
                "ast",
            ]
        ],
        priors={"minutes": 0},
    )
    rebounds = Rebounds(
        box[
            [
                "game_id",
                "game_date",
                "team_id",
                "player_id",
                "min",
                "oreb",
                "dreb",
                "fga",
                "fgm",
                "fta",
                "ftm",
            ]
        ],
        prior_minutes=0,
    )
    possessions = Possessions.__new__(Possessions)
    possessions.half_life = 10
    possessions.logs = pd.DataFrame(
        {
            "TEAM_ABBREVIATION": ["HOM", "AWY"],
            "GAME_DATE": pd.to_datetime(["2026-12-01", "2026-12-01"]),
            "PACE": [100.0, 100.0],
        }
    )
    pace = possessions.expected("HOM", "AWY", before="2026-12-13")

    away_rotation = pd.DataFrame(
        {
            "proj_min": [40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 0.0],
            "starter": [True, True, True, True, True, False, False],
        },
        index=pd.Index([7, 8, 9, 10, 11, 12, 99], name="player_id"),
    )
    home_rotation = pd.DataFrame(
        {
            "proj_min": [40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 0.0],
            "starter": [True, True, True, True, True, False, False],
        },
        index=pd.Index([1, 2, 3, 4, 5, 6, 98], name="player_id"),
    )
    minute_distribution = MinutesDistribution.from_predictions(
        pd.DataFrame(
            {
                "starting": [1, 1, 0, 0],
                "pred": [40.0, 40.0, 40.0, 40.0],
                "min": [35.0, 45.0, 0.0, 30.0],
                "game_date": pd.to_datetime(
                    ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]
                ),
            }
        ),
        min_pool_size=1,
    )
    players, games = SimulateGame(
        usage,
        scoring,
        assists,
        rebounds,
        minute_distribution,
        pace_sd=0,
        seed=7,
    ).run(home_rotation, away_rotation, pace, n=10, before="2026-12-13")

    assert len(players) == 120
    assert set(players["player_id"]).isdisjoint({98, 99})
    assert len(games) == 10
    assert (games["home_poss"] >= 100).all()
    assert games["home_poss"].equals(games["away_poss"])
    player_points = players.groupby(["sim", "team"])["pts"].sum()
    assert player_points.xs("home", level="team").equals(
        games.set_index("sim")["home_pts"]
    )
    assert player_points.xs("away", level="team").equals(
        games.set_index("sim")["away_pts"]
    )
    team_box = players.groupby(["sim", "team"])[["ast", "fgm"]].sum()
    assert team_box["ast"].equals(team_box["fgm"])
    team_rebounds = players.groupby(["sim", "team"])[["oreb", "dreb"]].sum()
    game_rebounds = games.set_index("sim")[
        ["home_oreb", "home_dreb", "away_oreb", "away_dreb"]
    ]
    assert team_rebounds.xs("home", level="team")["oreb"].equals(
        game_rebounds["home_oreb"]
    )
    assert team_rebounds.xs("home", level="team")["dreb"].equals(
        game_rebounds["home_dreb"]
    )
    assert team_rebounds.xs("away", level="team")["oreb"].equals(
        game_rebounds["away_oreb"]
    )
    assert team_rebounds.xs("away", level="team")["dreb"].equals(
        game_rebounds["away_dreb"]
    )
    outcome = TeamOutcome(players, games)
    assert outcome.summary()["home_win"] + outcome.summary()["away_win"] == 1
    assert list(outcome.team_stats().index) == ["home", "away"]
    assert "TOTAL" in outcome.box_score("home").index
    assert "TOTAL" in outcome.box_score("away").index
    minute_totals = players.groupby(["sim", "team"])["min"].sum()
    expected_minutes = 240 * (48 + 5 * games.set_index("sim")["ot"]) / 48
    np.testing.assert_allclose(
        minute_totals.xs("home", level="team"),
        expected_minutes,
    )
    np.testing.assert_allclose(
        minute_totals.xs("away", level="team"),
        expected_minutes,
    )
    assert players.loc[players["player_id"].eq(1), "min"].nunique() > 1
    dnp = players[players["player_id"].eq(6) & players["min"].eq(0)]
    assert not dnp.empty
    assert not dnp[["pts", "fga", "fta", "tov", "ast", "oreb", "dreb"]].to_numpy().any()


def _box():
    rows = []
    for team_id, player_ids in ((10, range(1, 7)), (20, range(7, 13))):
        for player_id in player_ids:
            rows.append(
                {
                    "game_id": "g1",
                    "game_date": "2026-12-01",
                    "team_id": team_id,
                    "player_id": player_id,
                    "player_name": f"Player {player_id}",
                    "min": 40.0,
                    "fgm": 5.0,
                    "fga": 10.0,
                    "fg3_m": 2.0,
                    "fg3_a": 4.0,
                    "ftm": 2.0,
                    "fta": 2.0,
                    "tov": 1.0,
                    "ast": 20.0,
                    "oreb": 1.0,
                    "dreb": 4.0,
                }
            )
    return pd.DataFrame(rows)
