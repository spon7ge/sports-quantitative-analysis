import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.possessions.possessions import Possessions


def _possessions(rows, half_life=10, prior_games=0):
    possessions = Possessions.__new__(Possessions)
    possessions.half_life = half_life
    possessions.prior_games = prior_games
    possessions.sd = 4.0
    possessions.rng = np.random.default_rng(0)
    possessions.logs = pd.DataFrame(rows)
    possessions.logs["GAME_DATE"] = pd.to_datetime(possessions.logs["GAME_DATE"])
    possessions.gamelog_logs = possessions.logs
    possessions.drift_games = 0
    return possessions


def _rows():
    # Game 1 has no history. Game 3 is the first look at team C.
    return {
        "game_id": ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
        "TEAM_ABBREVIATION": ["A", "B", "A", "B", "A", "C", "A", "B"],
        "GAME_DATE": ["2026-01-01"] * 2
        + ["2026-01-02"] * 2
        + ["2026-01-03"] * 2
        + ["2026-01-04"] * 2,
        "PACE": [100.0, 100.0, 130.0, 130.0, 90.0, 90.0, 100.0, 100.0],
    }


def test_pace_noise_defaults_to_about_four():
    default = inspect.signature(Possessions.__init__).parameters["sd"].default

    assert default == 4.0


def test_backtest_uses_only_earlier_games_and_sets_pace_sd():
    possessions = _possessions(_rows())

    result = possessions.backtest()

    residuals = []
    logs = possessions.logs
    for _, game in logs.groupby("game_id", sort=False):
        date = game["GAME_DATE"].iloc[0]
        teams = game["TEAM_ABBREVIATION"].tolist()
        prior = logs[logs["GAME_DATE"] < date]
        if not set(teams).issubset(set(prior["TEAM_ABBREVIATION"])):
            continue
        predicted = possessions.expected(teams[0], teams[1], before=date)
        residuals.append(game["PACE"].mean() - predicted)
    errors = np.asarray(residuals)

    assert result["n_games"] == 2
    assert result["mae"] == pytest.approx(np.mean(np.abs(errors)))
    assert result["residual_sd"] == pytest.approx(np.std(errors, ddof=1))
    assert possessions.sd == pytest.approx(result["residual_sd"])
    assert possessions.sd != pytest.approx(4.0)


def _shrinkage_rows():
    # A has one fast game; B and C set a league pace of 100 over four team-games.
    return {
        "game_id": ["g1", "g1", "g2", "g2"],
        "TEAM_ABBREVIATION": ["A", "B", "C", "D"],
        "GAME_DATE": ["2026-01-01"] * 4,
        "PACE": [120.0, 120.0, 80.0, 80.0],
    }


def test_team_pace_shrinks_toward_league_pace_by_games_played():
    possessions = _possessions(_shrinkage_rows(), prior_games=3)

    # One game: weight 1 / (1 + 3) on the team, the rest on league pace 100.
    assert possessions.team_pace("A", before="2026-01-02") == pytest.approx(105)


def test_zero_prior_games_leaves_team_pace_unshrunk():
    possessions = _possessions(_shrinkage_rows(), prior_games=0)

    assert possessions.team_pace("A", before="2026-01-02") == pytest.approx(120)


def test_negative_prior_games_is_rejected():
    with pytest.raises(ValueError, match="prior_games"):
        Possessions("2026-27", prior_games=-1)


def test_team_pace_weights_players_by_minutes(monkeypatch):
    import game_simulation_engine.data.loaders as loaders

    # A player with seconds on the floor reports an absurd pace.
    player_logs = pd.DataFrame(
        {
            "season_year": ["2026-27"] * 3,
            "game_id": ["g1"] * 3,
            "team_abbreviation": ["A"] * 3,
            "game_date": ["2026-01-01"] * 3,
            "player_id": [1, 2, 3],
            "team_id": [1, 1, 1],
            "min": [36.0, 12.0, 0.1],
            "pace": [100.0, 104.0, 1500.0],
        }
    )
    monkeypatch.setattr(loaders, "load_playerlogs", lambda: player_logs)

    logs = Possessions._team_games(
        Possessions._fetch_players("2026-27", "Regular Season")
    )

    expected = (36 * 100 + 12 * 104 + 0.1 * 1500) / 48.1
    assert logs["PACE"].iloc[0] == pytest.approx(expected)


def _roster_possessions(prior_minutes=0):
    # A's game 1: player 1 is on for the fast stretch, player 2 for the slow one.
    # B and C are steady at 100. Game 3 is scored with game 1 and 2 history.
    players = pd.DataFrame(
        {
            "player_id": [1, 2, 10, 1, 2, 20, 1, 2, 10],
            "game_id": ["g1", "g1", "g1", "g2", "g2", "g2", "g3", "g3", "g3"],
            "TEAM_ABBREVIATION": ["A", "A", "B", "A", "A", "C", "A", "A", "B"],
            "GAME_DATE": pd.to_datetime(
                ["2026-01-01"] * 3 + ["2026-01-02"] * 3 + ["2026-01-03"] * 3
            ),
            "MIN": [24.0, 24.0, 48.0, 24.0, 24.0, 48.0, 48.0, 0.0, 48.0],
            "PACE": [110.0, 90.0, 100.0, 110.0, 90.0, 100.0, 108.0, 0.0, 100.0],
        }
    )
    possessions = _possessions(
        Possessions._team_games(players).to_dict("list"), prior_games=0
    )
    possessions.players = players
    possessions.prior_minutes = prior_minutes
    return possessions


def test_player_pace_deltas_are_on_court_pace_minus_team_pace():
    possessions = _roster_possessions(prior_minutes=0)

    deltas = possessions.player_deltas(before="2026-01-03")

    assert deltas.at[1] == pytest.approx(10)
    assert deltas.at[2] == pytest.approx(-10)
    assert deltas.at[10] == pytest.approx(0)


def test_player_pace_deltas_shrink_by_minutes_played():
    possessions = _roster_possessions(prior_minutes=48)

    # 48 minutes at +10 against 48 pseudo-minutes at 0.
    assert possessions.player_deltas(before="2026-01-03").at[1] == pytest.approx(5)


def test_player_pace_deltas_ignore_games_on_or_after_the_date():
    possessions = _roster_possessions(prior_minutes=0)

    deltas = possessions.player_deltas(before="2026-01-02")

    # Only game 1 counts: 24 minutes at +10.
    assert deltas.at[1] == pytest.approx(10)
    assert 20 not in deltas.index


def test_roster_adjustment_weights_deltas_by_projected_minutes():
    possessions = _roster_possessions(prior_minutes=0)
    before = "2026-01-03"

    usual = pd.Series({1: 24.0, 2: 24.0})
    fast_only = pd.Series({1: 48.0, 2: 0.0})
    with_unknown = pd.Series({1: 24.0, 99: 24.0})

    assert possessions.roster_adjustment(usual, before) == pytest.approx(0)
    assert possessions.roster_adjustment(fast_only, before) == pytest.approx(10)
    assert possessions.roster_adjustment(with_unknown, before) == pytest.approx(5)


def test_expected_shifts_each_team_pace_by_its_roster():
    possessions = _roster_possessions(prior_minutes=0)
    before = "2026-01-03"
    minutes_a = pd.Series({1: 48.0, 2: 0.0})

    base_a = possessions.team_pace("A", before)
    base_b = possessions.team_pace("B", before)
    league = possessions.league_pace(before)

    assert possessions.expected("A", "B", before) == pytest.approx(
        base_a * base_b / league
    )
    assert possessions.expected("A", "B", before, minutes_a=minutes_a) == pytest.approx(
        (base_a + 10) * base_b / league
    )


@pytest.mark.parametrize(
    "minutes",
    [pd.Series({1: -1.0, 2: 49.0}), pd.Series({1: 0.0, 2: 0.0}), pd.Series({1: np.nan})],
)
def test_roster_adjustment_rejects_bad_minutes(minutes):
    possessions = _roster_possessions()

    with pytest.raises(ValueError, match="minutes"):
        possessions.roster_adjustment(minutes, "2026-01-03")


def test_roster_backtest_scores_each_game_with_its_actual_minutes():
    possessions = _roster_possessions(prior_minutes=0)
    possessions.logs = pd.concat(
        [
            possessions.logs,
            pd.DataFrame(
                {
                    "game_id": ["g4", "g4"],
                    "TEAM_ABBREVIATION": ["B", "C"],
                    "GAME_DATE": pd.to_datetime(["2026-01-04"] * 2),
                    "PACE": [97.0, 97.0],
                }
            ),
        ],
        ignore_index=True,
    )
    possessions.gamelog_logs = possessions.logs

    result = possessions.backtest(roster=True)

    g3 = possessions.players[possessions.players["game_id"].eq("g3")]
    minutes_a = g3[g3["TEAM_ABBREVIATION"].eq("A")].set_index("player_id")["MIN"]
    minutes_b = g3[g3["TEAM_ABBREVIATION"].eq("B")].set_index("player_id")["MIN"]
    # g3 actual pace: A is 108 (all minutes to player 1), B is 100. g4 has no
    # player rows, so it is scored without a roster adjustment.
    errors = np.array(
        [
            104.0
            - possessions.expected(
                "A", "B", "2026-01-03", minutes_a=minutes_a, minutes_b=minutes_b
            ),
            97 - possessions.expected("B", "C", "2026-01-04"),
        ]
    )
    assert result["n_games"] == 2
    assert result["mae"] == pytest.approx(np.mean(np.abs(errors)))
    assert possessions.sd == pytest.approx(4.0)


def test_backtest_rejects_too_few_scored_games():
    possessions = _possessions(
        {
            "game_id": ["g1", "g1"],
            "TEAM_ABBREVIATION": ["A", "B"],
            "GAME_DATE": ["2026-01-01", "2026-01-01"],
            "PACE": [100.0, 100.0],
        }
    )

    with pytest.raises(ValueError, match="two scored games"):
        possessions.backtest()


def test_notebooks_fit_pace_on_true_possessions():
    """Gamelog PACE is about 3 per 48 above the possessions SimulateGame plays."""
    root = Path(__file__).resolve().parents[1] / "game_simulation_engine"
    sources = {}
    for name in ("main.ipynb", "slate.ipynb"):
        cells = json.loads((root / name).read_text())["cells"]
        sources[name] = "\n".join(
            "".join(cell.get("source", []))
            for cell in cells
            if cell["cell_type"] == "code"
        )
    assert "team_games=team_games_from_possessions(" in sources["main.ipynb"]
    assert "team_games=built_season_file(" not in sources["main.ipynb"]
    assert "team_games=built_season_file(" in sources["slate.ipynb"]
    assert 'outcome.box_score("away")' in sources["main.ipynb"]
    assert 'outcome.box_score("home")' in sources["main.ipynb"]
    assert "pinnacle_pre_tip_lines" not in sources["main.ipynb"]
    assert "minute_distribution.summary" not in sources["main.ipynb"]
    assert "outcome.summary()" not in sources["main.ipynb"]
    assert "tonight.head()" not in sources["main.ipynb"]


def test_team_games_from_possessions_counts_true_possessions(tmp_path):
    from game_simulation_engine.possessions.historical import team_games_from_possessions

    season = "2026-27"
    possessions_dir = tmp_path / "data" / "PlayByPlay" / "possessions" / "s27"
    events_dir = tmp_path / "data" / "PlayByPlay" / "built" / "s27"
    possessions_dir.mkdir(parents=True)
    events_dir.mkdir(parents=True)

    pd.DataFrame(
        {
            "game_id": ["0022600001", "0022600001", "0022600001", "0022600001"],
            "offense_team_id": [1610612748, 1610612758, 1610612748, None],
            "counts": [True, True, False, True],
        }
    ).to_parquet(possessions_dir / "possessions.parquet", index=False)
    pd.DataFrame(
        {
            "gameId": ["0022600001", "0022600001"],
            "period": [1, 5],
            "home_team_id": [1610612748, 1610612748],
            "away_team_id": [1610612758, 1610612758],
        }
    ).to_parquet(events_dir / "events.parquet", index=False)

    table = team_games_from_possessions(season, root=tmp_path)

    assert list(table.columns) == [
        "gameId",
        "side",
        "poss",
        "periods",
        "home_team_id",
        "away_team_id",
    ]
    home = table.loc[table["side"].eq("h")].iloc[0]
    away = table.loc[table["side"].eq("v")].iloc[0]
    assert home["poss"] == 1
    assert away["poss"] == 1
    assert home["periods"] == 5
    assert home["home_team_id"] == 1610612748
    assert away["away_team_id"] == 1610612758
