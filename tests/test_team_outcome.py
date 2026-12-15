import math

import pandas as pd
import pytest
from game_simulation_engine.team_outcome.team_outcome import TeamOutcome


@pytest.fixture
def outcome():
    players = pd.DataFrame(
        [
            (30, "home", 1, 25, 25, 5, 2),
            (10, "home", 1, 32, 30, 5, 3),
            (40, "home", 1, 0, 0, 0, 0),
            (20, "home", 1, 30, 24, 4, 3),
            (40, "away", 2, 31, 19, 3, 5),
            (10, "away", 2, 30, 18, 2, 6),
            (20, "away", 2, 27, 16, 5, 3),
            (30, "away", 2, 33, 22, 3, 7),
            *((sim, "home", 3, 0, 0, 0, 0) for sim in (10, 20, 30, 40)),
        ],
        columns=["sim", "team", "player_id", "min", "pts", "reb", "ast"],
    )
    games = pd.DataFrame(
        {
            "sim": [40, 20, 10, 30],
            "home_pts": [95, 105, 110, 93],
            "away_pts": [100, 101, 100, 106],
            "ot": [1, 0, 0, 0],
        }
    )
    return TeamOutcome(players, games)


def test_player_line_excludes_dnp_by_default(outcome):
    line = outcome.player_line(1, "pts+reb", 30)
    assert line.to_dict() == {
        "over": 1 / 3,
        "push": 1 / 3,
        "under": 1 / 3,
        "n_sims": 3,
    }


def test_player_line_can_include_dnp(outcome):
    line = outcome.player_line(1, "pts+reb", 30, played=False)
    assert line.to_dict() == {
        "over": 0.25,
        "push": 0.25,
        "under": 0.5,
        "n_sims": 4,
    }


def test_player_line_returns_no_estimate_when_all_draws_are_void(outcome):
    line = outcome.player_line(3, "pts", 0.5)
    assert line["n_sims"] == 0
    assert line[["over", "push", "under"]].isna().all()
    with pytest.raises(KeyError, match="player 99"):
        outcome.player_line(99, "pts", 0.5)


def test_player_quantiles_report_retained_counts_and_keep_all_dnp_players(outcome):
    quantiles = outcome.player_quantiles("home", "pts+reb", (0.25, 0.5))
    assert list(quantiles.columns) == [0.25, 0.5, "n_sims"]
    assert quantiles.loc[1].to_dict() == {0.25: 29, 0.5: 30, "n_sims": 3}
    assert quantiles.loc[3, "n_sims"] == 0
    assert quantiles.loc[3, [0.25, 0.5]].isna().all()


def test_player_quantiles_can_include_dnp(outcome):
    quantiles = outcome.player_quantiles("home", "pts+reb", (0.5,), played=False)
    assert quantiles.loc[1].to_dict() == {0.5: 29, "n_sims": 4}
    assert quantiles.loc[3].to_dict() == {0.5: 0, "n_sims": 4}


def test_player_quantiles_keep_columns_when_no_player_on_the_side_plays(outcome):
    players = outcome.players[outcome.players["player_id"] == 3]
    quantiles = TeamOutcome(players, outcome.games).player_quantiles(
        "home", "pts", (0.5,)
    )
    assert quantiles.loc[3, "n_sims"] == 0
    assert pd.isna(quantiles.loc[3, 0.5])


def test_same_game_legs_join_by_sim_id_across_shuffled_rows(outcome):
    points_rebounds = outcome.stat(1, "pts+reb")
    assert points_rebounds.to_dict() == {30: 30, 10: 35, 40: 0, 20: 28}
    assert outcome.margin.to_dict() == {40: -5, 20: 4, 10: 10, 30: -13}
    assert outcome.points.to_dict() == {40: 195, 20: 206, 10: 210, 30: 199}
    joint = (
        (points_rebounds > 29.5) & (outcome.stat(2, "ast") > 4.5) & (outcome.margin > 0)
    )
    assert outcome.prob(joint) == 1 / 4
    assert outcome.prob(joint[outcome.stat(1, "min") > 0]) == 1 / 3


def test_stat_rejects_duplicate_simulation_ids_for_a_player(outcome):
    players = pd.concat([outcome.players, outcome.players.iloc[:1]])
    with pytest.raises(ValueError, match="one draw per simulation"):
        TeamOutcome(players, outcome.games).stat(1, "pts")


def test_game_draws_require_unique_simulation_ids(outcome):
    games = pd.concat([outcome.games, outcome.games.iloc[:1]])
    with pytest.raises(ValueError, match="one row per simulation"):
        TeamOutcome(outcome.players, games)


def test_prob_excludes_nullable_voids_and_handles_no_eligible_draws(outcome):
    mask = pd.Series([True, pd.NA, False], index=[10, 20, 30], dtype="boolean")
    assert outcome.prob(mask) == 0.5
    assert math.isnan(outcome.prob(mask.iloc[1:2]))
    assert math.isnan(outcome.prob(mask.iloc[:0]))


@pytest.mark.parametrize(
    "mask",
    [
        pd.Series([0, 1], index=[10, 20]),
        pd.Series([True, False], index=[10, 10]),
        pd.Series([True], index=[99]),
    ],
)
def test_prob_rejects_masks_that_cannot_count_unique_simulation_ids(outcome, mask):
    with pytest.raises(ValueError):
        outcome.prob(mask)


def test_summary_reports_monte_carlo_standard_errors(outcome):
    summary = outcome.summary()
    assert summary["n_sims"] == 4
    assert summary["home_win"] == summary["away_win"] == 0.5
    assert summary["home_win_mc_se"] == summary["away_win_mc_se"] == 0.25
    assert summary["overtime"] == 0.25
    assert summary["overtime_mc_se"] == pytest.approx(math.sqrt(0.25 * 0.75 / 4))
