import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.end_game.end_game import (
    MAX_MARGIN,
    EndGamePolicy,
    end_game_possessions,
    fit_end_game_policy,
    fit_shot_shifts,
)


def test_possessions_change_on_makes_defensive_rebounds_turnovers_and_free_throws():
    events = _events(
        [
            # Home scores, away misses and home rebounds, home turns it over,
            # then away is fouled away from the ball and makes both.
            (100, "h", "Made Shot", "Layup", 2, 2, 0, ""),
            (90, "v", "Missed Shot", "Jump Shot", 3, 2, 0, ""),
            (88, "h", "Rebound", "Unknown", 0, 2, 0, "def"),
            (75, "h", "Turnover", "Bad Pass", 0, 2, 0, ""),
            (73, "h", "Foul", "Personal", 0, 2, 0, ""),
            (73, "v", "Free Throw", "Free Throw 1 of 2", 0, 2, 1, ""),
            (73, "v", "Free Throw", "Free Throw 2 of 2", 0, 2, 2, ""),
            (60, "h", "Made Shot", "Jump Shot", 3, 5, 2, ""),
        ]
    )

    poss = end_game_possessions(events)

    assert list(poss["offense"]) == ["v", "h", "v", "h"]
    assert list(poss["start"]) == [100, 88, 75, 73]
    assert list(poss["dur"]) == [12, 13, 2, 13]
    assert list(poss["margin"]) == [-2, 2, -2, 0]
    assert list(poss["pts"]) == [0, 0, 2, 3]
    assert list(poss["foul"]) == [False, False, True, False]
    assert list(poss["fg3a"]) == [True, False, False, True]


def test_an_and_one_free_throw_ends_the_possession_not_the_basket():
    events = _events(
        [
            (100, "h", "Made Shot", "Layup", 2, 2, 0, ""),
            (90, "v", "Made Shot", "Layup", 2, 2, 2, ""),
            (90, "v", "Free Throw", "Free Throw 1 of 1", 0, 2, 3, ""),
            (80, "h", "Made Shot", "Layup", 2, 4, 3, ""),
        ]
    )

    poss = end_game_possessions(events)

    assert list(poss["offense"]) == ["v", "h"]
    assert list(poss["foul"]) == [False, False]


def test_fit_measures_fouls_threes_and_clock_by_margin_and_time():
    poss = pd.DataFrame(
        {
            "margin": [2] * 10 + [-3] * 10 + [2] * 4,
            "start": [10] * 10 + [10] * 10 + [100] * 4,
            "dur": [2] * 8 + [6, 6] + [5] * 10 + [18] * 4,
            "foul": [True] * 8 + [False] * 2 + [False] * 10 + [False] * 4,
            "fga": [False] * 8 + [True] * 2 + [True] * 10 + [True] * 4,
            "fg3a": [False] * 10 + [True] * 9 + [False] + [False] * 4,
        }
    )

    policy = EndGamePolicy(fit_end_game_policy(poss, prior=0))

    assert policy.lookup(2, 10)[0] == pytest.approx(0.8)
    assert policy.lookup(2, 100)[1] == pytest.approx(18.0)
    assert policy.lookup(-3, 10)[2] == pytest.approx(0.9)
    assert policy.foul_seconds == pytest.approx(2.0)


def test_a_trailing_team_hurries_late_but_a_leader_keeps_running_clock():
    poss = pd.DataFrame(
        {
            "margin": [-2] * 10 + [-2] * 10 + [2] * 10 + [2] * 10,
            "start": [100] * 10 + [15] * 10 + [100] * 10 + [15] * 10,
            "dur": [12.0] * 10 + [5.0] * 10 + [18.0] * 10 + [3.0] * 10,
            "foul": [False] * 40,
            "fga": [True] * 40,
            "fg3a": [False] * 40,
        }
    )

    policy = EndGamePolicy(fit_end_game_policy(poss, prior=0))

    assert policy.lookup(-2, 100)[1] == pytest.approx(12.0)
    assert policy.lookup(-2, 15)[1] == pytest.approx(5.0)
    assert policy.lookup(2, 100)[1] == pytest.approx(18.0)
    assert policy.lookup(2, 30)[1] == pytest.approx(18.0)


def test_with_the_shot_clock_off_a_team_can_hold_for_the_last_shot():
    poss = pd.DataFrame(
        {
            "margin": [0] * 20,
            "start": [20.0] * 10 + [100.0] * 10,
            "dur": [18.0] * 6 + [5.0] * 4 + [16.0] * 10,
            "foul": [False] * 20,
            "fga": [True] * 20,
            "fg3a": [False] * 20,
            "last": [True] * 6 + [False] * 14,
        }
    )

    policy = EndGamePolicy(fit_end_game_policy(poss, prior=0))

    # Six of ten tied possessions at 20 seconds held to the buzzer; the rest
    # took 5 seconds and gave the ball back.
    assert policy.p_last(0, 20) == pytest.approx(0.6)
    assert policy.lookup(0, 20)[1] == pytest.approx(5.0)
    assert policy.p_last(0, 100) == 0.0
    assert policy.lookup(0, 100)[1] == pytest.approx(16.0)


def test_possessions_mark_the_last_one_of_each_period():
    events = _events(
        [
            (100, "h", "Made Shot", "Layup", 2, 2, 0, ""),
            (90, "v", "Missed Shot", "Jump Shot", 3, 2, 0, ""),
            (88, "h", "Rebound", "Unknown", 0, 2, 0, "def"),
            (60, "h", "Made Shot", "Jump Shot", 3, 5, 0, ""),
        ]
    )

    poss = end_game_possessions(events)

    assert list(poss["offense"]) == ["v", "h"]
    assert list(poss["last"]) == [False, True]


def test_sparse_cells_shrink_toward_their_time_bin():
    poss = pd.DataFrame(
        {
            "margin": [1] * 40 + [5],
            "start": [5] * 41,
            "dur": [2] * 41,
            "foul": [True] * 40 + [False],
            "fga": [False] * 40 + [True],
            "fg3a": [False] * 41,
        }
    )

    table = fit_end_game_policy(poss, prior=20)
    policy = EndGamePolicy(table)

    pooled = 40 / 41
    assert policy.lookup(5, 5)[0] == pytest.approx((0 + 20 * pooled) / 21)


def test_lookup_clips_large_margins_and_reads_the_time_bin():
    table = fit_end_game_policy(_uniform_possessions(), prior=0)
    policy = EndGamePolicy(table)

    assert policy.lookup(30, 50) == policy.lookup(MAX_MARGIN + 1, 50)
    assert policy.lookup(-30, 50) == policy.lookup(-MAX_MARGIN - 1, 50)
    assert policy.lookup(0, 3.5) == policy.lookup(0, 11.9)
    assert policy.lookup(0, 0.0) == policy.lookup(0, 2.9)
    assert policy.p_last(0, 0.0) == policy.p_last(0, 2.9)


def test_forced_three_tops_up_the_normal_three_share():
    table = fit_end_game_policy(_uniform_possessions(), prior=0)
    policy = EndGamePolicy(table)
    policy.base_three = 0.4

    assert policy.force_three(0.4) == 0.0
    assert policy.force_three(0.25) == 0.0
    assert policy.force_three(0.85) == pytest.approx(0.45 / 0.6)


def test_shot_shifts_compare_late_close_makes_with_the_whole_game():
    shots = pd.DataFrame(
        {
            # Every shot: twos 5 of 12, threes 5 of 13. Close and under 3 seconds:
            # twos 1 of 4, threes 1 of 5.
            "sec_left": [500.0] * 16 + [2.0] * 9,
            "period": [2] * 16 + [4] * 9,
            "margin": [0] * 25,
            "shotValue": [2] * 8 + [3] * 8 + [2] * 4 + [3] * 5,
            "made": [True] * 4
            + [False] * 4
            + [True] * 4
            + [False] * 4
            + [True]
            + [False] * 3
            + [True]
            + [False] * 4,
        }
    )

    shifts = fit_shot_shifts(shots, prior=0)

    two, three = shifts.loc[0, ["shift2", "shift3"]]
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    all_two, all_three = 5 / 12, 5 / 13
    assert two == pytest.approx(logit(0.25) - logit(all_two))
    assert three == pytest.approx(logit(0.2) - logit(all_three))
    assert shifts.loc[3, "shift2"] == 0.0


def test_policy_reads_shot_shifts_by_the_clock_at_the_shot():
    shifts = pd.DataFrame({"shift2": np.arange(8.0), "shift3": -np.arange(8.0)})
    table = fit_end_game_policy(_uniform_possessions(), prior=0, shot_shifts=shifts)
    policy = EndGamePolicy(table)

    assert policy.shot_shift(0.0) == (0.0, 0.0)
    assert policy.shot_shift(5.0) == (1.0, -1.0)
    assert policy.shot_shift(119.0) == (7.0, -7.0)


def test_policy_round_trips_through_csv(tmp_path):
    policy = EndGamePolicy(fit_end_game_policy(_uniform_possessions(), prior=0))

    path = policy.save(tmp_path / "policy.csv")
    loaded = EndGamePolicy.load(path)

    assert loaded.lookup(3, 20) == policy.lookup(3, 20)
    assert loaded.foul_seconds == policy.foul_seconds
    assert loaded.base_three == policy.base_three


def test_shipped_policy_fouls_a_narrow_leader_late_and_not_early():
    policy = EndGamePolicy.load()

    assert policy.lookup(2, 10)[0] > 0.6
    assert policy.lookup(2, 110)[0] < 0.1
    assert policy.lookup(-3, 5)[2] > 0.7
    assert policy.shot_shift(0.5)[1] < -0.3


def _uniform_possessions():
    margins = np.arange(-MAX_MARGIN - 1, MAX_MARGIN + 2)
    starts = [2, 5, 15, 30, 40, 55, 75, 110]
    rows = [
        {
            "margin": m,
            "start": s,
            "dur": 10.0,
            "foul": False,
            "fga": True,
            "fg3a": bool(m < 0),
        }
        for m in margins
        for s in starts
    ]
    return pd.DataFrame(rows)


def _events(rows):
    frame = pd.DataFrame(
        rows,
        columns=[
            "sec_left",
            "side",
            "actionType",
            "subType",
            "shotValue",
            "score_h",
            "score_v",
            "reb_type",
        ],
    )
    frame.insert(0, "gameId", "g1")
    frame.insert(1, "period", 4)
    frame["actionNumber"] = range(1, len(frame) + 1)
    return frame
