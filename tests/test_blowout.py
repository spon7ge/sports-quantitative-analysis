import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.minutes.blowout import (
    blowout_shift,
    fit_blowout,
    starter_minutes_by_margin,
)

STARTER = np.array([True] * 5 + [False] * 4)
MINUTES = np.array([34.0, 34.0, 32.0, 30.0, 30.0, 24.0, 20.0, 18.0, 18.0])


def test_blowout_takes_minutes_from_starters_and_gives_them_to_the_bench():
    shifted = blowout_shift(MINUTES, STARTER, blowout=True, cut=4.0, rate=0.25)

    assert shifted[:5] == pytest.approx(MINUTES[:5] - 3.0)
    assert shifted[5:] == pytest.approx(MINUTES[5:] + 3.0 * 5 / 4)
    assert shifted.sum() == pytest.approx(240.0)


def test_close_game_gives_starters_back_their_share_of_the_cut():
    shifted = blowout_shift(MINUTES, STARTER, blowout=False, cut=4.0, rate=0.25)

    assert shifted[:5] == pytest.approx(MINUTES[:5] + 1.0)
    assert shifted.sum() == pytest.approx(240.0)


def test_blowout_and_close_games_differ_by_the_cut_and_average_to_the_input():
    blowout = blowout_shift(MINUTES, STARTER, blowout=True, cut=4.0, rate=0.25)
    close = blowout_shift(MINUTES, STARTER, blowout=False, cut=4.0, rate=0.25)

    assert (close - blowout)[:5] == pytest.approx([4.0] * 5)
    assert 0.25 * blowout + 0.75 * close == pytest.approx(MINUTES)


def test_players_without_minutes_stay_at_zero():
    minutes = np.append(MINUTES[:8], 0.0)
    minutes[7] += 18.0

    shifted = blowout_shift(minutes, STARTER, blowout=True, cut=4.0, rate=0.25)

    assert shifted[8] == 0.0
    assert shifted.sum() == pytest.approx(240.0)


def test_rotation_without_a_bench_is_unchanged():
    minutes = np.array([48.0] * 5)

    shifted = blowout_shift(minutes, np.array([True] * 5), blowout=True)

    assert shifted == pytest.approx(minutes)


def test_shift_keeps_every_player_within_a_game_and_the_team_at_240():
    minutes = np.array([47.0] * 5 + [2.5, 2.5])
    starter = np.array([True] * 5 + [False] * 2)

    shifted = blowout_shift(minutes, starter, blowout=False, cut=10.0, rate=0.5)

    assert (shifted >= 0).all() and (shifted <= 48 + 1e-9).all()
    assert shifted.sum() == pytest.approx(240.0)


def test_built_stints_give_each_team_its_starters_minutes_and_final_margin():
    games = starter_minutes_by_margin(*_built(final={"g1": (120, 95), "g2": (101, 100)}))

    row = games.set_index(["game_id", "team_id"])
    # Starters 1-5 play 40 minutes; player 5 sits the last 8 for player 6.
    assert row.loc[("g1", 10), "starter_min"] == pytest.approx((4 * 48 + 40) / 5)
    assert row.loc[("g1", 20), "starter_min"] == pytest.approx(48.0)
    assert row.loc[("g1", 10), "margin"] == 25
    assert row.loc[("g2", 20), "margin"] == 1
    assert list(games.columns) == ["game_id", "team_id", "starter_min", "margin"]


def test_overtime_minutes_do_not_count_toward_starter_minutes():
    stints, teams = _built(final={"g1": (120, 118), "g2": (101, 100)}, overtime=True)

    games = starter_minutes_by_margin(stints, teams).set_index(["game_id", "team_id"])

    assert games.loc[("g1", 20), "starter_min"] == pytest.approx(48.0)


def test_fit_measures_blowout_rate_and_starter_cut():
    games = pd.DataFrame(
        {
            "game_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "team_id": [1, 2] * 4,
            "starter_min": [27.0, 29.0, 32.0, 30.0, 31.0, 31.0, 30.0, 32.0],
            "margin": [21, 21, 5, 5, 20, 20, 3, 3],
        }
    )

    fit = fit_blowout(games, margin=21)

    assert fit["rate"] == pytest.approx(0.25)
    assert fit["cut"] == pytest.approx(31.0 - 28.0)
    assert fit["n_games"] == 4


def test_fit_needs_both_blowouts_and_close_games():
    games = pd.DataFrame(
        {"game_id": ["a"], "team_id": [1], "starter_min": [30.0], "margin": [5]}
    )

    with pytest.raises(ValueError, match="blowout"):
        fit_blowout(games)


def _built(final, overtime=False):
    rows = []
    for game in final:
        base = {
            "gameId": game,
            "home_team_id": 10,
            "away_team_id": 20,
            **{f"away_{i}_id": 20 + i for i in range(1, 6)},
            "start_margin_home": 0,
        }
        rows.append(
            base
            | {"period": 1, "start": 0.0, "seconds": 2400.0}
            | {f"home_{i}_id": i for i in range(1, 6)}
        )
        rows.append(
            base
            | {"period": 4, "start": 2400.0, "seconds": 480.0}
            | {f"home_{i}_id": i for i in range(1, 5)}
            | {"home_5_id": 6}
        )
        if overtime and game == "g1":
            rows.append(
                base
                | {"period": 5, "start": 2880.0, "seconds": 300.0}
                | {f"home_{i}_id": i for i in range(1, 6)}
            )
    teams = pd.DataFrame(
        [
            {"gameId": game, "side": side, "pts": pts}
            for game, (home, away) in final.items()
            for side, pts in (("h", home), ("v", away))
        ]
    )
    return pd.DataFrame(rows), teams
