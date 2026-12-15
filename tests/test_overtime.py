import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.minutes.overtime import (
    OT_MINUTES,
    fit_overtime_power,
    overtime_period_minutes,
    period_minutes_from_stints,
)


def test_one_period_fills_five_slots_and_caps_each_player_at_the_period():
    regulation = np.array([40.0, 38.0, 36.0, 34.0, 32.0, 20.0, 12.0, 0.0])

    period = overtime_period_minutes(regulation, power=15)

    assert period.sum() == pytest.approx(5 * OT_MINUTES)
    assert (period <= OT_MINUTES + 1e-9).all()
    assert period[:5] == pytest.approx([OT_MINUTES] * 5, abs=0.05)
    assert period[5:] == pytest.approx([0.0, 0.0, 0.0], abs=0.05)


def test_power_one_shares_overtime_in_proportion_to_regulation_minutes():
    regulation = np.array([30.0] * 8)

    period = overtime_period_minutes(regulation, power=1)

    assert period == pytest.approx([25 / 8] * 8)


def test_players_without_regulation_minutes_get_no_overtime():
    regulation = np.array([48.0, 48.0, 48.0, 48.0, 48.0, 0.0])

    period = overtime_period_minutes(regulation, power=1)

    assert period[-1] == 0
    assert period[:5] == pytest.approx([OT_MINUTES] * 5)


def test_fewer_than_five_players_cannot_fill_an_overtime_period():
    with pytest.raises(ValueError, match="five"):
        overtime_period_minutes(np.array([48.0, 48.0, 48.0, 48.0, 0.0]))


def test_fit_prefers_a_steep_power_when_the_top_five_play_overtime():
    periods = _periods(ot_minutes=[5, 5, 5, 5, 5, 0, 0])

    best, errors = fit_overtime_power(periods, powers=[1, 4, 15])

    assert best == 15
    assert errors.idxmin() == 15
    assert errors.loc[1] > errors.loc[15]


def test_fit_prefers_power_one_when_overtime_follows_regulation_minutes():
    regulation = np.array([40.0, 38.0, 36.0, 34.0, 32.0, 30.0, 30.0])
    proportional = overtime_period_minutes(regulation, power=1)

    best, _ = fit_overtime_power(
        _periods(ot_minutes=proportional, regulation=regulation), powers=[1, 4, 15]
    )

    assert best == 1


def test_fit_rejects_a_table_without_overtime_periods():
    periods = _periods(ot_minutes=[5, 5, 5, 5, 5, 0, 0])

    with pytest.raises(ValueError, match="overtime"):
        fit_overtime_power(periods[periods["period"] <= 4], powers=[1])


def test_built_stints_become_minutes_per_player_team_and_period():
    stints = pd.DataFrame(
        {
            "stint_id": [1, 2, 3],
            "gameId": ["0022600001"] * 3,
            "period": [1, 1, 5],
            "home_team_id": [10] * 3,
            "away_team_id": [20] * 3,
            **{f"home_{i}_id": [i, i, i] for i in range(1, 6)},
            **{f"away_{i}_id": [20 + i, 20 + i, 20 + i] for i in range(1, 6)},
            "start": [0.0, 600.0, 2880.0],
            "seconds": [600.0, 120.0, 300.0],
            "start_margin_home": [0, 2, 0],
        }
    )
    stints.loc[1, "home_5_id"] = 6

    periods = period_minutes_from_stints(stints)

    home = periods[periods["team_id"].eq(10)].set_index(["player_id", "period"])
    assert home.loc[(5, 1), "min"] == pytest.approx(10.0)
    assert home.loc[(6, 1), "min"] == pytest.approx(2.0)
    assert home.loc[(1, 5), "min"] == pytest.approx(5.0)
    totals = periods.groupby(["team_id", "period"])["min"].sum()
    assert totals.loc[(20, 1)] == pytest.approx(60.0)
    assert totals.loc[(10, 5)] == pytest.approx(25.0)
    assert list(periods.columns) == ["game_id", "team_id", "player_id", "period", "min"]


def _periods(ot_minutes, regulation=None):
    if regulation is None:
        regulation = np.array([40.0, 38.0, 36.0, 34.0, 32.0, 30.0, 30.0])
    rows = []
    for player_id, (reg, ot) in enumerate(zip(regulation, ot_minutes), start=1):
        for period in range(1, 5):
            rows.append(("g1", 10, player_id, period, reg / 4))
        rows.append(("g1", 10, player_id, 5, float(ot)))
    return pd.DataFrame(
        rows, columns=["game_id", "team_id", "player_id", "period", "min"]
    )
