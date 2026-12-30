"""Walk-forward scoring-layer backtest helpers. scoring.py stays unchanged."""

import numpy as np
import pandas as pd
import pytest

from game_simulation_engine.scoring.scoring import ZONE_SHOTS, Scoring
from game_simulation_engine.scoring.scoring_backtest import (
    MINUTES_GROUPS,
    apply_defense,
    classify_one_of_one,
    coverage_hit,
    expected_play_points,
    minutes_group,
    play_count,
    shooting_points,
    special_free_throws,
    walk_forward_std_rates,
)


def _events(rows):
    frame = pd.DataFrame(rows)
    defaults = {
        "period": 1,
        "clock": "PT10M00.00S",
        "team_id": 10,
        "home_team_id": 10,
        "away_team_id": 20,
        "shotArea": pd.NA,
        "ft_made": False,
        "pts": 0,
        "actionId": range(1, len(frame) + 1),
    }
    for column, value in defaults.items():
        if column not in frame.columns:
            frame[column] = value
    return frame


def test_plain_one_of_one_after_same_player_make_is_an_and_one():
    events = _events(
        [
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Made Shot",
                "subType": "Layup",
                "shotArea": "Restricted Area",
                "pts": 2,
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Foul",
                "subType": "Shooting",
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw 1 of 1",
                "ft_made": True,
                "pts": 1,
            },
        ]
    )

    labeled = classify_one_of_one(events)

    assert list(labeled["is_and_one"]) == [True]
    assert labeled["is_and_one"].sum() == 1


def test_one_of_one_after_a_turnover_is_not_an_and_one():
    events = _events(
        [
            {
                "gameId": "g1",
                "player_id": 8,
                "actionType": "Turnover",
                "subType": "Lost Ball",
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw 1 of 1",
                "ft_made": True,
                "pts": 1,
            },
        ]
    )

    labeled = classify_one_of_one(events)

    assert list(labeled["is_and_one"]) == [False]


def test_one_of_one_after_a_teammate_make_is_not_an_and_one():
    events = _events(
        [
            {
                "gameId": "g1",
                "player_id": 8,
                "actionType": "Made Shot",
                "subType": "Jump Shot",
                "shotArea": "center 3",
                "pts": 3,
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw 1 of 1",
                "ft_made": True,
                "pts": 1,
            },
        ]
    )

    labeled = classify_one_of_one(events)

    assert list(labeled["is_and_one"]) == [False]


def test_flagrant_one_of_one_is_left_out_of_the_and_one_count():
    events = _events(
        [
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Made Shot",
                "subType": "Layup",
                "shotArea": "Restricted Area",
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw Flagrant 1 of 1",
                "ft_made": True,
                "pts": 1,
            },
        ]
    )

    labeled = classify_one_of_one(events)

    assert labeled.empty


def test_special_free_throws_split_technical_flagrant_and_clear_path():
    events = _events(
        [
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw Technical",
                "ft_made": True,
                "pts": 1,
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw Flagrant 1 of 2",
                "ft_made": True,
                "pts": 1,
            },
            {
                "gameId": "g1",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw Flagrant 2 of 2",
                "ft_made": False,
                "pts": 0,
            },
            {
                "gameId": "g1",
                "player_id": 8,
                "actionType": "Free Throw",
                "subType": "Free Throw Clear Path 1 of 2",
                "ft_made": True,
                "pts": 1,
            },
            {
                "gameId": "g1",
                "player_id": 8,
                "actionType": "Free Throw",
                "subType": "Free Throw 1 of 2",
                "ft_made": True,
                "pts": 1,
            },
            {
                "gameId": "g2",
                "player_id": 7,
                "actionType": "Free Throw",
                "subType": "Free Throw Technical",
                "ft_made": False,
                "pts": 0,
            },
        ]
    )

    totals = special_free_throws(events)

    assert totals["games"] == 2
    assert totals["technical_pts"] == 1
    assert totals["flagrant_pts"] == 1
    assert totals["clear_path_pts"] == 1
    assert totals["pts_per_game"] == pytest.approx(1.5)
    assert totals["technical_pts_per_game"] == pytest.approx(0.5)


def test_play_count_is_turnovers_plus_trips_plus_zone_shots():
    row = pd.Series(
        {
            "tov": 2,
            "ft_trip": 1,
            "rim": 3,
            "paint": 1,
            "mid": 0,
            "corner3": 2,
            "above_break3": 4,
        }
    )

    assert play_count(row) == 13


def test_shooting_points_add_zone_makes_and_and_one_trips():
    row = pd.Series(
        {
            "rim_m": 2,
            "paint_m": 1,
            "mid_m": 0,
            "corner3_m": 1,
            "above_break3_m": 1,
            "ft_trip": 1,
            "trip3": 0,
            "and1": 1,
            "and1_m": 1,
            "trip_ftm": 2,
        }
    )

    # 4 rim + 2 paint + 3 corner + 3 above-break + 2 trip FTs + 1 and-one FT
    assert shooting_points(row) == 15


def test_expected_play_points_matches_the_simulator_formula():
    rates = {
        "tov": 0.10,
        "ft_trip": 0.10,
        "rim": 0.30,
        "paint": 0.10,
        "mid": 0.10,
        "corner3": 0.10,
        "above_break3": 0.20,
        "rim_pct": 0.60,
        "paint_pct": 0.40,
        "mid_pct": 0.40,
        "corner3_pct": 0.40,
        "above_break3_pct": 0.35,
        "ft_pct": 0.80,
        "trip3_rate": 0.10,
        "and1_rate": 0.05,
    }

    trips = 0.10 * (2.0 + 0.10) * 0.80
    shots = (
        0.30 * 0.60 * (2 + 0.05 * 0.80)
        + 0.10 * 0.40 * (2 + 0.05 * 0.80)
        + 0.10 * 0.40 * (2 + 0.05 * 0.80)
        + 0.10 * 0.40 * (3 + 0.05 * 0.80)
        + 0.20 * 0.35 * (3 + 0.05 * 0.80)
    )
    assert expected_play_points(rates, ZONE_SHOTS) == pytest.approx(trips + shots)


def test_defense_shifts_rim_make_rate_and_renormalizes_the_mix():
    rates = {
        "tov": 0.20,
        "ft_trip": 0.10,
        "rim": 0.40,
        "paint": 0.10,
        "mid": 0.05,
        "corner3": 0.05,
        "above_break3": 0.10,
        "rim_pct": 0.60,
        "paint_pct": 0.40,
        "mid_pct": 0.40,
        "corner3_pct": 0.40,
        "above_break3_pct": 0.35,
        "ft_pct": 0.80,
        "trip3_rate": 0.0,
        "and1_rate": 0.0,
    }
    shifted = apply_defense(
        rates,
        {"rim_pct": 0.4, "tov": 1.2, "ft_trip": 1.0},
        mix=["tov", "ft_trip", *ZONE_SHOTS],
        shots=ZONE_SHOTS,
    )

    expected_rim = 1 / (1 + np.exp(-(np.log(0.60 / 0.40) + 0.4)))
    mix = ["tov", "ft_trip", *ZONE_SHOTS]
    assert shifted["rim_pct"] == pytest.approx(expected_rim)
    assert shifted["paint_pct"] == pytest.approx(0.40)
    assert sum(shifted[name] for name in mix) == pytest.approx(1.0)
    assert shifted["tov"] > rates["tov"]
    assert shifted["rim"] < rates["rim"]


def test_coverage_hit_uses_the_central_interval():
    draws = np.linspace(0, 100, 101)

    assert coverage_hit(50, draws, 0.50)
    assert not coverage_hit(10, draws, 0.50)
    assert coverage_hit(10, draws, 0.90)
    assert not coverage_hit(2, draws, 0.90)


def test_minutes_groups_cover_the_rotation():
    assert minutes_group(8) == MINUTES_GROUPS[0]
    assert minutes_group(15) == MINUTES_GROUPS[1]
    assert minutes_group(25) == MINUTES_GROUPS[2]
    assert minutes_group(32) == MINUTES_GROUPS[3]


def test_season_to_date_rates_ignore_the_game_being_scored():
    history = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "game_date": "2026-11-01",
                "player_id": 7,
                "tov": 1,
                "ft_trip": 0,
                "rim": 4,
                "paint": 0,
                "mid": 0,
                "corner3": 0,
                "above_break3": 0,
                "rim_m": 2,
                "paint_m": 0,
                "mid_m": 0,
                "corner3_m": 0,
                "above_break3_m": 0,
                "trip3": 0,
                "and1": 0,
                "ftm": 0,
                "fta": 0,
            },
            {
                "game_id": "g2",
                "game_date": "2026-11-03",
                "player_id": 7,
                "tov": 0,
                "ft_trip": 0,
                "rim": 4,
                "paint": 0,
                "mid": 0,
                "corner3": 0,
                "above_break3": 0,
                "rim_m": 4,
                "paint_m": 0,
                "mid_m": 0,
                "corner3_m": 0,
                "above_break3_m": 0,
                "trip3": 0,
                "and1": 0,
                "ftm": 0,
                "fta": 0,
            },
        ]
    )
    league = pd.Series(
        {
            "tov": 0.12,
            "ft_trip": 0.10,
            "rim": 0.30,
            "paint": 0.12,
            "mid": 0.10,
            "corner3": 0.08,
            "above_break3": 0.18,
            "rim_pct": 0.62,
            "paint_pct": 0.42,
            "mid_pct": 0.41,
            "corner3_pct": 0.39,
            "above_break3_pct": 0.36,
            "ft_pct": 0.78,
            "trip3_rate": 0.08,
            "and1_rate": 0.04,
        }
    )

    rates = walk_forward_std_rates(history, player_id=7, before="2026-11-03", league=league)

    assert rates["tov"] == pytest.approx(1 / 5)
    assert rates["rim_pct"] == pytest.approx(0.5)
    later = walk_forward_std_rates(history, player_id=7, before="2026-11-04", league=league)
    assert later["rim_pct"] == pytest.approx(6 / 8)


def test_unknown_player_keeps_the_league_season_to_date_rates():
    history = pd.DataFrame(
        columns=[
            "game_id",
            "game_date",
            "player_id",
            "tov",
            "ft_trip",
            *ZONE_SHOTS,
            *[f"{zone}_m" for zone in ZONE_SHOTS],
            "trip3",
            "and1",
            "ftm",
            "fta",
        ]
    )
    league = pd.Series({"tov": 0.12, "rim_pct": 0.62, "ft_pct": 0.78})

    rates = walk_forward_std_rates(history, player_id=99, before="2026-11-03", league=league)

    assert rates["tov"] == pytest.approx(0.12)
    assert rates["rim_pct"] == pytest.approx(0.62)


def test_scoring_rates_before_a_date_do_not_use_that_date():
    box = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "game_date": "2026-11-01",
                "player_id": 7,
                "min": 30.0,
                "fgm": 5,
                "fga": 10,
                "fg3_m": 1,
                "fg3_a": 3,
                "ftm": 2,
                "fta": 2,
                "tov": 1,
            },
            {
                "game_id": "g2",
                "game_date": "2026-11-03",
                "player_id": 7,
                "min": 30.0,
                "fgm": 10,
                "fga": 10,
                "fg3_m": 3,
                "fg3_a": 3,
                "ftm": 2,
                "fta": 2,
                "tov": 0,
            },
        ]
    )
    scoring = Scoring(box, team_shock_sd=0)
    before = scoring.player_rates(before="2026-11-03").loc[7, "fg2_pct"]
    after = scoring.player_rates(before="2026-11-04").loc[7, "fg2_pct"]

    assert before != after
