"""Minutes, spread and team-strength fixes from the engine update."""

import numpy as np
import pandas as pd
import pytest
from test_simulation import _simulator, _six_man_rotations


def _logs(results):
    rows = []
    for i, (home, away, home_pts, away_pts) in enumerate(results):
        date = pd.Timestamp("2026-11-01") + pd.Timedelta(days=i)
        for team, other, pts, opp, sign in (
            (home, away, home_pts, away_pts, "vs."),
            (away, home, away_pts, home_pts, "@"),
        ):
            rows.append(
                {
                    "season_year": "2026-27",
                    "game_id": f"g{i}",
                    "game_date": date,
                    "team_id": team,
                    "team_abbreviation": team,
                    "matchup": f"{team} {sign} {other}",
                    "team_pts": pts,
                    "opp_pts": opp,
                }
            )
    return pd.DataFrame(rows)


def test_rating_favors_the_team_that_wins_and_ignores_later_games():
    from game_simulation_engine.team_outcome.team_rating import expected_margin

    results = [("AAA", "BBB", 115, 105), ("BBB", "AAA", 100, 110)] * 5
    logs = _logs(results)
    before = "2026-11-11"
    strong_home = expected_margin(logs, "AAA", "BBB", before)
    weak_home = expected_margin(logs, "BBB", "AAA", before)
    assert strong_home > 3
    assert weak_home < -3
    later = _logs(results + [("BBB", "AAA", 150, 90)] * 3)
    assert expected_margin(later, "AAA", "BBB", before) == pytest.approx(strong_home)


def test_rating_waits_for_enough_games():
    from game_simulation_engine.team_outcome.team_rating import expected_margin

    logs = _logs([("AAA", "BBB", 115, 105)] * 4)
    assert expected_margin(logs, "AAA", "BBB", "2026-12-01") is None


def test_score_time_q4_trail_is_faster_and_takes_more_threes():
    from game_simulation_engine.simulations.score_time import lookup

    trail = lookup(margin=-16, quarter=4)
    lead = lookup(margin=10, quarter=4)
    close_q1 = lookup(margin=0, quarter=1)
    # Q4: a trailing team speeds up; a leading team uses more clock.
    assert trail.pace < 1.0 < lead.pace
    assert trail.three > lead.three
    # Effects are centered, so a close first quarter stays near the baseline.
    assert abs(close_q1.pace - 1.0) < 0.05
    assert abs(close_q1.three) < 0.02


def test_score_time_lookup_ignores_the_last_two_minutes():
    from game_simulation_engine.simulations.score_time import lookup

    live = lookup(margin=-12, quarter=4, seconds_left=180)
    late = lookup(margin=-12, quarter=4, seconds_left=90)
    assert live.pace != 1.0 or live.three != 0.0 or live.make != 0.0
    assert late.pace == 1.0
    assert late.three == 0.0
    assert late.make == 0.0


def _shot_row(game, action, team, home, away, n, shot_area="Restricted Area", shot_value=2):
    side = "h" if team == home else "v"
    return {
        "gameId": game,
        "player_id": 10 + (0 if team == home else 1),
        "actionType": action,
        "subType": "" if action != "Free Throw" else "1 of 2",
        "shotArea": shot_area if "Shot" in action else None,
        "team_id": team,
        "home_team_id": home,
        "away_team_id": away,
        "side": side,
        "shotValue": shot_value,
        "actionNumber": n,
    }


def _defense_box_and_pbp():
    """Two defenses: team 1 forces turnovers, team 2 does not."""
    box_rows, events = [], []
    home, soft, tough = 1, 2, 3
    for i, (game, away) in enumerate((("g0", tough), ("g1", tough), ("g2", soft), ("g3", soft))):
        date = pd.Timestamp("2026-11-01") + pd.Timedelta(days=i)
        for team in (home, away):
            box_rows.append(
                {
                    "game_id": game,
                    "game_date": date,
                    "player_id": 10 + (0 if team == home else 1),
                    "min": 32,
                    "fgm": 8,
                    "fga": 16,
                    "fg3_m": 2,
                    "fg3_a": 6,
                    "ftm": 4,
                    "fta": 4,
                    "tov": 2,
                }
            )
        n = 0
        for offense, defense in ((home, away), (away, home)):
            # 40 plays: the tough defense forces 12 turnovers, the soft one 4.
            forced = 12 if defense == tough else 4
            trips = 6 if defense == tough else 2
            shots = 40 - forced - trips
            for _ in range(forced):
                events.append(_shot_row(game, "Turnover", offense, home, away, n))
                n += 1
            for _ in range(trips):
                events.append(_shot_row(game, "Free Throw", offense, home, away, n))
                n += 1
            for k in range(shots):
                made = "Made Shot" if k % 2 == 0 else "Missed Shot"
                events.append(_shot_row(game, made, offense, home, away, n))
                n += 1
    return pd.DataFrame(box_rows), pd.DataFrame(events)


def test_defense_event_priors_are_finite_when_teams_differ():
    from game_simulation_engine.scoring.scoring import fit_defense_event_priors

    rows = []
    for team, tov, plays in ((1, 80, 800), (2, 120, 800), (3, 100, 800), (4, 90, 800)):
        rows.append({"team_id": team, "tov": tov, "ft_trip": 60, "plays": plays})
    priors = fit_defense_event_priors(pd.DataFrame(rows))
    assert priors["tov"] > 0
    assert np.isfinite(priors["tov"])


def test_forced_turnover_defense_raises_opponent_tov_share():
    from game_simulation_engine.scoring.scoring import Scoring

    box, pbp = _defense_box_and_pbp()
    scoring = Scoring(box, pbp=pbp, defense_events=True)
    tough = scoring.defense(3, before="2026-12-01")
    soft = scoring.defense(2, before="2026-12-01")
    assert tough["tov"] > 1.0 > soft["tov"]

    posterior = scoring.rate_posterior([10], before="2026-12-01")
    rng = np.random.default_rng(0)
    vs_tough = scoring.draw_rates(posterior, rng, defense=tough)[10]
    rng = np.random.default_rng(0)
    vs_soft = scoring.draw_rates(posterior, rng, defense=soft)[10]
    mix = scoring.mix
    assert vs_tough["tov"] > vs_soft["tov"]
    assert sum(vs_tough[name] for name in mix) == pytest.approx(1.0)
    assert sum(vs_soft[name] for name in mix) == pytest.approx(1.0)


def test_defense_events_off_leaves_the_play_mix_alone():
    from game_simulation_engine.scoring.scoring import Scoring

    box, pbp = _defense_box_and_pbp()
    scoring = Scoring(box, pbp=pbp, defense_events=False)
    shifts = scoring.defense(3, before="2026-12-01")
    assert "tov" not in shifts
    posterior = scoring.rate_posterior([10], before="2026-12-01")
    drawn = scoring.draw_rates(posterior, np.random.default_rng(1), defense=shifts)[10]
    assert sum(drawn[name] for name in scoring.mix) == pytest.approx(1.0)


def test_live_default_leaves_defense_events_off():
    from game_simulation_engine.scoring.scoring import Scoring

    box, pbp = _defense_box_and_pbp()
    scoring = Scoring(box, pbp=pbp)
    assert scoring.defense_events is False
    shifts = scoring.defense(3, before="2026-12-01")
    assert "tov" not in shifts
    assert "ft_trip" not in shifts


def test_default_team_shooting_shock_is_off():
    from game_simulation_engine.scoring.scoring import TEAM_SHOOTING_SHOCK_SD

    assert TEAM_SHOOTING_SHOCK_SD == 0.0


def test_default_engine_tightens_spread_and_leaves_optional_effects_off():
    simulator, _ = _simulator()
    assert simulator.margin_reversion == 0.006
    assert simulator.total_reversion == 0.003
    assert simulator.score_time is False
    assert simulator.rating_weight == 0.5


def test_locked_minutes_hold_in_blowouts():
    rotation, away = _six_man_rotations()
    simulator, pace = _simulator(
        blowout_lead=1.0,
        blowout_rate=1.0,
        seed=4,
        home_court=0.0,
        margin_reversion=0.0,
        total_reversion=0.0,
    )
    players, games = simulator.run(
        rotation,
        away,
        pace,
        n=40,
        before="2026-12-13",
        locked_minutes={1: 20.0},
    )
    minutes = players.loc[players["player_id"].eq(1), ["sim", "min"]].set_index("sim")["min"]
    regulation = games.loc[games["ot"].eq(0), "sim"]
    assert games["blowout"].any()
    held = minutes.reindex(regulation)
    assert held.min() == pytest.approx(20.0, abs=1e-3)
    assert np.isclose(held, 20.0, atol=1e-3).all()


def test_rating_margin_moves_unanchored_games_and_yields_to_a_spread():
    rotation, away = _six_man_rotations()
    high, pace = _simulator(seed=7, home_court=0.0, rating_weight=0.5)
    low, _ = _simulator(seed=7, home_court=0.0, rating_weight=0.5)
    _, high_games = high.run(
        rotation, away, pace, n=200, before="2026-12-13", rating_margin=20.0
    )
    _, low_games = low.run(
        rotation, away, pace, n=200, before="2026-12-13", rating_margin=-20.0
    )
    gap = (high_games["home_pts"] - high_games["away_pts"]).mean() - (
        low_games["home_pts"] - low_games["away_pts"]
    ).mean()
    assert 8 < gap < 32

    lined, _ = _simulator(seed=7, home_court=0.0, rating_weight=0.5)
    _, line_games = lined.run(
        rotation,
        away,
        pace,
        n=200,
        before="2026-12-13",
        target_spread=-6.0,
        rating_margin=20.0,
    )
    assert (line_games["home_pts"] - line_games["away_pts"]).mean() == pytest.approx(
        6.0, abs=3.5
    )


def test_score_time_on_changes_games_and_keeps_points():
    rotation, away = _six_man_rotations()
    on, pace = _simulator(seed=9, score_time=True)
    again, _ = _simulator(seed=9, score_time=True)
    off, _ = _simulator(seed=9, score_time=False)
    first_players, first = on.run(rotation, away, pace, n=40, before="2026-12-13")
    second_players, second = again.run(rotation, away, pace, n=40, before="2026-12-13")
    _, baseline = off.run(rotation, away, pace, n=40, before="2026-12-13")

    pd.testing.assert_frame_equal(first, second)
    home_pts = first_players.loc[first_players["team"].eq("home")].groupby("sim")["pts"].sum()
    away_pts = first_players.loc[first_players["team"].eq("away")].groupby("sim")["pts"].sum()
    np.testing.assert_array_equal(home_pts.to_numpy(), first["home_pts"].to_numpy())
    np.testing.assert_array_equal(away_pts.to_numpy(), first["away_pts"].to_numpy())
    assert not first["home_pts"].equals(baseline["home_pts"])
    engine, _ = _simulator()
    assert engine.score_time is False
