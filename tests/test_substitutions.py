"""Stage 1 substitutions: five on the floor, 240 minutes, flag-off unchanged."""

import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.simulations.simulation import SimulateGame
from test_simulation import _seven_man_rotations, _simulator, _six_man_rotations


HOME_IDS = [1, 2, 3, 4, 5, 6]
AWAY_IDS = [7, 8, 9, 10, 11, 12]


def _stint_row(game_id, period, start, seconds, home, away, home_team=10, away_team=20):
    row = {
        "stint_id": 0,
        "gameId": game_id,
        "period": period,
        "home_team_id": home_team,
        "away_team_id": away_team,
        "start": start,
        "seconds": seconds,
        "start_margin_home": 0,
    }
    for index, player_id in enumerate(home, start=1):
        row[f"home_{index}_id"] = player_id
    for index, player_id in enumerate(away, start=1):
        row[f"away_{index}_id"] = player_id
    return row


def _toy_stints():
    """Two prior games: starters play the first half, bench the second."""
    rows = []
    for game_id, date_shift in (("g_old", 0), ("g_new", 1)):
        home_open = HOME_IDS[:5]
        home_close = HOME_IDS[1:]
        away_open = AWAY_IDS[:5]
        away_close = AWAY_IDS[1:]
        rows.append(_stint_row(game_id, 1, 0.0, 1440.0, home_open, away_open))
        rows.append(_stint_row(game_id, 3, 1440.0, 1440.0, home_close, away_close))
    stints = pd.DataFrame(rows)
    stints["game_date"] = stints["gameId"].map({"g_old": "2026-11-01", "g_new": "2026-12-01"})
    return stints


def _sub_simulator(**options):
    options = {
        "substitutions": True,
        "stints": _toy_stints(),
        "blowout_rate": 0.0,
        "home_court": 0.0,
        "margin_reversion": 0.0,
        "total_reversion": 0.0,
        **options,
    }
    return _simulator(**options)


def test_substitutions_default_off_and_flag_off_matches_current_engine():
    rotation, away = _six_man_rotations()
    baseline, pace = _simulator(seed=7)
    flagged, _ = _simulator(seed=7, substitutions=False)
    assert baseline.substitutions is False
    first_players, first_games = baseline.run(
        rotation, away, pace, n=20, before="2026-12-13"
    )
    second_players, second_games = flagged.run(
        rotation, away, pace, n=20, before="2026-12-13"
    )
    pd.testing.assert_frame_equal(first_players, second_players)
    pd.testing.assert_frame_equal(first_games, second_games)


def test_substitutions_keep_five_on_the_floor_and_240_minutes():
    rotation, away = _six_man_rotations()
    simulator, pace = _sub_simulator(
        seed=3, margin_reversion=0.006, total_reversion=0.003, blowout_rate=0.2
    )
    players, games = simulator.run(rotation, away, pace, n=15, before="2026-12-13")

    minute_totals = players.groupby(["sim", "team"])["min"].sum()
    expected = 240 * (48 + 5 * games.set_index("sim")["ot"]) / 48
    np.testing.assert_allclose(minute_totals.xs("home", level="team"), expected)
    np.testing.assert_allclose(minute_totals.xs("away", level="team"), expected)
    assert (players["min"] <= 48 + 5 * players.merge(games[["sim", "ot"]], on="sim")["ot"] + 1e-6).all()
    assert simulator.last_lineup_ok
    assert len(simulator.last_pair_minutes) == 15 * 2
    regulation = games.loc[games["ot"].eq(0), "sim"]
    pair_totals = []
    for item in simulator.last_pair_minutes:
        if item["sim"] not in set(regulation):
            continue
        pair_totals.append(sum(item["pairs"].values()))
    if pair_totals:
        np.testing.assert_allclose(pair_totals, 480.0, atol=1.0)


def test_only_players_on_the_floor_record_counting_stats():
    rotation, away = _six_man_rotations()
    simulator, pace = _sub_simulator(seed=5)

    def sit_starters(side, player_ids, projected, rng):
        minutes = np.zeros(len(player_ids))
        minutes[-1] = 40.0
        minutes[:4] = 50.0
        return minutes

    players, _ = simulator.run(
        rotation,
        away,
        pace,
        n=8,
        before="2026-12-13",
        sample_minutes=sit_starters,
    )
    idle = players[players["min"].eq(0)]
    assert not idle.empty
    assert not idle[["pts", "fga", "fta", "tov", "ast", "oreb", "dreb"]].to_numpy().any()


def test_realized_minutes_stay_close_to_the_draw_and_report_the_gap():
    rotation, away = _seven_man_rotations()
    simulator, pace = _sub_simulator(seed=9)

    def fixed(side, player_ids, projected, rng):
        return projected

    players, games = simulator.run(
        rotation, away, pace, n=12, before="2026-12-13", sample_minutes=fixed
    )
    regulation = players.merge(games[["sim", "ot"]], on="sim").query("ot == 0")
    assert "min_drawn" in regulation.columns
    gap = (regulation["min"] - regulation["min_drawn"]).abs()
    assert gap.mean() < 1.5
    assert simulator.minute_gap_report()["mae"].max() < 2.5


def test_draws_that_miss_240_are_rescaled_before_lineups():
    from game_simulation_engine.minutes.substitutions import reconcile_draw

    drawn = np.array([40.0, 40.0, 40.0, 40.0, 40.0, 20.0])
    scaled, note = reconcile_draw(drawn)
    assert scaled.sum() == pytest.approx(240.0)
    assert note == "rescaled"

    already = np.array([40.0, 40.0, 40.0, 40.0, 40.0, 40.0])
    kept, note = reconcile_draw(already)
    np.testing.assert_allclose(kept, already)
    assert note == "already_240"


def test_overtime_stints_do_not_stall_the_rotation_profile():
    from game_simulation_engine.minutes.substitutions import team_on_floor_profile

    stints = _toy_stints()
    overtime = pd.DataFrame(
        [
            _stint_row("g_old", 5, 2880.0, 180.0, HOME_IDS[:5], AWAY_IDS[:5]),
            _stint_row("g_new", 5, 2880.0, 240.0, HOME_IDS[1:], AWAY_IDS[1:]),
        ]
    )
    overtime["game_date"] = overtime["gameId"].map(
        {"g_old": "2026-11-01", "g_new": "2026-12-01"}
    )
    profile = team_on_floor_profile(
        pd.concat([stints, overtime], ignore_index=True),
        team_id=10,
        before="2026-12-13",
    )
    assert profile["n_games"] == 2
    assert profile["players"][HOME_IDS[0]][0] > 0


def test_rotation_uses_only_games_before_the_simulated_date():
    from game_simulation_engine.minutes.substitutions import team_on_floor_profile

    stints = _toy_stints()
    early = team_on_floor_profile(stints, team_id=10, before="2026-11-15")
    late = team_on_floor_profile(stints, team_id=10, before="2026-12-13")
    assert early["n_games"] == 1
    assert late["n_games"] == 2
    future = stints.copy()
    future.loc[future["gameId"].eq("g_new"), "game_date"] = "2026-12-20"
    leaked = team_on_floor_profile(future, team_id=10, before="2026-12-13")
    assert leaked["n_games"] == 1


def test_lineup_suspect_and_named_missing_games_are_left_out():
    from game_simulation_engine.minutes.substitutions import usable_game_ids

    player_game = pd.DataFrame(
        {
            "gameId": ["0022000485", "0022600142", "0022600999", "0022500001"],
            "lineup_suspect": [False, True, False, False],
            "has_pbp": [False, True, True, True],
        }
    )
    kept = usable_game_ids(player_game)
    assert kept == {"0022600999", "0022500001"}


def test_a_game_with_any_lineup_suspect_row_is_left_out():
    from game_simulation_engine.minutes.substitutions import usable_game_ids

    player_game = pd.DataFrame(
        {
            "gameId": ["0022600142", "0022600142", "0022600999"],
            "lineup_suspect": [True, False, False],
            "has_pbp": [True, True, True],
        }
    )
    kept = usable_game_ids(player_game)
    assert kept == {"0022600999"}


def test_market_anchor_still_moves_margin_with_substitutions_on():
    rotation, away = _six_man_rotations()
    simulator, pace = _sub_simulator(seed=7, market_pilot_n=40, market_max_iter=8)
    _, games = simulator.run(
        rotation,
        away,
        pace,
        n=80,
        before="2026-12-13",
        target_spread=-6.0,
        target_total=220.0,
    )
    margin = (games["home_pts"] - games["away_pts"]).mean()
    total = (games["home_pts"] + games["away_pts"]).mean()
    assert margin == pytest.approx(6.0, abs=3.5)
    assert total == pytest.approx(220.0, abs=8.0)


def test_a_possession_does_not_rewrite_the_five():
    """Stints last longer than one possession, and star pairs stay together."""
    from game_simulation_engine.minutes.substitutions import FloorState

    ids = [1, 2, 3, 4, 5, 6, 7]
    starters = [True, True, True, True, True, False, False]
    target = np.array([40.0, 38.0, 36.0, 34.0, 32.0, 30.0, 30.0])
    floor = FloorState(ids, starters, target)
    opening = list(floor.on_floor)
    elapsed = 0.0
    changes = 0
    while elapsed < 48 * 60 - 1e-9:
        floor.credit(15.0)
        elapsed += 15.0
        if floor.maybe_substitute(elapsed, 48 * 60 - elapsed):
            changes += 1
            assert len(floor.on_floor) == 5
            assert len(set(floor.on_floor)) == 5
    floor.close_to_target(48 * 60)
    assert changes <= 40
    assert len(floor.on_floor) == 5
    # Two 38-40 minute players must share most of a 48-minute game.
    pair = floor.pair_minutes.get((1, 2), 0.0)
    assert pair >= 30.0
    gap = np.abs(floor.realized - target)
    assert gap.mean() < 2.0
    assert opening


def test_high_minute_teammates_share_floor_time_in_simulation():
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0, 38.0, 36.0, 34.0, 32.0, 30.0, 30.0],
            "starter": [True, True, True, True, True, False, False],
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )
    away = rotation.set_axis(pd.Index(range(11, 18), name="player_id"))
    stints = _toy_stints()
    # Keep both featured players in the closing five so the profile does not
    # sit one star while the other stays on.
    close = [1, 2, 3, 4, 6]
    for index, player_id in enumerate(close, start=1):
        stints.loc[stints["start"].ge(1440.0), f"home_{index}_id"] = player_id
    simulator, pace = _sub_simulator(seed=11, stints=stints)

    def fixed(side, player_ids, projected, rng):
        return projected

    players, _ = simulator.run(
        rotation, away, pace, n=8, before="2026-12-13", sample_minutes=fixed
    )
    home_shares = [
        item["pairs"].get((1, 2), 0.0)
        for item in simulator.last_pair_minutes
        if item["team"] == "home"
    ]
    home = players.loc[players["team"].eq("home")]
    mean_min = home.groupby("player_id")["min"].mean()
    together = min(float(mean_min.loc[1]), float(mean_min.loc[2]))
    apart = max(0.0, float(mean_min.loc[1]) + float(mean_min.loc[2]) - 48.0)
    assert home_shares
    # Sitting at different times lands on `apart`. The rewrite regression is
    # the possession-level stint test; this checks the pair still clears that
    # minute-sum floor once the five is held for a real stint.
    assert float(np.mean(home_shares)) + 1e-6 >= apart


def test_substitutions_on_still_runs_score_time_and_end_game():
    rotation, away = _six_man_rotations()
    simulator, pace = _sub_simulator(seed=4, score_time=True)
    players, games = simulator.run(rotation, away, pace, n=12, before="2026-12-13")
    assert len(games) == 12
    totals = players.groupby(["sim", "team"])["min"].sum()
    expected = 240 * (48 + 5 * games.set_index("sim")["ot"]) / 48
    np.testing.assert_allclose(totals.xs("home", level="team"), expected)
