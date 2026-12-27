import numpy as np
import pandas as pd
from game_simulation_engine.assists.assists import Assists
from game_simulation_engine.end_game.end_game import (
    END_EDGES,
    MAX_MARGIN,
    SHOT_CLOCK,
    EndGamePolicy,
)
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
    possessions.prior_games = 0
    possessions.drift_games = 0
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
    # Each period's last two minutes run on a clock, so one team can get
    # the last possession of that period.
    gap = (games["home_poss"] - games["away_poss"]).abs()
    assert gap.le(1 + games["ot"]).all()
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


def test_overtime_minutes_go_to_the_top_five_not_the_whole_rotation():
    simulator, pace = _simulator()
    rotation = pd.DataFrame(
        {
            "proj_min": [44.0] * 5 + [20.0],
            "starter": [True] * 5 + [False],
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )
    away = rotation.set_axis(pd.Index(range(7, 13), name="player_id"))

    def fixed(side, player_ids, projected, rng):
        return projected

    players, games = simulator.run(
        rotation, away, pace, n=400, before="2026-12-13", sample_minutes=fixed
    )

    ot_sims = games.loc[games["ot"].gt(0), ["sim", "ot"]]
    assert not ot_sims.empty
    home = players[players["team"].eq("home")].merge(ot_sims, on="sim")
    bench = home[home["player_id"].eq(6)]
    starters = home[home["player_id"].ne(6)]
    np.testing.assert_allclose(bench["min"], 20.0, atol=0.01)
    np.testing.assert_allclose(starters["min"], 44.0 + 5 * starters["ot"], atol=0.01)
    totals = home.groupby("sim")["min"].sum()
    np.testing.assert_allclose(totals, 240 + 25 * ot_sims.set_index("sim")["ot"])


def test_both_teams_share_one_blowout_draw_that_moves_starter_minutes():
    simulator, pace = _simulator(blowout_rate=0.5, blowout_cut=4.0, blowout_lead=20)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 5 + [20.0, 20.0],
            "starter": [True] * 5 + [False] * 2,
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )
    away = rotation.set_axis(pd.Index(range(11, 18), name="player_id"))

    players, games = simulator.run(rotation, away, pace, n=400, before="2026-12-13")

    regulation = players.merge(
        games[["sim", "ot", "home_pts", "away_pts"]], on="sim"
    ).query("ot == 0")
    first = regulation[regulation["player_id"].isin([1, 11])]
    by_sim = first.pivot(index="sim", columns="team", values="min")
    scores = games.set_index("sim").loc[by_sim.index]
    margin = (scores["home_pts"] - scores["away_pts"]).abs()
    np.testing.assert_allclose(by_sim["home"], by_sim["away"])
    # Centered on this matchup's reported trigger rate, so starters average the projection.
    assert abs(simulator._center_rate - games["blowout"].mean()) < 0.05
    assert abs(by_sim["home"].mean() - 40.0) < 0.2
    blowouts = by_sim["home"] < 40.0
    close = by_sim["home"] > 40.0
    assert blowouts.any() and close.any()
    np.testing.assert_allclose(
        by_sim.loc[close, "home"].mean() - by_sim.loc[blowouts, "home"].mean(),
        4.0,
        atol=0.05,
    )
    # Blowout minutes follow the simulated score, not a pre-tip coin flip.
    assert margin[blowouts].mean() > margin[~blowouts].mean() + 5
    bench = regulation[regulation["player_id"].eq(6)]
    bench_by_sim = bench.groupby("sim")["min"].first()
    assert bench_by_sim.min() < 20.0 < bench_by_sim.max()


def test_blowout_minutes_stay_off_when_the_lead_threshold_cannot_be_reached():
    simulator, pace = _simulator(
        blowout_rate=0.5, blowout_cut=4.0, blowout_lead=200
    )
    rotation, away = _seven_man_rotations()

    players, games = simulator.run(rotation, away, pace, n=80, before="2026-12-13")

    regulation = players.merge(games[["sim", "ot"]], on="sim").query("ot == 0")
    starters = regulation[regulation["player_id"].isin([1, 11])]
    # No game can trigger, so the realized rate is 0 and minutes stay on the projection.
    assert starters["min"].round(6).eq(40.0).all()
    assert games["blowout"].eq(False).all()


def test_blowout_window_is_the_last_six_minutes_of_regulation():
    simulator, pace = _simulator(blowout_lead=200)
    rotation, away = _seven_man_rotations()
    first_late: list[int] = []
    original = simulator._maybe_blowout

    def spy(home, away, blowout, late_enough):
        if late_enough and not first_late:
            first_late.append(home.poss + away.poss)
        return original(home, away, blowout, late_enough)

    simulator._maybe_blowout = spy
    simulator.run(rotation, away, pace, n=1, before="2026-12-13")

    # Pace 100 with a 2-minute end-game clock: 192 paced possessions over 46
    # minutes. Six minutes left is 42/46 of that stretch, about 175 possessions.
    # The old 0.875 share of paced play opened near 168, with 7.75 minutes left.
    assert first_late
    assert 174 <= first_late[0] <= 178


def test_default_margin_reversion_is_about_six_thousandths():
    simulator, _ = _simulator()
    assert simulator.margin_reversion == 0.006


def test_reversion_pulls_toward_the_matchup_mean_and_keeps_that_mean():
    home, away = _six_man_rotations()
    independent, pace = _simulator(
        margin_reversion=0.0,
        total_reversion=0.0,
        home_court=1.4,
        seed=3,
        box=_unequal_box(),
    )
    coupled, _ = _simulator(
        margin_reversion=0.003,
        total_reversion=0.0,
        home_court=1.4,
        seed=3,
        box=_unequal_box(),
    )

    _, wide = independent.run(home, away, pace, n=800, before="2026-12-13")
    seen = []
    original = coupled._apply_game_scoring

    def spy(home_team, away_team):
        original(home_team, away_team)
        if coupled.margin_reversion > 0:
            seen.append(coupled._expected_margin)

    coupled._apply_game_scoring = spy
    _, tight = coupled.run(home, away, pace, n=800, before="2026-12-13")

    wide_margin = wide["home_pts"] - wide["away_pts"]
    tight_margin = tight["home_pts"] - tight["away_pts"]
    # One matchup mean for every reported game. A play-point target would
    # move whenever the drawn rates move.
    assert len(set(np.round(seen, 6))) == 1
    assert abs(coupled._expected_margin - wide_margin.mean()) < 1.5
    assert abs(tight_margin.mean() - wide_margin.mean()) < 1.5
    assert tight_margin.std() < wide_margin.std() - 0.3


def test_margin_reversion_tightens_margins_and_leaves_mean_total_alone():
    rotation, away = _six_man_rotations()
    independent, pace = _simulator(margin_reversion=0.0, home_court=0.0, seed=3)
    coupled, _ = _simulator(home_court=0.0, seed=3)

    _, wide = independent.run(rotation, away, pace, n=800, before="2026-12-13")
    _, tight = coupled.run(rotation, away, pace, n=800, before="2026-12-13")

    wide_margin = wide["home_pts"] - wide["away_pts"]
    tight_margin = tight["home_pts"] - tight["away_pts"]
    wide_total = wide["home_pts"] + wide["away_pts"]
    tight_total = tight["home_pts"] + tight["away_pts"]
    assert tight_margin.std() < wide_margin.std() - 0.5
    assert abs(tight_total.mean() - wide_total.mean()) < 3.0


def test_home_court_raises_the_home_margin_by_about_the_configured_points():
    rotation, away = _six_man_rotations()
    neutral, pace = _simulator(home_court=0.0, margin_reversion=0.0, seed=5)
    home_edge, _ = _simulator(home_court=1.4, margin_reversion=0.0, seed=5)

    _, even = neutral.run(rotation, away, pace, n=2000, before="2026-12-13")
    _, tilted = home_edge.run(rotation, away, pace, n=2000, before="2026-12-13")

    even_margin = (even["home_pts"] - even["away_pts"]).mean()
    tilted_margin = (tilted["home_pts"] - tilted["away_pts"]).mean()
    even_total = (even["home_pts"] + even["away_pts"]).mean()
    tilted_total = (tilted["home_pts"] + tilted["away_pts"]).mean()
    assert 0.6 < tilted_margin - even_margin < 2.4
    assert abs(tilted_total - even_total) < 2.0


def test_overtime_possessions_pick_up_pace_noise():
    quiet, pace = _simulator(end_game=None, pace_sd=0.0, seed=9)
    noisy, _ = _simulator(end_game=None, pace_sd=6.0, seed=9)
    rotation, away = _six_man_rotations()

    _, still = quiet.run(rotation, away, pace, n=800, before="2026-12-13")
    _, varied = noisy.run(rotation, away, pace, n=800, before="2026-12-13")

    still_ot = still[still["ot"].eq(1)]
    varied_ot = varied[varied["ot"].eq(1)]
    assert not still_ot.empty and not varied_ot.empty
    still_extra = still_ot["home_poss"] - still_ot["home_reg_poss"]
    varied_extra = varied_ot["home_poss"] - varied_ot["home_reg_poss"]
    assert still_extra.nunique() == 1
    assert varied_extra.nunique() > 1


def test_each_offense_shoots_against_the_other_teams_defense(monkeypatch):
    simulator, pace = _simulator()
    asked = []

    def defense(team_id, before=None):
        asked.append((team_id, before))
        return {"fg2_pct": float(team_id)}

    seen = []
    original = simulator.scoring.draw_rates

    def spy(posterior, rng, team_shock_sd=None, defense=None):
        seen.append((posterior.player_ids[0], defense))
        return original(posterior, rng, team_shock_sd=team_shock_sd)

    monkeypatch.setattr(simulator.scoring, "defense", defense)
    monkeypatch.setattr(simulator.scoring, "draw_rates", spy)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 5 + [40.0],
            "starter": [True] * 5 + [False],
            "team_id": [10] * 6,
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )
    away = rotation.set_axis(pd.Index(range(7, 13), name="player_id")).assign(team_id=20)

    simulator.run(rotation, away, pace, n=2, before="2026-12-13")

    assert sorted(asked) == [(10, "2026-12-13"), (20, "2026-12-13")]
    assert (1, {"fg2_pct": 20.0}) in seen
    assert (7, {"fg2_pct": 10.0}) in seen


def test_without_end_game_each_team_gets_exactly_the_pace_in_regulation():
    simulator, pace = _simulator(end_game=None)
    rotation, away = _six_man_rotations()

    _, games = simulator.run(rotation, away, pace, n=30, before="2026-12-13")

    regulation = games[games["ot"].eq(0)]
    assert not regulation.empty
    assert regulation["home_poss"].eq(100).all()
    assert regulation["away_poss"].eq(100).all()


def test_late_fouling_turns_the_final_two_minutes_into_free_throw_trips():
    simulator, pace = _simulator(end_game=_policy(p_foul=1.0, foul_seconds=2.0))
    rotation, away = _six_man_rotations()

    players, games = simulator.run(rotation, away, pace, n=20, before="2026-12-13")

    regulation = games.loc[games["ot"].eq(0), "sim"]
    fta = players[players["sim"].isin(regulation)].groupby(["sim", "team"])["fta"].sum()
    # 120 seconds of 2-second trips is 30 two-shot trips per team.
    assert (fta >= 60).all()


def test_end_game_policy_plays_the_last_two_minutes_on_a_clock():
    simulator, pace = _simulator(end_game=_policy(seconds=30.0))
    rotation, away = _six_man_rotations()

    _, games = simulator.run(rotation, away, pace, n=30, before="2026-12-13")

    regulation = games[games["ot"].eq(0)]
    # 96 possessions each before the last two minutes, then four 30-second ones.
    assert (regulation["home_poss"] + regulation["away_poss"]).eq(196).all()


def test_with_the_shot_clock_off_the_offense_can_run_out_the_period():
    simulator, pace = _simulator(end_game=_policy(seconds=10.0, p_last=1.0))
    rotation, away = _six_man_rotations()

    _, games = simulator.run(rotation, away, pace, n=30, before="2026-12-13")

    regulation = games[games["ot"].eq(0)]
    # Ten 10-second possessions reach 20 seconds left; the next one holds to 0.
    assert (regulation["home_poss"] + regulation["away_poss"]).eq(203).all()


def test_each_simulated_game_draws_scoring_rates(monkeypatch):
    simulator, pace = _simulator()
    draws = {"n": 0}
    original = simulator.scoring.draw_rates

    def spy(posterior, rng, team_shock_sd=None, defense=None):
        draws["n"] += 1
        return original(posterior, rng, team_shock_sd=team_shock_sd)

    monkeypatch.setattr(simulator.scoring, "draw_rates", spy)
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 5 + [20.0],
            "starter": [True] * 5 + [False],
        },
        index=pd.Index(range(1, 7), name="player_id"),
    )
    away = rotation.set_axis(pd.Index(range(7, 13), name="player_id"))

    def fixed(side, player_ids, projected, rng):
        return projected

    simulator.run(
        rotation, away, pace, n=3, before="2026-12-13", sample_minutes=fixed
    )
    # Calibration plays the matchup once with reversion off, then the
    # reported n games draw rates again.
    assert draws["n"] == 12


def test_market_targets_none_match_the_unanchored_run_for_the_same_seed():
    home, away = _six_man_rotations()
    baseline, pace = _simulator(seed=21)
    anchored, _ = _simulator(seed=21)

    base_players, base_games = baseline.run(
        home, away, pace, n=40, before="2026-12-13"
    )
    none_players, none_games = anchored.run(
        home,
        away,
        pace,
        n=40,
        before="2026-12-13",
        target_spread=None,
        target_total=None,
    )

    pd.testing.assert_frame_equal(base_players, none_players)
    pd.testing.assert_frame_equal(base_games, none_games)


def test_target_spread_moves_the_average_margin_to_the_home_line():
    home, away = _six_man_rotations()
    for line, expected_margin in ((-1.5, 1.5), (-10.5, 10.5), (10.5, -10.5)):
        simulator, pace = _simulator(
            seed=8, market_pilot_n=400, market_max_iter=10
        )
        _, games = simulator.run(
            home,
            away,
            pace,
            n=1600,
            before="2026-12-13",
            target_spread=line,
        )
        margin = games["home_pts"] - games["away_pts"]
        assert abs(margin.mean() - expected_margin) < 1.25
        outcome = TeamOutcome(
            pd.DataFrame(
                {
                    "sim": games["sim"],
                    "team": "home",
                    "player_id": 1,
                    "min": 40,
                    "pts": games["home_pts"],
                    "reb": 0,
                    "ast": 0,
                }
            ),
            games,
        )
        cover = outcome.spread(line)
        # Home is favored when the home line is negative. Covering that
        # number is margin + line > 0, the same convention as spread().
        assert abs(cover["home"] - cover["away"]) < 0.12


def test_target_total_hits_the_market_total_without_moving_the_margin():
    home, away = _six_man_rotations()
    plain, pace = _simulator(seed=4, market_pilot_n=400)
    anchored, _ = _simulator(seed=4, market_pilot_n=400, market_max_iter=10)

    _, raw = plain.run(home, away, pace, n=1600, before="2026-12-13")
    raw_margin = (raw["home_pts"] - raw["away_pts"]).mean()
    raw_total = (raw["home_pts"] + raw["away_pts"]).mean()
    target_total = raw_total + 8.0

    _, games = anchored.run(
        home,
        away,
        pace,
        n=1600,
        before="2026-12-13",
        target_total=target_total,
    )
    margin = (games["home_pts"] - games["away_pts"]).mean()
    total = (games["home_pts"] + games["away_pts"]).mean()
    assert abs(total - target_total) < 2.0
    assert abs(margin - raw_margin) < 1.25


def test_spread_and_total_targets_can_be_hit_together():
    home, away = _six_man_rotations()
    simulator, pace = _simulator(
        seed=12, market_pilot_n=400, market_max_iter=10
    )
    _, games = simulator.run(
        home,
        away,
        pace,
        n=1600,
        before="2026-12-13",
        target_spread=-8.5,
        target_total=220.0,
    )
    margin = (games["home_pts"] - games["away_pts"]).mean()
    total = (games["home_pts"] + games["away_pts"]).mean()
    assert abs(margin - 8.5) < 1.25
    assert abs(total - 220.0) < 1.5


def _simulator(**options):
    box = options.pop("box", None)
    if box is None:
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
        box[["game_id", "game_date", "team_id", "player_id", "min", "fgm", "ast"]],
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
    distribution = MinutesDistribution.from_predictions(
        pd.DataFrame(
            {
                "starting": [1, 0],
                "pred": [40.0, 20.0],
                "min": [40.0, 20.0],
                "game_date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
            }
        ),
        min_pool_size=1,
    )
    options = {"pace_sd": 0, "seed": 11, **options}
    simulator = SimulateGame(
        usage, scoring, assists, rebounds, distribution, **options
    )
    return simulator, 100.0


def _unequal_box():
    box = _box()
    home = box["team_id"].eq(10)
    box.loc[home, ["fgm", "fg3_m", "ftm"]] = [8.0, 3.0, 2.0]
    box.loc[~home, ["fgm", "fg3_m", "ftm"]] = [3.0, 1.0, 1.0]
    return box


def _six_man_rotations():
    rotation = pd.DataFrame(
        {"proj_min": [40.0] * 6, "starter": [True] * 5 + [False]},
        index=pd.Index(range(1, 7), name="player_id"),
    )
    return rotation, rotation.set_axis(pd.Index(range(7, 13), name="player_id"))


def _seven_man_rotations():
    rotation = pd.DataFrame(
        {
            "proj_min": [40.0] * 5 + [20.0, 20.0],
            "starter": [True] * 5 + [False] * 2,
        },
        index=pd.Index(range(1, 8), name="player_id"),
    )
    return rotation, rotation.set_axis(pd.Index(range(11, 18), name="player_id"))


def _policy(p_foul=0.0, p_three=0.4, seconds=15.0, foul_seconds=2.0, p_last=0.0):
    edges = list(zip(END_EDGES[:-1], END_EDGES[1:]))
    table = pd.DataFrame(
        [
            {
                "margin": margin,
                "low": low,
                "high": high,
                "p_foul": p_foul,
                "p_three": p_three,
                "seconds": seconds,
                "p_last": p_last if high <= SHOT_CLOCK else 0.0,
                "foul_seconds": foul_seconds,
                "n": 100,
                "n_shots": 100,
                "shift2": 0.0,
                "shift3": 0.0,
            }
            for margin in range(-MAX_MARGIN - 1, MAX_MARGIN + 2)
            for low, high in edges
        ]
    )
    return EndGamePolicy(table)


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
