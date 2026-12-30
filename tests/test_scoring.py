import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.scoring.scoring import (
    ZONE_SHOTS,
    Scoring,
    fit_defense_priors,
    pbp_defense_counts,
    pbp_scoring_counts,
)


def _box_row():
    return pd.DataFrame(
        {
            "game_id": ["g1"],
            "game_date": ["2026-12-01"],
            "player_id": [7],
            "min": [30.0],
            "fgm": [1.0],
            "fga": [2.0],
            "fg3_m": [0.0],
            "fg3_a": [1.0],
            "ftm": [1.0],
            "fta": [2.0],
            "tov": [1.0],
        }
    )


def test_box_mode_keeps_two_and_three_point_shots():
    rates = Scoring(_box_row()).player_rates(before="2026-12-13")

    mix = ["tov", "ft_trip", "fg2", "fg3"]
    assert abs(rates.loc[7, mix].sum() - 1) < 1e-6
    assert rates.loc[7, ["fg2_pct", "fg3_pct", "ft_pct"]].between(0, 1).all()


def test_event_counts_follow_cleaned_player_id_and_shot_zones():
    """Team rows keep the team in personId. events.parquet puts the actor in player_id."""
    events = pd.DataFrame(
        {
            "gameId": ["g1", "g1", "g1", "g1", "g1"],
            "personId": [1610612744, 7, 7, 7, 7],
            "player_id": [0, 7, 7, 7, 7],
            "actionType": ["Turnover", "Made Shot", "Missed Shot", "Free Throw", "Free Throw"],
            "subType": [
                "Out of Bounds",
                "Dunk",
                "Jump Shot",
                "Free Throw 1 of 2",
                "Free Throw Technical",
            ],
            "shotArea": [pd.NA, "Restricted Area", "left corner 3", pd.NA, pd.NA],
        }
    )

    counts = pbp_scoring_counts(events).set_index("player_id")

    assert list(counts.index) == [7]
    assert counts.loc[7, "rim"] == 1
    assert counts.loc[7, "rim_m"] == 1
    assert counts.loc[7, "corner3"] == 1
    assert counts.loc[7, "corner3_m"] == 0
    assert counts.loc[7, "ft_trip"] == 1
    assert counts.loc[7, "tov"] == 0


def test_from_logs_uses_built_s27_events():
    scoring = Scoring.from_logs("2026-27")
    rates = scoring.player_rates(before="2026-12-13")

    assert scoring.shots == ZONE_SHOTS
    mix = ["tov", "ft_trip", *ZONE_SHOTS]
    assert set(mix + [f"{shot}_pct" for shot in ZONE_SHOTS] + ["ft_pct", "trip3_rate", "and1_rate"]) <= set(
        rates.columns
    )
    assert (rates[mix].sum(axis=1) - 1).abs().max() < 1e-6
    assert rates[[f"{shot}_pct" for shot in ZONE_SHOTS] + ["ft_pct"]].apply(
        lambda col: col.between(0, 1).all()
    ).all()


def test_make_rate_draw_uses_prior_plus_decayed_attempts():
    """Beta is centered on the shrunk make rate, with n = prior + decayed attempts.

    Player 1's twos: 20 attempts (2 makes) then 4 attempts (4 makes). With
    half_life=1 the older game has weight 1/2, so decayed attempts are
    20/2 + 4 = 14, not the raw 24. Player 2 keeps the league rate away from
    that recent hot streak so the shrunk mean is not the raw or decayed rate.
    """
    scoring = Scoring(_decay_box(), half_life=1, team_shock_sd=0)
    before = "2026-12-13"
    mu = scoring.player_rates(before=before).loc[1, "fg2_pct"]
    posterior = scoring.rate_posterior([1], before=before)
    draws = _column(scoring, posterior, 1, "fg2_pct", 8_000, seed=11)

    n = scoring.priors["fg2_pct"] + 14
    expected_var = mu * (1 - mu) / (n + 1)
    raw_var = mu * (1 - mu) / (scoring.priors["fg2_pct"] + 24 + 1)
    sample_var = float(draws.var(ddof=1))

    assert abs(float(draws.mean()) - mu) < 0.02
    assert abs(sample_var - expected_var) / expected_var < 0.08
    assert abs(sample_var - expected_var) < abs(sample_var - raw_var)


def test_mix_draw_uses_dirichlet_with_decayed_plays():
    """Play mix is a Dirichlet whose sample size is the play-mix prior plus decayed plays."""
    scoring = Scoring(_mix_box(), half_life=1, priors={"play_mix": 20}, team_shock_sd=0)
    before = "2026-12-13"
    mu = scoring.player_rates(before=before).loc[1, "tov"]
    posterior = scoring.rate_posterior([1], before=before)
    rng = np.random.default_rng(11)
    shares = []
    for _ in range(4_000):
        draw = scoring.draw_rates(posterior, rng)[1]
        shares.append([draw[column] for column in scoring.mix])
    shares = np.asarray(shares)

    # Older game 100 plays at weight 1/2, newer game 20 plays at weight 1.
    n = scoring.priors["play_mix"] + 70
    expected_var = mu * (1 - mu) / (n + 1)
    raw_var = mu * (1 - mu) / (scoring.priors["play_mix"] + 120 + 1)
    sample_var = float(shares[:, scoring.mix.index("tov")].var(ddof=1))

    assert np.allclose(shares.sum(axis=1), 1)
    assert abs(sample_var - expected_var) / expected_var < 0.12
    assert abs(sample_var - expected_var) < abs(sample_var - raw_var)


def test_team_shooting_shock_correlates_teammate_field_goals():
    scoring = Scoring(_teammates(), team_shock_sd=0.4)
    before = "2026-12-13"
    posterior = scoring.rate_posterior([1, 2], before=before)
    rng = np.random.default_rng(11)
    fg, ft = [], []
    for _ in range(500):
        draw = scoring.draw_rates(posterior, rng)
        fg.append((draw[1]["fg2_pct"], draw[2]["fg2_pct"]))
        ft.append((draw[1]["ft_pct"], draw[2]["ft_pct"]))
    fg = np.asarray(fg)
    ft = np.asarray(ft)

    assert np.corrcoef(fg[:, 0], fg[:, 1])[0, 1] > 0.75
    assert abs(np.corrcoef(ft[:, 0], ft[:, 1])[0, 1]) < 0.25


def test_make_rates_are_independent_without_a_team_shock():
    scoring = Scoring(_teammates(), team_shock_sd=0)
    before = "2026-12-13"
    posterior = scoring.rate_posterior([1, 2], before=before)
    fg = np.column_stack(
        [
            _column(scoring, posterior, 1, "fg2_pct", 500, seed=11),
            _column(scoring, posterior, 2, "fg2_pct", 500, seed=11),
        ]
    )

    assert abs(np.corrcoef(fg[:, 0], fg[:, 1])[0, 1]) < 0.25


def test_unknown_player_draws_from_the_prior_around_the_league_rate():
    scoring = Scoring(_decay_box(), half_life=1, team_shock_sd=0)
    before = "2026-12-13"
    mu = scoring.league_rates(before)["fg2_pct"]
    posterior = scoring.rate_posterior([99], before=before)
    draws = _column(scoring, posterior, 99, "fg2_pct", 8_000, seed=3)

    n = scoring.priors["fg2_pct"]
    expected_var = mu * (1 - mu) / (n + 1)
    # Filling the missing player with someone else's attempts would tighten this.
    other_var = mu * (1 - mu) / (n + 14 + 1)
    sample_var = float(draws.var(ddof=1))

    assert abs(float(draws.mean()) - mu) < 0.02
    assert abs(sample_var - expected_var) / expected_var < 0.1
    assert abs(sample_var - expected_var) < abs(sample_var - other_var)


def test_box_constants_are_not_resampled():
    scoring = Scoring(_box_row(), team_shock_sd=0)
    before = "2026-12-13"
    point = scoring.for_rotation([7], before=before)[7]
    posterior = scoring.rate_posterior([7], before=before)
    rng = np.random.default_rng(5)
    drawn = [scoring.draw_rates(posterior, rng)[7] for _ in range(30)]

    assert [row["and1_rate"] for row in drawn] == [point["and1_rate"]] * 30
    assert [row["trip3_rate"] for row in drawn] == [point["trip3_rate"]] * 30
    assert set(drawn[0]) == set(point)


def test_negative_team_shock_sd_is_rejected():
    with pytest.raises(ValueError, match="team_shock_sd"):
        Scoring(_box_row(), team_shock_sd=-0.2)


def test_defense_counts_credit_each_shot_to_the_other_team():
    events = pd.DataFrame(
        {
            "gameId": ["g1"] * 4,
            "player_id": [7, 7, 8, 7],
            "team_id": [10, 10, 20, 10],
            "home_team_id": [10] * 4,
            "away_team_id": [20] * 4,
            "actionType": ["Made Shot", "Missed Shot", "Made Shot", "Turnover"],
            "subType": ["Dunk", "Layup", "Jump Shot", "Bad Pass"],
            "shotArea": ["Restricted Area", "Restricted Area", "center 3", pd.NA],
        }
    )

    counts = pbp_defense_counts(events).set_index("team_id")

    assert counts.loc[20, "rim"] == 2
    assert counts.loc[20, "rim_m"] == 1
    assert counts.loc[10, "above_break3"] == 1
    assert counts.loc[10, "above_break3_m"] == 1
    assert counts.loc[10, "rim"] == 0


def test_defense_counts_are_empty_without_team_columns():
    events = pd.DataFrame(
        {
            "gameId": ["g1"],
            "player_id": [7],
            "actionType": ["Made Shot"],
            "subType": ["Dunk"],
            "shotArea": ["Restricted Area"],
        }
    )

    assert pbp_defense_counts(events).empty


def test_soft_rim_defense_raises_make_rates_and_is_shrunk_to_the_league():
    scoring = Scoring(*_defense_feed(), priors={"rim_def": 100})

    shifts = scoring.defense(20, before="2026-12-13")
    league = 0.5  # 50 of 100 rim shots fall across both defenses
    raw_gap = np.log(0.7 / 0.3) - np.log(league / (1 - league))

    assert 0 < shifts["rim_pct"] < raw_gap
    # 50 attempts against a prior of 100: one third of the way to the raw rate.
    expected = (35 + 100 * league) / (50 + 100)
    assert shifts["rim_pct"] == pytest.approx(np.log(expected / (1 - expected)))
    assert scoring.defense(10, before="2026-12-13")["rim_pct"] < 0


def test_defense_only_uses_games_before_the_date():
    scoring = Scoring(*_defense_feed())

    assert scoring.defense(20, before="2026-11-01") == {}


def test_unknown_team_or_feed_without_teams_gets_no_defense():
    box, events = _defense_feed()
    no_teams = events.drop(columns=["team_id", "home_team_id", "away_team_id"])

    assert Scoring(box, events).defense(99, before="2026-12-13") == {}
    assert Scoring(box, no_teams).defense(20, before="2026-12-13") == {}
    assert Scoring(box, events).defense(None, before="2026-12-13") == {}


def test_draw_applies_the_defense_shift_on_the_logit_scale():
    scoring = Scoring(_teammates(), team_shock_sd=0)
    posterior = scoring.rate_posterior([1], before="2026-12-13")
    rng = np.random.default_rng(4)
    plain = np.array([scoring.draw_rates(posterior, rng)[1]["fg2_pct"] for _ in range(4000)])
    rng = np.random.default_rng(4)
    shifted = np.array(
        [
            scoring.draw_rates(posterior, rng, defense={"fg2_pct": 0.5})[1]["fg2_pct"]
            for _ in range(4000)
        ]
    )

    expected = 1 / (1 + np.exp(-(np.log(plain / (1 - plain)) + 0.5)))
    np.testing.assert_allclose(shifted, expected)


def test_fit_defense_priors_follows_the_spread_between_defenses():
    rng = np.random.default_rng(0)
    teams = np.repeat(np.arange(30), 40)
    true = np.where(np.arange(30) % 2 == 0, 0.58, 0.68)[teams]
    attempts = np.full(len(teams), 30)
    rows = pd.DataFrame(
        {
            "game_id": np.arange(len(teams)),
            "team_id": teams,
            **{f"{z}": 0 for z in ZONE_SHOTS},
            **{f"{z}_m": 0 for z in ZONE_SHOTS},
        }
    )
    rows["rim"] = attempts
    rows["rim_m"] = rng.binomial(attempts, true)
    rows["paint"] = attempts
    rows["paint_m"] = rng.binomial(attempts, 0.45)

    priors = fit_defense_priors(rows)

    # True SD 0.05 on a 0.63 rate: k = 0.63 * 0.37 / 0.05**2, about 93.
    assert 50 < priors["rim"] < 150
    assert priors["paint"] > 5 * priors["rim"]
    assert priors["mid"] == np.inf


def test_forced_three_is_always_a_three_point_attempt():
    scoring = Scoring(_teammates(), team_shock_sd=0)
    rates = scoring.for_rotation([1], before="2026-12-13")[1]
    rng = np.random.default_rng(2)

    plays = [scoring.simulate_play(rates, rng, three=True) for _ in range(300)]

    assert all(shot == "fg3" for _, shot, _ in plays)
    assert all(stats["fga"] == 1 and stats["fg3a"] == 1 for _, _, stats in plays)


def test_forced_three_follows_the_players_corner_and_above_break_split():
    scoring = Scoring(*_defense_feed())
    rates = {
        **{shot: 0.0 for shot in ZONE_SHOTS},
        "tov": 0.5,
        "ft_trip": 0.2,
        "corner3": 0.3,
        **{f"{shot}_pct": 0.4 for shot in ZONE_SHOTS},
        "ft_pct": 0.8,
        "trip3_rate": 0.0,
        "and1_rate": 0.0,
    }
    rng = np.random.default_rng(2)

    shots = {scoring.simulate_play(rates, rng, three=True)[1] for _ in range(200)}

    assert shots == {"corner3"}


def test_shifted_rates_move_twos_and_threes_on_the_logit_scale():
    scoring = Scoring(*_defense_feed())
    rates = {f"{shot}_pct": 0.5 for shot in ZONE_SHOTS} | {"ft_pct": 0.8, "tov": 0.1}

    shifted = scoring.shifted_rates(rates, shift2=np.log(3), shift3=-np.log(3))

    assert shifted["rim_pct"] == pytest.approx(0.75)
    assert shifted["mid_pct"] == pytest.approx(0.75)
    assert shifted["corner3_pct"] == pytest.approx(0.25)
    assert shifted["ft_pct"] == 0.8
    assert rates["rim_pct"] == 0.5


def test_one_of_one_counts_as_an_and_one_only_after_the_same_player_make():
    events = pd.DataFrame(
        {
            "gameId": ["g1"] * 6,
            "player_id": [7, 7, 7, 8, 7, 7],
            "period": [1, 1, 1, 1, 1, 1],
            "clock": [
                "PT10M00.00S",
                "PT10M00.00S",
                "PT10M00.00S",
                "PT09M00.00S",
                "PT09M00.00S",
                "PT08M00.00S",
            ],
            "actionType": [
                "Made Shot",
                "Foul",
                "Free Throw",
                "Made Shot",
                "Free Throw",
                "Free Throw",
            ],
            "subType": [
                "Layup",
                "Shooting",
                "Free Throw 1 of 1",
                "Jump Shot",
                "Free Throw 1 of 1",
                "Free Throw 1 of 1",
            ],
            "shotArea": ["Restricted Area", pd.NA, pd.NA, "center 3", pd.NA, pd.NA],
        }
    )

    counts = pbp_scoring_counts(events).set_index("player_id")

    assert counts.loc[7, "and1"] == 1
    assert counts.loc[7, "fgm"] == 1


def test_one_of_one_after_a_turnover_is_not_an_and_one():
    events = pd.DataFrame(
        {
            "gameId": ["g1", "g1"],
            "player_id": [8, 7],
            "period": [1, 1],
            "clock": ["PT10M00.00S", "PT09M58.00S"],
            "actionType": ["Turnover", "Free Throw"],
            "subType": ["Lost Ball", "Free Throw 1 of 1"],
            "shotArea": [pd.NA, pd.NA],
        }
    )

    counts = pbp_scoring_counts(events).set_index("player_id")

    assert counts.loc[7, "and1"] == 0


def test_opening_night_falls_back_to_last_season_rates():
    current_box = pd.DataFrame(
        [_line("g2", "2026-10-22", 7, fgm=8, fga=10, fg3_m=2, fg3_a=4, ftm=2, fta=2, tov=1)]
    )
    prior_box = pd.DataFrame(
        [_line("g1", "2026-04-01", 7, fgm=2, fga=10, fg3_m=0, fg3_a=4, ftm=1, fta=2, tov=3)]
    )
    current_events = _zone_events("g2", 7, made=8, attempts=10)
    prior_events = _zone_events("g1", 7, made=2, attempts=10, turnovers=3)
    scoring = Scoring(
        current_box,
        current_events,
        prior_box=prior_box,
        prior_pbp=prior_events,
    )

    opening = scoring.player_rates(before="2026-10-22")
    later = scoring.player_rates(before="2026-10-23")
    prior = Scoring(prior_box, prior_events).player_rates(before="2026-10-22")

    assert opening.loc[7, "rim_pct"] == pytest.approx(prior.loc[7, "rim_pct"])
    assert opening.loc[7, "tov"] == pytest.approx(prior.loc[7, "tov"])
    assert later.loc[7, "rim_pct"] != pytest.approx(opening.loc[7, "rim_pct"])
    assert scoring.defense_events is False


def test_free_throw_trip_scores_makes_and_ends_on_the_last_shot():
    scoring = Scoring(_teammates(), team_shock_sd=0)
    rng = np.random.default_rng(0)

    made = scoring.simulate_free_throws({"ft_pct": 1.0}, rng)
    missed = scoring.simulate_free_throws({"ft_pct": 0.0}, rng)

    assert made == ("ft_made", None, {"pts": 2, "fta": 2, "ftm": 2})
    assert missed == ("ft_missed", None, {"pts": 0, "fta": 2, "ftm": 0})


def _defense_feed():
    """Team 20 lets 35 of 50 rim shots fall; team 10 lets 15 of 50 fall."""
    box = pd.DataFrame(
        [
            _line("g1", "2026-12-01", 7, fgm=0, fga=0, fg3_m=0, fg3_a=0, ftm=0, fta=0, tov=0),
            _line("g1", "2026-12-01", 8, fgm=0, fga=0, fg3_m=0, fg3_a=0, ftm=0, fta=0, tov=0),
        ]
    )
    rows = []
    for shooter, team, made in ((7, 10, 35), (8, 20, 15)):
        for i in range(50):
            rows.append(
                {
                    "gameId": "g1",
                    "player_id": shooter,
                    "team_id": team,
                    "home_team_id": 10,
                    "away_team_id": 20,
                    "actionType": "Made Shot" if i < made else "Missed Shot",
                    "subType": "Layup",
                    "shotArea": "Restricted Area",
                }
            )
    return box, pd.DataFrame(rows)


def _column(scoring, posterior, player_id, column, n, seed):
    rng = np.random.default_rng(seed)
    return np.array(
        [scoring.draw_rates(posterior, rng)[player_id][column] for _ in range(n)]
    )


def _decay_box():
    """Player 1's recent twos are hot and thin. Player 2 anchors the league rate."""
    return pd.DataFrame(
        [
            _line("g1", "2026-12-01", 1, fgm=3, fga=22, fg3_m=1, fg3_a=2, ftm=2, fta=4, tov=1),
            _line("g2", "2026-12-08", 1, fgm=4, fga=6, fg3_m=0, fg3_a=2, ftm=2, fta=4, tov=1),
            _line("g1", "2026-12-01", 2, fgm=161, fga=202, fg3_m=1, fg3_a=2, ftm=8, fta=10, tov=2),
        ]
    )


def _mix_box():
    """100 plays then 20. No threes or free throws, so only turnover and two-point shares move."""
    return pd.DataFrame(
        [
            _line("g1", "2026-12-01", 1, fgm=30, fga=60, fg3_m=0, fg3_a=0, ftm=0, fta=0, tov=40),
            _line("g2", "2026-12-08", 1, fgm=5, fga=10, fg3_m=0, fg3_a=0, ftm=0, fta=0, tov=10),
        ]
    )


def _teammates():
    shared = dict(fgm=407, fga=820, fg3_m=7, fg3_a=20, ftm=300, fta=400, tov=5)
    return pd.DataFrame(
        [
            _line("g1", "2026-12-01", 1, **shared),
            _line("g1", "2026-12-01", 2, **shared),
        ]
    )


def _zone_events(game_id, player_id, made, attempts, turnovers=0):
    rows = []
    for i in range(attempts):
        rows.append(
            {
                "gameId": game_id,
                "player_id": player_id,
                "team_id": 10,
                "home_team_id": 10,
                "away_team_id": 20,
                "period": 1,
                "clock": "PT10M00.00S",
                "actionType": "Made Shot" if i < made else "Missed Shot",
                "subType": "Layup",
                "shotArea": "Restricted Area",
            }
        )
    for _ in range(turnovers):
        rows.append(
            {
                "gameId": game_id,
                "player_id": player_id,
                "team_id": 10,
                "home_team_id": 10,
                "away_team_id": 20,
                "period": 1,
                "clock": "PT09M00.00S",
                "actionType": "Turnover",
                "subType": "Lost Ball",
                "shotArea": pd.NA,
            }
        )
    return pd.DataFrame(rows)


def _line(game_id, game_date, player_id, **counts):
    return {
        "game_id": game_id,
        "game_date": game_date,
        "player_id": player_id,
        "min": 30.0,
        **counts,
    }
