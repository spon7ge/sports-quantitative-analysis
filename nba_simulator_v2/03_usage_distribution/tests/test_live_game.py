"""Joint live-game path: clock, box score, blowout minutes, overtime."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.live_config import DRAW_COLUMNS, HOME_TEAM_ID, LiveSimConfig
from src.live_game import game_totals, simulate_fixture_game, simulate_live_game

DRAW_COLUMNS_EXPECTED = [
    "game_id",
    "draw_id",
    "player_id",
    "team_id",
    "PTS",
    "FGM",
    "FGA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
    "MIN",
]


def _rosters() -> dict:
    return {
        "home_roster": list(range(101, 109)),
        "away_roster": list(range(201, 209)),
        "home_starters": list(range(101, 106)),
        "away_starters": list(range(201, 206)),
    }


def _run(n_draws: int, seed: int, *, script: str | None = None, config=None, tempos=None):
    rosters = _rosters()
    if tempos is None:
        tempos = np.ones(n_draws)
    rng = np.random.default_rng(seed)
    return simulate_live_game(
        game_id="g1",
        n_draws=n_draws,
        seed=seed,
        tempos=tempos,
        home_shocks=rng.normal(size=n_draws),
        away_shocks=rng.normal(size=n_draws),
        mean_margin_home=0.0,
        mean_total=210.0,
        config=config,
        chance_script=script,
        echo=False,
        **rosters,
    )


def test_draw_columns_are_exact_and_cover_every_roster_player():
    frame = _run(4, 1, script="turnover", config=LiveSimConfig(include_overtime=False, foul_per_chance=0.0))
    assert list(frame.columns) == DRAW_COLUMNS_EXPECTED
    assert list(DRAW_COLUMNS) == DRAW_COLUMNS_EXPECTED
    assert len(frame) == 4 * 16
    assert set(frame["team_id"]) == {HOME_TEAM_ID, 2}
    assert frame.groupby("draw_id").size().eq(16).all()


def test_every_stat_is_nonnegative_and_minutes_respect_the_cap():
    frame = simulate_fixture_game(30, 11)
    stat_cols = ["PTS", "FGM", "FGA", "3PM", "3PA", "FTM", "FTA", "REB", "AST", "TOV", "STL", "BLK", "PF", "MIN"]
    assert (frame[stat_cols] >= 0).all().all()
    cap = 48 + 5 * LiveSimConfig().max_overtimes
    assert frame["MIN"].max() <= cap
    twos = frame["FGM"] - frame["3PM"]
    assert np.array_equal(frame["PTS"], 2 * twos + 3 * frame["3PM"] + frame["FTM"])
    assert (frame["FGM"] >= frame["3PM"]).all()
    assert (frame["FGA"] >= frame["FGM"]).all()
    assert (frame["3PA"] >= frame["3PM"]).all()
    assert (frame["FTA"] >= frame["FTM"]).all()


def test_regulation_clock_ends_at_2880_seconds_and_no_chance_starts_at_zero():
    cfg = LiveSimConfig(include_overtime=False, foul_per_chance=0.0)
    frame = _run(6, 3, script="turnover", config=cfg)
    sums = frame.groupby(["draw_id", "team_id"])["MIN"].sum()
    # Five players share every second, so the roster sums to 5 * 48 minutes.
    assert np.allclose(sums.to_numpy(), 240.0)
    assert np.allclose(sums.to_numpy() / 5.0 * 60.0, 2880.0)
    assert frame.attrs["regulation_seconds"] == 2880
    assert frame.attrs["min_chance_start_clock_cs"] > 0

    noisy = _run(4, 9, config=cfg)
    noisy_sums = noisy.groupby(["draw_id", "team_id"])["MIN"].sum()
    assert np.allclose(noisy_sums.to_numpy() / 5.0 * 60.0, 2880.0)
    assert noisy.attrs["min_chance_start_clock_cs"] > 0

    templated = simulate_live_game(
        game_id="g1",
        n_draws=2,
        seed=4,
        tempos=np.ones(2),
        home_shocks=np.zeros(2),
        away_shocks=np.zeros(2),
        mean_margin_home=0.0,
        mean_total=210.0,
        config=cfg,
        possession_seconds=np.array([6.0, 18.0, 12.0, 9.0]),
        chance_script="turnover",
        echo=False,
        **_rosters(),
    )
    templated_sums = templated.groupby(["draw_id", "team_id"])["MIN"].sum()
    assert np.allclose(templated_sums.to_numpy() / 5.0 * 60.0, 2880.0)


def test_blowout_script_lowers_leading_starter_minutes():
    cfg = LiveSimConfig(include_overtime=False, foul_per_chance=0.0)
    blow = _run(4, 5, script="blowout_home", config=cfg)
    tied = _run(4, 5, script="turnover", config=cfg)
    home_starters = [101, 102, 103, 104, 105]
    away_starters = [201, 202, 203, 204, 205]

    def _minutes(frame, players):
        sub = frame[frame["player_id"].isin(players)]
        return sub.groupby("player_id")["MIN"].mean()

    blow_home = _minutes(blow, home_starters)
    tied_home = _minutes(tied, home_starters)
    assert blow_home.mean() < tied_home.mean()
    assert int((blow_home < tied_home.loc[blow_home.index]).sum()) >= 3
    # Trailing starters are not the ones the blowout rule sits.
    assert np.allclose(_minutes(blow, away_starters), _minutes(tied, away_starters))


def test_forced_regulation_tie_plays_overtime_and_changes_the_final():
    cfg = LiveSimConfig(include_overtime=True, foul_per_chance=0.0, max_overtimes=4)
    n_draws = 12
    frame = _run(n_draws, 8, script="decisive_ot", config=cfg)
    totals = game_totals(frame, HOME_TEAM_ID).set_index("draw_id")
    reg_home = np.asarray(frame.attrs["regulation_home_pts"])
    reg_away = np.asarray(frame.attrs["regulation_away_pts"])
    assert np.array_equal(reg_home, np.zeros(n_draws))
    assert np.array_equal(reg_away, np.zeros(n_draws))
    assert np.array_equal(totals.loc[np.arange(n_draws), "home_pts"].to_numpy(), np.full(n_draws, 2))
    assert np.array_equal(totals.loc[np.arange(n_draws), "away_pts"].to_numpy(), np.zeros(n_draws))
    assert (totals["home_pts"] != totals["away_pts"]).all()
    differ = (totals["home_pts"].to_numpy() != reg_home) | (totals["away_pts"].to_numpy() != reg_away)
    assert int(differ.sum()) == n_draws
    assert int(frame.attrs["ot_point_diff_count"]) == n_draws
    assert np.asarray(frame.attrs["played_overtime"]).all()
    sums = frame.groupby(["draw_id", "team_id"])["MIN"].sum()
    assert np.allclose(sums.to_numpy(), 5 * (48 + 5))


def test_game_totals_sum_home_and_away_points():
    frame = _run(3, 2, script="blowout_home", config=LiveSimConfig(include_overtime=False, foul_per_chance=0.0))
    totals = game_totals(frame, HOME_TEAM_ID)
    home = frame[frame["team_id"].eq(HOME_TEAM_ID)].groupby("draw_id")["PTS"].sum()
    away = frame[frame["team_id"].eq(2)].groupby("draw_id")["PTS"].sum()
    aligned = totals.set_index("draw_id")
    assert np.array_equal(aligned.loc[home.index, "home_pts"].to_numpy(), home.to_numpy())
    assert np.array_equal(aligned.loc[away.index, "away_pts"].to_numpy(), away.to_numpy())
    assert list(totals.columns) == ["draw_id", "home_pts", "away_pts"]


def test_fixture_prints_priors_and_realized_moments(capsys):
    frame = simulate_fixture_game(30, 7)
    out = capsys.readouterr().out
    assert "margin_sd=12.5" in out
    assert "total_sd=18" in out or "total_sd=18.0" in out
    assert "regulation_possessions_per_team_mean=100" in out
    assert "mean_margin=" in out
    assert "sd_margin=" in out
    assert "mean_total=" in out
    assert "sd_total=" in out
    assert len(frame) == 30 * 16
    assert (frame["MIN"] >= 0).all()


def test_same_seed_replays_the_same_frame():
    cfg = LiveSimConfig(include_overtime=False)
    a = _run(5, 21, config=cfg)
    b = _run(5, 21, config=cfg)
    pd.testing.assert_frame_equal(a, b)


def test_rejects_a_starter_who_is_not_on_the_roster():
    rosters = _rosters()
    rosters["home_starters"] = [101, 102, 103, 104, 999]
    with pytest.raises(ValueError):
        simulate_live_game(
            game_id="g1",
            n_draws=2,
            seed=1,
            tempos=np.ones(2),
            home_shocks=np.zeros(2),
            away_shocks=np.zeros(2),
            mean_margin_home=0.0,
            mean_total=200.0,
            echo=False,
            **rosters,
        )
