"""Count given tempo, durations given count and tempo, then fill the clock."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from l1env.config import PERIOD_SECONDS, REGULATION_PERIODS, DurationModelConfig
from l1env.possession_state_config import PossessionStateConfig
from l1env.reconcile_clock import (
    MOMENT_DRAWS,
    MOMENT_REL_TOL_MEAN,
    MOMENT_REL_TOL_SD,
    PERIOD_CENTISECONDS,
    REGULATION_CENTISECONDS,
    analytic_possession_total_moments,
    check_clock_expiry_cut,
    check_clock_filled,
    check_no_period_crossing,
    check_possession_total_moments,
    check_regulation_sample,
    draw_durations,
    reconcile_clock,
    sample_possession_counts,
    sample_regulation,
)


def test_clock_constants_and_unfitted_defaults():
    assert REGULATION_PERIODS == 4
    assert PERIOD_SECONDS == 720.0
    assert PERIOD_CENTISECONDS == 72_000
    assert REGULATION_CENTISECONDS == 288_000
    cfg = PossessionStateConfig()
    assert cfg.sigma_game == 0.025
    assert cfg.sigma_eps == 0.02
    assert cfg.end_period_cutoff_s == DurationModelConfig().end_period_cutoff_s == 36.0
    source = inspect.getsource(sample_possession_counts)
    assert "00_game_state" not in source
    assert "pymc" not in source


def test_sampler_prints_unfitted_priors(capsys):
    sample_possession_counts(100.0, 0.0, 0.025, n_draws=2, seed=1)
    printed = capsys.readouterr().out
    assert "UNFITTED" in printed
    assert "not estimated" in printed
    assert "0.025" in printed
    assert "0.02" in printed


def test_zero_noise_counts_follow_the_shared_tempo_shift():
    def rounded(mean, tempo):
        return int(np.rint(np.exp(np.log(mean) + tempo * 0.025)))

    base = sample_possession_counts(
        [100.0, 110.0], 0.0, 0.025, n_draws=1, seed=0, sigma_eps=0.0
    )
    shifted = sample_possession_counts(
        [100.0, 110.0], 1.0, 0.025, n_draws=1, seed=0, sigma_eps=0.0
    )
    assert base.shape == (1, 2)
    assert base[0].tolist() == [rounded(100.0, 0.0), rounded(110.0, 0.0)]
    assert shifted[0, 0] == rounded(100.0, 1.0)
    assert shifted[0, 1] == rounded(110.0, 1.0)
    assert shifted[0, 0] > base[0, 0]
    assert shifted[0, 1] > base[0, 1]

    tempo = np.array([-1.0, 0.0, 1.0])
    paired = sample_possession_counts(
        [100.0, 100.0], tempo, 0.025, n_draws=3, seed=0, sigma_eps=0.0
    )
    assert paired[:, 0].tolist() == paired[:, 1].tolist()
    assert paired[2, 0] > paired[1, 0] > paired[0, 0]


def test_counts_clip_to_the_documented_range():
    high = sample_possession_counts(100.0, 20.0, 0.025, n_draws=1, seed=0, sigma_eps=0.0)
    low = sample_possession_counts(100.0, -20.0, 0.025, n_draws=1, seed=0, sigma_eps=0.0)
    assert high.tolist() == [[130, 130]]
    assert low.tolist() == [[70, 70]]


def test_possession_total_moments_match_the_lognormal():
    report = check_possession_total_moments(
        mean_possessions=(100.0, 104.0),
        tempo=0.25,
        sigma_game=0.025,
        sigma_eps=0.02,
        n_draws=MOMENT_DRAWS,
        seed=20261115,
    )
    analytic_mean, analytic_sd = analytic_possession_total_moments(
        (100.0, 104.0), 0.25, 0.025, 0.02
    )
    assert report["analytic_mean"] == pytest.approx(analytic_mean)
    assert report["analytic_sd"] == pytest.approx(analytic_sd)
    assert report["n_draws"] == 4000
    assert report["rel_mean"] < MOMENT_REL_TOL_MEAN
    assert report["rel_sd"] < MOMENT_REL_TOL_SD
    assert report["mc_mean"] == pytest.approx(report["analytic_mean"], rel=MOMENT_REL_TOL_MEAN)
    assert report["mc_sd"] == pytest.approx(report["analytic_sd"], rel=MOMENT_REL_TOL_SD)


def test_high_tempo_shortens_raw_durations_and_reconcile_fills_the_period():
    slow = draw_durations(20, tempo=-1.0, period_seconds=720.0, seed=3, tempo_scale=0.025, sigma=0.0)
    fast = draw_durations(20, tempo=1.0, period_seconds=720.0, seed=3, tempo_scale=0.025, sigma=0.0)
    assert np.all(fast > 0)
    assert np.all(slow > 0)
    assert fast.mean() < slow.mean()
    assert fast.mean() == pytest.approx((720.0 / 20.0) * np.exp(-0.025))
    # The tempo shift moves the raw sum; reconciliation, not the draw, fills the clock.
    assert fast.sum() == pytest.approx(720.0 * np.exp(-0.025))
    filled = reconcile_clock([fast], period_centiseconds=72_000)
    assert int(filled.sum()) == 72_000
    assert filled.dtype.kind in "iu"


def test_short_draws_rescale_to_the_period():
    filled = reconcile_clock([np.array([10.0, 10.0, 10.0, 10.0])], period_centiseconds=72_000)
    assert filled.tolist() == [18_000, 18_000, 18_000, 18_000]
    even = reconcile_clock([np.array([200.0, 200.0, 200.0])], period_centiseconds=72_000)
    assert even.tolist() == [24_000, 24_000, 24_000]


def test_clock_expiry_cuts_an_overlong_possession_and_the_next_period_starts_fresh():
    report = check_clock_expiry_cut()
    assert report["period1"].tolist() == [10_000, 10_000, 52_000]
    assert report["cut_to"] == 52_000
    assert report["raw_last_cs"] == 100_000
    assert report["cut_to"] < report["raw_last_cs"]
    assert report["period1_sum"] == 72_000
    assert report["period2"].tolist() == [72_000]
    assert report["period2_sum"] == 72_000


def test_end_of_period_possessions_are_not_extended_past_the_buzzer():
    # 700s + 5s + 5s is short of 720s. After 700s the clock is inside the
    # 36s window, so the last two keep their raw length and the spare time
    # goes to the opening possession.
    filled = reconcile_clock(
        [np.array([700.0, 5.0, 5.0])],
        period_centiseconds=72_000,
        end_period_cutoff_s=36.0,
    )
    assert filled.tolist() == [71_000, 500, 500]
    assert int(filled.sum()) == 72_000

    # The same window on a long draw cuts the tail into the time left.
    long = reconcile_clock(
        [np.array([700.0, 30.0, 30.0]), np.array([720.0])],
        period_centiseconds=72_000,
        end_period_cutoff_s=36.0,
    )
    assert long[:3].tolist() == [70_000, 1_000, 1_000]
    assert long[3:].tolist() == [72_000]


def test_sample_regulation_fills_each_team_clock_without_crossing_periods():
    cfg = PossessionStateConfig(sigma_eps=0.0, duration_sigma=0.0)
    draw = sample_regulation(100.0, 110.0, tempo=0.0, seed=11, config=cfg, line_source="proxy_line")
    report = check_regulation_sample(draw)
    assert draw["home_possessions"] == 100
    assert draw["away_possessions"] == 110
    assert draw["line_source"] == "proxy_line"
    assert report["home_sum"] == 288_000
    assert report["away_sum"] == 288_000
    assert report["home_period_sums"] == {1: 72_000, 2: 72_000, 3: 72_000, 4: 72_000}
    assert report["away_period_sums"] == {1: 72_000, 2: 72_000, 3: 72_000, 4: 72_000}
    home = draw["side"] == "home"
    assert draw["durations_cs"][home].tolist() == [2_880] * 100
    away_periods = draw["period"][draw["side"] == "away"]
    assert [(away_periods == period).sum() for period in (1, 2, 3, 4)] == [28, 28, 27, 27]

    shifted = sample_regulation(100.0, 100.0, tempo=1.0, seed=11, config=cfg)
    expected = int(np.rint(np.exp(np.log(100.0) + 0.025)))
    assert shifted["home_possessions"] == shifted["away_possessions"] == expected
    assert expected > 100
    check_regulation_sample(shifted)
    home_period = shifted["period"][shifted["side"] == "home"]
    assert [(home_period == period).sum() for period in (1, 2, 3, 4)] == [26, 26, 26, 25]


def test_check_helpers_reject_a_clock_that_crosses_or_comes_up_short():
    good = np.array([36_000, 36_000], dtype=np.int64)
    period = np.array([1, 1], dtype=np.int64)
    assert check_clock_filled(good, period, n_periods=1)["total"] == 72_000
    check_no_period_crossing(good, period, n_periods=1)

    short = np.array([36_000, 35_000], dtype=np.int64)
    with pytest.raises(AssertionError, match="72000"):
        check_clock_filled(short, period, n_periods=1)
    crossing = np.array([50_000, 30_000], dtype=np.int64)
    with pytest.raises(AssertionError, match="cross"):
        check_no_period_crossing(crossing, period, n_periods=1)
