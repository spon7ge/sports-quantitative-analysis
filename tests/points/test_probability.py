"""Point forecasts become calibrated over probabilities on earlier residuals."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from points.common.data import HOLDOUT_SEASONS
from points.common.probability import (
    LINE_OFFSETS,
    METHODS,
    PROB_TEST_SEASONS,
    add_proxy_line_features,
    brier_score,
    calibration_folds,
    coverage_table,
    crps_normal,
    expanding_probability_scores,
    fit_empirical,
    fit_negative_binomial,
    fit_normal,
    last10_hit_rate,
    log_loss,
    over_probability,
    paired_log_loss_difference,
    pick_probability_method,
    reliability_table,
    to_half_point_line,
)

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "09_probabilities.ipynb"
EARLIER_NOTEBOOKS = (
    Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05d_rate.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05e_tracking.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05f_pbp_player.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "08_gbm.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "08b_tune_minutes.ipynb",
)


def _history_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season_year": "2021-22",
        "player_id": 1,
        "game_id": "g000",
        "game_date": "2021-10-24",
        "pts": 12,
        "start_position": "G",
    }
    base.update(overrides)
    return base


def _player_history(n_games: int = 14) -> pd.DataFrame:
    dates = pd.date_range("2021-10-20", periods=n_games, freq="2D")
    rows = []
    for index, date in enumerate(dates):
        rows.append(
            _history_row(
                game_id=f"g{index:03d}",
                game_date=str(date.date()),
                pts=10 + (index % 5),
                start_position="G" if index % 2 == 0 else "",
            )
        )
        rows.append(
            _history_row(
                player_id=2,
                game_id=f"g{index:03d}",
                game_date=str(date.date()),
                pts=18 + (index % 3),
                start_position="",
            )
        )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def _oos_predictions() -> pd.DataFrame:
    starts = {
        "2021-22": "2021-10-22",
        "2022-23": "2022-10-21",
        "2023-24": "2023-10-26",
        "2024-25": "2024-10-25",
    }
    rows = []
    rng = np.random.default_rng(42)
    for season, start in starts.items():
        dates = pd.date_range(start, periods=12, freq="3D")
        for index, date in enumerate(dates):
            for player_id, pred, started, season_minutes in (
                (1, 18.0, 1.0, 32.0),
                (2, 9.0, 0.0, 18.0),
            ):
                noise = int(rng.integers(-4, 5))
                pts = max(int(round(pred)) + noise, 0)
                rows.append(
                    {
                        "season_year": season,
                        "game_date": date,
                        "game_id": f"{season}-{index:03d}",
                        "player_id": player_id,
                        "pts": pts,
                        "pred_pts": pred,
                        "started_tonight": started,
                        "season_minutes": season_minutes,
                        "start_position": "G" if started else "",
                    }
                )
    return pd.DataFrame(rows)


def test_median_line_moves_to_a_half_point() -> None:
    assert to_half_point_line(15.0) == pytest.approx(15.5)
    assert to_half_point_line(15.5) == pytest.approx(15.5)
    assert to_half_point_line(0.0) == pytest.approx(0.5)


def test_proxy_line_uses_earlier_games_only() -> None:
    history = _player_history()
    featured = add_proxy_line_features(history)
    target = featured.sort_values(["player_id", "game_date"]).iloc[-1]
    mutated = history.copy()
    mask = mutated["player_id"].eq(target["player_id"]) & mutated["game_id"].eq(
        target["game_id"]
    )
    mutated.loc[mask, "pts"] = 40
    mutated_features = add_proxy_line_features(mutated)
    left = featured.loc[
        featured["player_id"].eq(target["player_id"])
        & featured["game_id"].eq(target["game_id"]),
        ["last10_median", "proxy_line"],
    ].reset_index(drop=True)
    right = mutated_features.loc[
        mutated_features["player_id"].eq(target["player_id"])
        & mutated_features["game_id"].eq(target["game_id"]),
        ["last10_median", "proxy_line"],
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    prior = (
        history.loc[history["player_id"].eq(target["player_id"])]
        .sort_values(["game_date", "game_id"])
        .iloc[-11:-1]["pts"]
    )
    assert float(left["last10_median"].iloc[0]) == pytest.approx(float(prior.median()))
    assert float(left["proxy_line"].iloc[0]) == pytest.approx(
        to_half_point_line(float(prior.median()))
    )


def test_last10_hit_rate_counts_earlier_overs() -> None:
    lags = pd.DataFrame(
        {f"pts_lag_{step}": [value] for step, value in enumerate(
            [16, 10, 15, 15, 15, 15, 15, 15, 15, 8], start=1
        )}
    )
    rate = last10_hit_rate(lags, pd.Series([15.5]))
    assert float(rate.iloc[0]) == pytest.approx(0.1)


def test_calibration_folds_fit_on_earlier_test_seasons() -> None:
    folds = calibration_folds()
    assert [fold["test_season"] for fold in folds] == list(PROB_TEST_SEASONS)
    assert folds[0]["fit_seasons"] == ("2021-22",)
    assert folds[1]["fit_seasons"] == ("2021-22", "2022-23")
    assert folds[2]["fit_seasons"] == ("2021-22", "2022-23", "2023-24")
    for fold in folds:
        assert fold["test_season"] not in fold["fit_seasons"]
        assert max(fold["fit_seasons"]) < fold["test_season"]


def test_normal_over_probability_is_one_half_at_the_mean() -> None:
    residuals = pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 1.0, 2.0, 0.0])
    pred = pd.Series([12.0] * len(residuals))
    fitted = fit_normal(pred, residuals)
    prob = over_probability("normal", fitted, pd.Series([12.0]), pd.Series([12.0]))
    assert float(prob.iloc[0]) == pytest.approx(0.5, abs=0.02)
    high_line = over_probability("normal", fitted, pd.Series([12.0]), pd.Series([20.5]))
    assert float(high_line.iloc[0]) < 0.2


def test_negative_binomial_mean_stays_at_the_prediction() -> None:
    pred = pd.Series([8.0, 10.0, 12.0, 14.0, 9.0, 11.0, 13.0, 7.0])
    pts = pd.Series([8, 11, 9, 16, 7, 12, 15, 6])
    fitted = fit_negative_binomial(pred, pts)
    assert fitted["dispersion"] > 0
    mean = pred.to_numpy()
    assert np.allclose(fitted["mean_used"], mean)
    prob = over_probability("negbin", fitted, pred, pred + 0.5)
    assert prob.between(0.0, 1.0).all()


def test_empirical_over_probability_matches_bin_residuals() -> None:
    pred = pd.Series([10.0, 10.0, 10.0, 20.0, 20.0, 20.0])
    residual = pd.Series([-2.0, 0.0, 3.0, -1.0, 1.0, 4.0])
    fitted = fit_empirical(pred, residual, n_bins=2)
    # residual > line - pred; line 10.5 and pred 10 needs residual > 0.5
    prob = over_probability("empirical", fitted, pd.Series([10.0]), pd.Series([10.5]))
    assert float(prob.iloc[0]) == pytest.approx(1.0 / 3.0, abs=0.05)


def test_log_loss_of_one_half_is_log_two() -> None:
    actual = pd.Series([0, 1, 0, 1])
    half = pd.Series([0.5, 0.5, 0.5, 0.5])
    assert log_loss(actual, half) == pytest.approx(float(np.log(2.0)))
    assert brier_score(actual, half) == pytest.approx(0.25)


def test_normal_crps_is_smaller_when_the_mean_is_closer() -> None:
    close = crps_normal(pd.Series([12.0]), pd.Series([12.0]), pd.Series([4.0]))
    far = crps_normal(pd.Series([12.0]), pd.Series([20.0]), pd.Series([4.0]))
    assert float(close.iloc[0]) < float(far.iloc[0])


def test_expanding_scores_do_not_fit_on_the_test_season() -> None:
    scored = expanding_probability_scores(_oos_predictions())
    assert set(scored["season_year"]) == set(PROB_TEST_SEASONS)
    assert "2021-22" not in set(scored["season_year"])
    fit_map = (
        scored.loc[:, ["season_year", "fit_seasons"]]
        .drop_duplicates()
        .set_index("season_year")["fit_seasons"]
    )
    assert fit_map.loc["2022-23"] == "2021-22"
    assert fit_map.loc["2023-24"] == "2021-22,2022-23"
    assert set(scored["method"]) == set(METHODS)
    assert scored["p_over_proxy"].between(0.0, 1.0).all()
    offset_cols = [f"p_over_offset_{offset:+.1f}" for offset in LINE_OFFSETS]
    assert scored[offset_cols].apply(lambda col: col.between(0.0, 1.0).all()).all()


def test_holdout_rows_cannot_enter_probability_scores() -> None:
    leaked = pd.concat(
        [_oos_predictions(), _oos_predictions().head(2).assign(season_year="2025-26")],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        expanding_probability_scores(leaked)
    assert "2025-26" in HOLDOUT_SEASONS


def test_reliability_and_coverage_tables_have_required_slices() -> None:
    scored = expanding_probability_scores(_oos_predictions())
    reliability = reliability_table(
        scored.loc[scored["method"].eq("normal")],
        prob_col="p_over_proxy",
        outcome_col="over_proxy",
    )
    assert {"bin", "n", "mean_pred", "mean_actual"} <= set(reliability.columns)
    coverage = coverage_table(scored.loc[scored["method"].eq("normal")])
    assert set(coverage["level"]) == {0.5, 0.8, 0.9}


def test_paired_log_loss_interval_is_resampled_by_date() -> None:
    scored = expanding_probability_scores(_oos_predictions())
    normal = scored.loc[scored["method"].eq("normal")].copy()
    compared = paired_log_loss_difference(
        normal,
        prob_a="p_over_proxy",
        prob_b="p_half",
        outcome_col="over_proxy",
        n_boot=50,
        seed=42,
    )
    assert compared["n"] == len(normal)
    assert compared["ci_low"] <= compared["log_loss_diff"] <= compared["ci_high"]


def test_pick_rule_keeps_the_lowest_log_loss_that_beats_both_baselines() -> None:
    table = pd.DataFrame(
        [
            {
                "method": "normal",
                "log_loss": 0.62,
                "vs_half_ci_high": -0.01,
                "vs_last10_ci_high": -0.005,
            },
            {
                "method": "negbin",
                "log_loss": 0.61,
                "vs_half_ci_high": -0.02,
                "vs_last10_ci_high": 0.001,
            },
            {
                "method": "empirical",
                "log_loss": 0.60,
                "vs_half_ci_high": -0.03,
                "vs_last10_ci_high": -0.01,
            },
        ]
    )
    assert pick_probability_method(table) == "empirical"


def test_notebook_setup_imports_probability_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.probability import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.probability")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_earlier_notebooks_are_left_unchanged() -> None:
    for path in EARLIER_NOTEBOOKS:
        text = path.read_text()
        assert "points.common.probability" not in text
        assert "09_probabilities" not in text
