"""Linear points models keep 03's rows and fit only on earlier games."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from points.common.data import HOLDOUT_SEASONS
from points.common.features import (
    DIRECT_POINTS_FEATURES,
    MINUTES_FEATURES,
    MODEL_FEATURES,
    RATE_FEATURES,
    add_linear_features,
)
from points.common.linear import (
    LINEAR_ESTIMATORS,
    POINTS_BASELINE,
    TrainPreprocessor,
    fit_linear_fold,
    last_training_season,
    product_points,
    swap_minutes_rate,
)
from points.common.metrics import RUN_KEY, upsert_runs
from points.common.splits import expanding_folds, fold_assignments, modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb"


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season_year": "2023-24",
        "player_id": 1,
        "player_name": "Test Player",
        "team_id": 10,
        "opp_team_id": 20,
        "game_id": "g000",
        "game_date": "2023-10-24",
        "matchup": "BOS vs. NYK",
        "minutes": 20.0,
        "pts": 10,
        "fga": 10,
        "fg3_a": 4,
        "fta": 2,
        "usg_pct": 0.20,
        "team_pts": 110,
        "opp_pts": 100,
        "team_pace": 100.0,
        "opp_pace": 99.0,
        "is_home": 1,
        "is_holdout": False,
        "player_team_spread": -4.5,
    }
    base.update(overrides)
    return base


def _season_slate(
    season: str,
    start: str,
    n_games: int = 12,
    minutes: float = 20.0,
    spread: float | None = -4.5,
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    specs = (
        (1, 10, 20, 1, minutes, 10, "BOS vs. NYK"),
        (2, 10, 20, 1, minutes, 12, "BOS vs. NYK"),
        (3, 20, 10, 0, minutes, 8, "NYK @ BOS"),
        (4, 20, 10, 0, minutes, 16, "NYK @ BOS"),
    )
    for index, date in enumerate(dates):
        game_id = f"{season}-{index:03d}"
        for player_id, team_id, opp_id, is_home, mins, pts, matchup in specs:
            rows.append(
                _row(
                    season_year=season,
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=team_id,
                    opp_team_id=opp_id,
                    game_id=game_id,
                    game_date=str(date.date()),
                    matchup=matchup,
                    minutes=mins + 0.1 * index,
                    pts=pts,
                    is_home=is_home,
                    player_team_spread=spread,
                    team_pts=110 if team_id == 10 else 100,
                    opp_pts=100 if team_id == 10 else 110,
                    team_pace=100.0 if team_id == 10 else 98.0,
                )
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def _multi_season_frame(
    spread_by_season: dict[str, float | None] | None = None,
) -> pd.DataFrame:
    starts = {
        "2018-19": "2018-10-16",
        "2019-20": "2019-10-22",
        "2020-21": "2020-12-22",
        "2021-22": "2021-10-19",
        "2022-23": "2022-10-18",
        "2023-24": "2023-10-24",
        "2024-25": "2024-10-22",
    }
    spreads = spread_by_season or {}
    pieces = [
        _season_slate(
            season,
            start,
            n_games=14,
            spread=spreads.get(season, -4.5),
        )
        for season, start in starts.items()
    ]
    return pd.concat(pieces, ignore_index=True)


def test_model_features_stay_locked() -> None:
    assert MODEL_FEATURES == (
        "form_ppm",
        "minutes_trend",
        "opp_pts_allowed",
        "opp_pace",
        "season_ppm",
        "season_minutes",
    )


def test_linear_feature_sets_use_new_names() -> None:
    assert MINUTES_FEATURES == (
        "season_minutes",
        "minutes_last5_mean",
        "minutes_last_game",
        "minutes_trend",
        "rest_days",
        "is_home",
        "abs_closing_spread",
    )
    assert RATE_FEATURES == (
        "season_ppm",
        "last5_ppm",
        "form_ppm",
        "opp_pts_allowed",
        "opp_pace",
        "is_home",
    )
    assert "is_home" in DIRECT_POINTS_FEATURES
    assert set(MINUTES_FEATURES).issubset(DIRECT_POINTS_FEATURES)
    assert set(RATE_FEATURES).issubset(DIRECT_POINTS_FEATURES)
    assert list(DIRECT_POINTS_FEATURES).count("is_home") == 1


def test_linear_features_do_not_drop_modeling_rows() -> None:
    ready = modeling_frame(_multi_season_frame())
    featured = add_linear_features(ready)
    assert len(featured) == len(ready)
    assert featured[["game_id", "player_id"]].equals(ready[["game_id", "player_id"]])
    assert set(MINUTES_FEATURES).issubset(featured.columns)
    assert set(RATE_FEATURES).issubset(featured.columns)


def test_last_game_minutes_and_spread_ignore_the_current_game() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=14)
    featured = add_linear_features(frame)
    last = featured.iloc[-1]
    prior = featured.loc[
        featured["player_id"].eq(last["player_id"])
        & featured["game_date"].lt(last["game_date"])
    ]
    assert last["minutes_last_game"] == pytest.approx(prior.iloc[-1]["minutes"])
    assert last["abs_closing_spread"] == pytest.approx(4.5)
    mutated = frame.copy()
    mutated.loc[mutated.index[-1], ["pts", "minutes"]] = [40, 36.0]
    mutated_features = add_linear_features(mutated)
    cols = ["minutes_last_game", "abs_closing_spread"]
    pd.testing.assert_series_equal(
        featured.iloc[-1][cols],
        mutated_features.iloc[-1][cols],
        check_names=False,
    )
    changed_spread = frame.copy()
    changed_spread.loc[changed_spread.index[-1], "player_team_spread"] = -12.0
    changed_features = add_linear_features(changed_spread)
    assert changed_features.iloc[-1]["abs_closing_spread"] == pytest.approx(12.0)
    assert changed_features.iloc[-1]["minutes_last_game"] == pytest.approx(
        last["minutes_last_game"]
    )


def test_missing_spreads_are_kept_for_later_imputation() -> None:
    frame = _multi_season_frame({"2018-19": None})
    ready = modeling_frame(frame)
    featured = add_linear_features(ready)
    season = featured["season_year"].astype(str)
    assert featured.loc[season.eq("2018-19"), "abs_closing_spread"].isna().all()
    assert featured.loc[season.eq("2019-20"), "abs_closing_spread"].notna().all()
    assert len(featured) == len(ready)


def test_preprocessor_fills_and_scales_from_training_rows_only() -> None:
    train = pd.DataFrame(
        {
            "season_minutes": [20.0, 22.0, 24.0, 40.0],
            "abs_closing_spread": [3.0, np.nan, 7.0, 5.0],
        }
    )
    test = pd.DataFrame(
        {
            "season_minutes": [100.0, 21.0],
            "abs_closing_spread": [np.nan, 30.0],
        }
    )
    prep = TrainPreprocessor(("season_minutes", "abs_closing_spread"))
    prep.fit(train)
    filled_train = prep.impute(train)
    filled_test = prep.impute(test)
    assert filled_train.loc[1, "abs_closing_spread"] == pytest.approx(5.0)
    assert filled_test.loc[0, "abs_closing_spread"] == pytest.approx(5.0)
    assert filled_test.loc[0, "abs_closing_spread_missing"] == 1
    assert filled_test.loc[1, "abs_closing_spread_missing"] == 0
    transformed_test = prep.transform(test)
    train_high = float(train["season_minutes"].quantile(0.99))
    assert transformed_test.loc[0, "season_minutes"] != pytest.approx(
        (100.0 - train["season_minutes"].mean()) / train["season_minutes"].std(ddof=0)
    )
    clipped = min(100.0, train_high)
    assert clipped < 100.0
    leaked = TrainPreprocessor(("season_minutes", "abs_closing_spread"))
    leaked.fit(pd.concat([train, test], ignore_index=True))
    assert leaked.fill_values["abs_closing_spread"] != prep.fill_values[
        "abs_closing_spread"
    ] or leaked.clip_high["season_minutes"] != prep.clip_high["season_minutes"]


def test_last_training_season_is_the_latest_train_year() -> None:
    fold = expanding_folds()[0]
    assert last_training_season(fold["train_seasons"]) == "2020-21"


def test_alpha_is_chosen_on_the_last_training_season_only() -> None:
    ready = add_linear_features(modeling_frame(_multi_season_frame()))
    assigned = fold_assignments(ready)
    fold = assigned.loc[assigned["fold_id"].eq("2021-22")].copy()
    result = fit_linear_fold(
        fold,
        features=MINUTES_FEATURES,
        target="minutes",
        estimator="ridge",
        alphas=(0.1, 10.0),
    )
    assert result["val_season"] == "2020-21"
    assert result["alpha"] in {0.1, 10.0}
    assert result["predictions"].index.equals(
        fold.loc[fold["split"].eq("test")].index
    )
    leaked = fold.copy()
    leaked.loc[leaked["split"].eq("test"), "minutes"] = 0.0
    leaked_result = fit_linear_fold(
        leaked,
        features=MINUTES_FEATURES,
        target="minutes",
        estimator="ridge",
        alphas=(0.1, 10.0),
    )
    assert leaked_result["alpha"] == result["alpha"]
    pd.testing.assert_series_equal(
        leaked_result["predictions"],
        result["predictions"],
        check_names=False,
    )


def test_rate_model_weights_training_rows_by_minutes() -> None:
    ready = add_linear_features(modeling_frame(_multi_season_frame()))
    assigned = fold_assignments(ready)
    fold = assigned.loc[assigned["fold_id"].eq("2021-22")].copy()
    fold["pts_per_min"] = fold["pts"] / fold["minutes"]
    weighted = fit_linear_fold(
        fold,
        features=RATE_FEATURES,
        target="pts_per_min",
        estimator="ols",
        sample_weight_col="minutes",
    )
    unweighted = fit_linear_fold(
        fold,
        features=RATE_FEATURES,
        target="pts_per_min",
        estimator="ols",
    )
    assert not np.allclose(
        weighted["predictions"].to_numpy(),
        unweighted["predictions"].to_numpy(),
    )


def test_product_and_swaps_use_one_part_at_a_time() -> None:
    frame = pd.DataFrame(
        {
            "pred_minutes": [30.0, 20.0],
            "pred_rate": [0.5, 0.4],
            "minutes_last5_mean": [28.0, 22.0],
            "season_ppm": [0.6, 0.3],
        }
    )
    product = product_points(frame["pred_minutes"], frame["pred_rate"])
    assert product.tolist() == pytest.approx([15.0, 8.0])
    swaps = swap_minutes_rate(
        model_minutes=frame["pred_minutes"],
        model_rate=frame["pred_rate"],
        baseline_minutes=frame["minutes_last5_mean"],
        baseline_rate=frame["season_ppm"],
    )
    assert swaps["model_min_x_season_ppm"].tolist() == pytest.approx([18.0, 6.0])
    assert swaps["last5_min_x_model_rate"].tolist() == pytest.approx([14.0, 8.8])


def test_holdout_rows_cannot_enter_a_linear_fold() -> None:
    ready = add_linear_features(modeling_frame(_multi_season_frame()))
    assigned = fold_assignments(ready)
    fold = assigned.loc[assigned["fold_id"].eq("2021-22")].copy()
    leaked = pd.concat(
        [fold, fold.head(2).assign(season_year="2025-26")],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        fit_linear_fold(
            leaked,
            features=MINUTES_FEATURES,
            target="minutes",
            estimator="ols",
        )
    assert "2025-26" in HOLDOUT_SEASONS


def test_linear_estimators_are_the_four_requested_models() -> None:
    assert LINEAR_ESTIMATORS == ("ols", "ridge", "lasso", "elastic_net")
    assert POINTS_BASELINE == "last5_min_x_ppm"


def test_upsert_runs_keeps_linear_rows_unique() -> None:
    first = pd.DataFrame(
        [
            {
                "run_id": "points_linear",
                "created_at": "t1",
                "model": "ridge_minutes_x_rate",
                "fold_id": "2021-22",
                "test_season": "2021-22",
                "split": "test",
                "slice_type": "season",
                "slice_value": "2021-22",
                "n": 10,
                "mae": 5.0,
                "bias": 0.1,
                "rmse": 6.0,
                "baseline_model": "last5_min_x_ppm",
                "mae_diff": -0.01,
                "mae_diff_ci_low": -0.02,
                "mae_diff_ci_high": 0.01,
                "notes": "",
            }
        ]
    )
    second = first.copy()
    second["mae"] = 4.9
    combined = upsert_runs(first, second)
    assert len(combined) == 1
    assert float(combined["mae"].iloc[0]) == 4.9
    assert list(RUN_KEY)


def test_notebook_setup_imports_linear_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.linear import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.linear")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
