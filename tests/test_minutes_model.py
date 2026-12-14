import joblib
import numpy as np
import pandas as pd
import pytest
from game_simulation_engine.minutes.minute_features import MinuteFeaturesBuilder
from game_simulation_engine.minutes.minutes_distribution import MinutesDistribution
from game_simulation_engine.minutes.minutes_model import XGBoostMinutesModel

SEASONS = (
    XGBoostMinutesModel.TRAIN_SEASONS
    + XGBoostMinutesModel.VALID_SEASONS
    + XGBoostMinutesModel.TEST_SEASONS
)


def make_features(rows_per_season=60):
    rng = np.random.default_rng(0)
    columns = XGBoostMinutesModel(pd.DataFrame({"game_date": []})).feature_columns
    n = rows_per_season * len(SEASONS)
    features = pd.DataFrame(rng.normal(size=(n, len(columns))), columns=columns)
    features["season_year"] = np.repeat(SEASONS, rows_per_season)
    features["game_date"] = np.concatenate(
        [
            pd.date_range(
                f"{s[:4]}-10-25", f"{int(s[:4]) + 1}-04-10", periods=rows_per_season
            )
            for s in SEASONS
        ]
    )
    features["min"] = 20 + 5 * features["min_ewm_5"] + rng.normal(size=n)
    features["min_last_5"] = 20 + rng.normal(scale=3, size=n)
    return features


def fake_evaluate(rows):
    return {
        "n_player_games": len(rows),
        "first": rows["game_date"].min(),
        "last": rows["game_date"].max(),
    }


def test_split_returns_only_requested_seasons():
    features = make_features()
    model = XGBoostMinutesModel(features)

    X, y = model._split(model.VALID_SEASONS)

    assert list(X.columns) == model.feature_columns
    assert len(X) == len(y) == 60
    assert (features.loc[X.index, "season_year"] == "2025-26").all()


def test_fit_trains_with_validation_season():
    model = XGBoostMinutesModel(make_features()).fit()

    assert model.model.best_iteration >= 0


def test_fit_accepts_custom_seasons():
    model = XGBoostMinutesModel(make_features()).fit(
        ["2019-20", "2020-21"], ["2021-22"]
    )

    assert model.model is not None


def test_monthly_windows_start_after_min_train_seasons():
    model = XGBoostMinutesModel(make_features())

    windows = model._monthly_windows(min_train_seasons=3)

    train_start, cutoff, month_end = windows[0]
    assert train_start == pd.Timestamp("2019-10-25")
    assert cutoff == pd.Timestamp("2022-10-01")
    assert month_end == pd.Timestamp("2022-11-01")


def test_monthly_windows_skip_offseason_and_stop_before_holdout():
    model = XGBoostMinutesModel(make_features())

    cutoffs = [cutoff for _, cutoff, _ in model._monthly_windows()]

    assert all(cutoff.month in (10, 11, 12, 1, 2, 3, 4) for cutoff in cutoffs)
    assert cutoffs[-1] == pd.Timestamp("2026-04-01")


def test_rolling_windows_start_train_days_before_cutoff():
    model = XGBoostMinutesModel(make_features())

    for train_start, cutoff, _ in model._monthly_windows(train_days=730):
        assert train_start == cutoff - pd.Timedelta(days=730)


def test_inner_split_validates_on_latest_game_days():
    model = XGBoostMinutesModel(make_features())
    train_mask = model.features["season_year"].isin(["2019-20", "2020-21"])

    inner_train, inner_valid = model._inner_split(train_mask)

    assert inner_valid.sum() == model.INNER_VALID_GAME_DAYS
    assert model.game_dates[inner_train].max() < model.game_dates[inner_valid].min()
    assert (inner_train | inner_valid).equals(train_mask)


def test_walk_forward_trains_before_month_and_scores_only_that_month():
    model = XGBoostMinutesModel(make_features())
    model.evaluate = fake_evaluate
    windows = model._monthly_windows()[:2]
    train_ends = []
    tune = model._tune
    model._tune = lambda mask: train_ends.append(model.game_dates[mask].max()) or tune(
        mask
    )

    results = model._walk_forward(windows)

    for (_, cutoff, month_end), train_end, row in zip(
        windows, train_ends, results.itertuples()
    ):
        assert train_end < cutoff
        assert cutoff <= row.first and row.last < month_end
    assert set(results["max_depth"]) <= {p["max_depth"] for p in model.PARAM_GRID}


def test_last_5_average_uses_only_previous_games():
    logs = pd.DataFrame(
        {
            "player_id": [1] * 7,
            "game_date": pd.date_range("2024-01-01", periods=7),
            "min": [10.0, 20, 30, 40, 50, 60, 70],
        }
    )

    last_5 = MinuteFeaturesBuilder(logs).last_5_average()

    assert np.isnan(last_5.iloc[0])
    assert last_5.iloc[1] == 10
    assert last_5.iloc[6] == np.mean([20, 30, 40, 50, 60])


def test_predict_before_training_raises():
    model = XGBoostMinutesModel(make_features())

    with pytest.raises(RuntimeError):
        model.predict(model.features)


def test_predict_returns_one_value_per_row():
    model = XGBoostMinutesModel(make_features()).fit()
    rows = model.features.head(10)

    predictions = model.predict(rows)

    assert predictions.index.equals(rows.index)


def test_evaluate_compares_model_with_every_baseline():
    model = XGBoostMinutesModel(make_features()).fit()
    rows = model.features[model.features["season_year"] == "2026-27"].copy()
    rows.loc[rows.index[:5], "season_average"] = np.nan
    scored = rows.iloc[5:]

    metrics = model.evaluate(rows)

    expected_mae = (scored["min"] - model.predict(scored)).abs().mean()
    baseline_maes = [
        (scored["min"] - scored[column]).abs().mean()
        for column in ["min_last_5", "min_ewm_5", "season_average"]
    ]
    assert metrics["n_player_games"] == 55
    assert metrics["mae"] == pytest.approx(expected_mae)
    assert metrics["last_5_mae"] == pytest.approx(baseline_maes[0])
    assert metrics["gap"] == pytest.approx(min(baseline_maes) - expected_mae)


def test_walk_forward_with_fixed_params_skips_tuning():
    model = XGBoostMinutesModel(make_features())
    model.evaluate = fake_evaluate
    model._tune = lambda mask: pytest.fail("should not tune")
    fixed = {"max_depth": 4, "min_child_weight": 5, "n_estimators": 30}

    results = model._walk_forward(model._monthly_windows()[:2], params=fixed)

    assert (results["n_estimators"] == 30).all()


def test_walk_forward_keeps_out_of_sample_predictions():
    model = XGBoostMinutesModel(make_features())
    windows = model._monthly_windows()[:2]

    model._walk_forward(
        windows, params={"max_depth": 3, "min_child_weight": 1, "n_estimators": 20}
    )

    dates = model.game_dates[model.predictions.index]
    assert "pred" in model.predictions.columns
    assert dates.min() >= windows[0][1] and dates.max() < windows[-1][2]


def test_walk_forward_reports_progress_after_each_month():
    model = XGBoostMinutesModel(make_features())
    model.evaluate = fake_evaluate
    calls = []

    model._walk_forward(
        model._monthly_windows()[:2], on_month=lambda *args: calls.append(args)
    )

    assert calls == [(1, 2, "2022-10"), (2, 2, "2022-11")]


def test_final_audit_scores_only_holdout_season():
    model = XGBoostMinutesModel(make_features())
    model.evaluate = fake_evaluate

    audit = model.final_audit()

    assert audit["n_player_games"] == 60
    assert audit["first"] >= pd.Timestamp("2026-10-25")


def test_rolling_final_audit_trains_on_last_train_days_before_holdout():
    model = XGBoostMinutesModel(make_features())
    model.evaluate = fake_evaluate
    trained_on = []
    tune = model._tune
    model._tune = lambda mask: trained_on.append(model.game_dates[mask]) or tune(mask)

    model.final_audit(train_days=730)

    assert trained_on[0].min() >= pd.Timestamp("2026-10-25") - pd.Timedelta(days=730)
    assert trained_on[0].max() < pd.Timestamp("2026-10-25")


def test_save_model_before_training_raises(tmp_path):
    model = XGBoostMinutesModel(make_features())

    with pytest.raises(RuntimeError):
        model.save_model(tmp_path / "xgb_minutes_model.joblib")


def test_save_model_reloads_with_the_same_predictions(tmp_path):
    model = XGBoostMinutesModel(make_features()).fit()
    rows = model.features.head(10)
    before = model.predict(rows)
    path = tmp_path / "saved_models" / "xgb_minutes_model.joblib"

    written = model.save_model(path)

    loaded = joblib.load(written)
    again = pd.Series(loaded.predict(rows[model.feature_columns]), index=rows.index)
    assert written == path
    assert path.is_file()
    assert np.allclose(again.to_numpy(), before.to_numpy())


def test_save_model_defaults_to_saved_models_dir():
    path = XGBoostMinutesModel.SAVED_MODEL_PATH

    assert path.name == "xgb_minutes_model.joblib"
    assert path.parts[-3:] == ("models", "saved_models", "xgb_minutes_model.joblib")


def test_save_minutes_distribution_requires_walk_forward_predictions(tmp_path):
    model = XGBoostMinutesModel(make_features())

    with pytest.raises(RuntimeError, match="walk-forward"):
        model.save_minutes_distribution(tmp_path / "minutes_errors.joblib")


def test_save_minutes_distribution_uses_out_of_sample_predictions(tmp_path):
    model = XGBoostMinutesModel(make_features())
    model.predictions = model.features.head(20).assign(
        pred=lambda rows: rows["min"] + 2
    )
    path = tmp_path / "minutes_errors.joblib"

    written = model.save_minutes_distribution(path, min_pool_size=1)
    loaded = MinutesDistribution.load(path)

    assert written == path
    assert loaded.n_player_games == 20
    assert loaded.as_of == pd.to_datetime(model.predictions["game_date"]).max()


def test_minutes_distribution_defaults_to_saved_models_dir():
    path = XGBoostMinutesModel.SAVED_MINUTES_DISTRIBUTION_PATH

    assert path.name == "xgb_minutes_errors.joblib"
    assert path.parts[-3:] == ("models", "saved_models", path.name)
