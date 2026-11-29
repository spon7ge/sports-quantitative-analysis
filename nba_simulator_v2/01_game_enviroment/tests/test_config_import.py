"""The slate notebook imports Layer 1 from this package."""

from pathlib import Path

import pytest

from l1env.config import (
    OT_SECONDS,
    PERIOD_SECONDS,
    REGULATION_PERIODS,
    DurationModelConfig,
    FeatureConfig,
    Paths,
    configure_runtime_env,
)


def test_the_slate_import_finds_config_and_predict():
    configure_runtime_env()
    from l1env.predict import Environment, build_matchup_features

    assert callable(build_matchup_features)
    assert Environment.load is not None


def test_clock_lengths_match_the_possession_table():
    assert REGULATION_PERIODS == 4
    assert PERIOD_SECONDS == 720.0
    assert OT_SECONDS == 300.0


def test_feature_defaults_reproduce_the_saved_pregame_table():
    cfg = FeatureConfig()
    assert cfg.ewm_halflife_games == 10.0
    assert cfg.prior_season_weight_games == 10.0
    assert cfg.rest_cap_days == 4
    assert cfg.league_halflife_days == 30.0


def test_duration_quantiles_name_the_saved_boosters():
    root = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "duration"
    for tau in DurationModelConfig().quantiles:
        assert (root / f"quantile_{tau:.2f}.txt").is_file()


def test_default_paths_point_at_the_layer_artifacts_and_repo_data():
    paths = Paths()
    assert (paths.tables / "team_game_with_durations.parquet").is_file()
    assert (paths.models / "pace" / "pace_model.json").is_file()
    assert paths.box_file("2025-26").is_file()
    assert paths.pbp_file("2025-26").is_file()


def test_environment_loads_the_saved_pace_and_duration_models():
    pytest.importorskip("lightgbm")
    configure_runtime_env()
    from l1env.predict import Environment, build_matchup_features

    environment = Environment.load()
    assert environment.duration_model_name == "quantile"
    assert len(environment.team_game_history) > 0
    history = environment.team_game_history.sort_values("game_date")
    paired = history.groupby("game_id").filter(lambda game: set(game["home_away"]) == {"home", "away"})
    game_id = paired["game_id"].iloc[-1]
    sample = paired[paired["game_id"].eq(game_id)]
    home = sample[sample["home_away"].eq("home")].iloc[0]
    away = sample[sample["home_away"].eq("away")].iloc[0]
    features = build_matchup_features(history, int(home.team_id), int(away.team_id), home.game_date)
    pace = environment.predict_game_pace(
        int(home.team_id), int(away.team_id), home.game_date, pregame_features=features, n_samples=50, seed=1
    )
    assert 80 < pace["expected_home_possessions"] < 120
    assert 80 < pace["expected_away_possessions"] < 120
