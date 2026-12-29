"""Walk-forward splits, locked features, and scoring metrics stay leak-free."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import DEV_SEASONS, HOLDOUT_SEASONS
from points.common.features import (
    MODEL_FEATURES,
    UNIVERSE_MINUTES,
    add_lagged_features,
    analysis_frame,
    apply_minute_universe,
    minute_universe_mask,
)
from points.common.metrics import (
    RUNS_COLUMNS,
    metrics_by_group,
    paired_mae_difference,
    score_predictions,
)
from points.common.splits import (
    TEST_SEASONS,
    assert_features_ignore_same_game,
    assert_train_before_test,
    expanding_folds,
    fold_assignments,
    modeling_frame,
)

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "03_cv_setup.ipynb"


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season_year": "2023-24",
        "player_id": 1,
        "player_name": "Test Player",
        "team_id": 10,
        "opp_team_id": 20,
        "game_id": "g000",
        "game_date": "2023-10-24",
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
    }
    base.update(overrides)
    return base


def _season_slate(
    season: str,
    start: str,
    n_games: int = 12,
    minutes: float = 20.0,
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    specs = (
        (1, 10, 20, 1, minutes, 10),
        (2, 10, 20, 1, minutes, 12),
        (3, 20, 10, 0, minutes, 8),
        (4, 20, 10, 0, minutes, 16),
    )
    for index, date in enumerate(dates):
        game_id = f"{season}-{index:03d}"
        for player_id, team_id, opp_id, is_home, mins, pts in specs:
            rows.append(
                _row(
                    season_year=season,
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=team_id,
                    opp_team_id=opp_id,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=mins,
                    pts=pts,
                    is_home=is_home,
                    team_pts=110 if team_id == 10 else 100,
                    opp_pts=100 if team_id == 10 else 110,
                    team_pace=100.0 if team_id == 10 else 98.0,
                )
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def _multi_season_frame() -> pd.DataFrame:
    starts = {
        "2018-19": "2018-10-16",
        "2019-20": "2019-10-22",
        "2020-21": "2020-12-22",
        "2021-22": "2021-10-19",
        "2022-23": "2022-10-18",
        "2023-24": "2023-10-24",
        "2024-25": "2024-10-22",
    }
    pieces = [
        _season_slate(season, start, n_games=12)
        for season, start in starts.items()
    ]
    return pd.concat(pieces, ignore_index=True)


def test_model_features_are_lagged_and_exclude_actual_minutes() -> None:
    assert "minutes" not in MODEL_FEATURES
    assert "pts" not in MODEL_FEATURES
    assert set(MODEL_FEATURES) == {
        "form_ppm",
        "minutes_trend",
        "opp_pts_allowed",
        "opp_pace",
        "season_ppm",
        "season_minutes",
    }


def test_minute_universe_is_the_shared_fifteen_minute_rule() -> None:
    low = add_lagged_features(_season_slate("2023-24", "2023-10-24", minutes=12.0))
    high = add_lagged_features(_season_slate("2023-24", "2023-10-24", minutes=20.0))
    assert not minute_universe_mask(low).any()
    kept = apply_minute_universe(high)
    assert not kept.empty
    assert (kept["prior_minutes_10"] >= UNIVERSE_MINUTES).all()
    assert (kept["prior_appearances"] >= 10).all()
    analysis = analysis_frame(_season_slate("2023-24", "2023-10-24", minutes=20.0))
    assert minute_universe_mask(analysis).all()


def test_expanding_folds_train_on_all_earlier_seasons() -> None:
    folds = expanding_folds()
    assert [fold["test_season"] for fold in folds] == list(TEST_SEASONS)
    first = folds[0]
    assert first["train_seasons"] == ("2018-19", "2019-20", "2020-21")
    last = folds[-1]
    assert last["train_seasons"] == DEV_SEASONS[:-1]
    assert set(HOLDOUT_SEASONS).isdisjoint(
        {season for fold in folds for season in fold["train_seasons"]}
    )
    assert set(HOLDOUT_SEASONS).isdisjoint(TEST_SEASONS)


def test_fold_assignments_split_by_date_and_never_shuffle() -> None:
    ready = modeling_frame(_multi_season_frame())
    assigned = fold_assignments(ready)
    for fold_id, group in assigned.groupby("fold_id", sort=False):
        ordered = group.sort_values(["game_date", "game_id", "player_id"])
        assert list(group["game_date"]) == list(ordered["game_date"])
        train = group.loc[group["split"].eq("train")]
        test = group.loc[group["split"].eq("test")]
        assert not train.empty and not test.empty
        assert train["game_date"].max() < test["game_date"].min()
        assert set(test["season_year"].astype(str)) == {str(fold_id)}
        assert_train_before_test(group)


def test_modeling_frame_refuses_holdout_rows() -> None:
    frame = _multi_season_frame()
    leaked = pd.concat(
        [frame, _season_slate("2025-26", "2025-10-21", n_games=2)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        modeling_frame(leaked)


def test_incomplete_early_season_rows_are_dropped() -> None:
    featured = add_lagged_features(_season_slate("2023-24", "2023-10-24"))
    universe = apply_minute_universe(featured)
    ready = modeling_frame(_season_slate("2023-24", "2023-10-24"))
    assert ready[list(MODEL_FEATURES)].notna().all().all()
    assert len(ready) <= len(universe)
    early = featured.loc[featured["season_prior_games"] < 1]
    assert early["season_ppm"].isna().all()


def test_changing_a_game_does_not_change_that_game_or_earlier_features() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=14)
    assert_features_ignore_same_game(frame)


def test_score_predictions_reports_mae_bias_and_rmse() -> None:
    scored = score_predictions(
        actual=pd.Series([10.0, 20.0, 30.0]),
        predicted=pd.Series([12.0, 18.0, 33.0]),
    )
    assert scored["n"] == 3
    assert scored["mae"] == pytest.approx((2 + 2 + 3) / 3)
    assert scored["bias"] == pytest.approx((2 - 2 + 3) / 3)
    assert scored["rmse"] == pytest.approx(((4 + 4 + 9) / 3) ** 0.5)


def test_metrics_by_group_cover_season_month_and_minutes() -> None:
    frame = pd.DataFrame(
        {
            "season_year": ["2023-24", "2023-24", "2024-25"],
            "game_date": pd.to_datetime(
                ["2023-11-01", "2023-12-01", "2024-11-01"]
            ),
            "season_minutes": [18.0, 32.0, 26.0],
            "pts": [10.0, 20.0, 15.0],
            "pred": [12.0, 19.0, 15.0],
        }
    )
    by_season = metrics_by_group(frame, "pred", "season_year")
    assert set(by_season["group"]) == {"2023-24", "2024-25"}
    by_month = metrics_by_group(frame, "pred", "month")
    assert set(by_month["group"]) == {"2023-11", "2023-12", "2024-11"}
    by_minutes = metrics_by_group(frame, "pred", "minutes_group")
    assert set(by_minutes["group"]) <= {"under_20", "20_to_30", "30_plus"}
    assert by_minutes["n"].sum() == 3


def test_paired_mae_difference_resamples_dates() -> None:
    frame = pd.DataFrame(
        {
            "game_date": pd.to_datetime(
                ["2023-11-01"] * 2 + ["2023-11-02"] * 2 + ["2023-11-03"] * 2
            ),
            "pts": [10.0, 12.0, 20.0, 18.0, 14.0, 16.0],
            "pred_a": [11.0, 11.0, 19.0, 19.0, 15.0, 15.0],
            "pred_b": [20.0, 20.0, 10.0, 10.0, 8.0, 8.0],
        }
    )
    result = paired_mae_difference(
        frame,
        pred_a="pred_a",
        pred_b="pred_b",
        n_boot=200,
        seed=3,
    )
    assert result["mae_a"] < result["mae_b"]
    assert result["mae_diff"] == pytest.approx(result["mae_a"] - result["mae_b"])
    assert result["ci_low"] < result["mae_diff"] < result["ci_high"]
    again = paired_mae_difference(
        frame,
        pred_a="pred_a",
        pred_b="pred_b",
        n_boot=200,
        seed=3,
    )
    assert again == result


def test_runs_csv_columns_are_fixed() -> None:
    assert RUNS_COLUMNS[0] == "run_id"
    assert "mae" in RUNS_COLUMNS
    assert "bias" in RUNS_COLUMNS
    assert "rmse" in RUNS_COLUMNS
    assert "mae_diff" in RUNS_COLUMNS


def test_notebook_setup_imports_splits_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.splits import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.splits")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
