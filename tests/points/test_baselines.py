"""Unfitted points baselines use earlier games and log unique run rows."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.baselines import (
    BASELINE_MODELS,
    add_baseline_predictions,
    baseline_to_beat,
    diagnostic_actual_minutes,
)
from points.common.data import HOLDOUT_SEASONS
from points.common.features import add_lagged_features
from points.common.metrics import RUNS_COLUMNS, upsert_runs
from points.common.splits import modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "04_baselines.ipynb"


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


def _slate(n_games: int = 14) -> pd.DataFrame:
    dates = pd.date_range("2023-10-24", periods=n_games, freq="2D")
    rows = []
    specs = ((1, 10, 20, 1, 10), (2, 10, 20, 1, 12), (3, 20, 10, 0, 8), (4, 20, 10, 0, 16))
    for index, date in enumerate(dates):
        for player_id, team_id, opp_id, is_home, pts in specs:
            rows.append(
                _row(
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=team_id,
                    opp_team_id=opp_id,
                    game_id=f"2023-24-{index:03d}",
                    game_date=str(date.date()),
                    pts=pts + index,
                    minutes=20.0 + player_id,
                    is_home=is_home,
                    team_pts=110 if team_id == 10 else 100,
                    opp_pts=100 if team_id == 10 else 110,
                    team_pace=100.0 if team_id == 10 else 98.0,
                )
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def test_baseline_predictions_use_only_earlier_games() -> None:
    frame = _slate()
    featured = add_lagged_features(frame)
    predicted = add_baseline_predictions(featured)
    last = predicted.iloc[-1]
    prior = featured.loc[
        featured["player_id"].eq(last["player_id"])
        & featured["game_date"].lt(last["game_date"])
    ]
    season_prior = prior.loc[prior["season_year"].eq(last["season_year"])]
    assert last["season_pts_mean"] == pytest.approx(season_prior["pts"].mean())
    assert last["pts_mean_10"] == pytest.approx(prior["pts"].tail(10).mean())
    mutated = frame.copy()
    mutated.loc[mutated.index[-1], ["pts", "minutes"]] = [40, 36.0]
    mutated_pred = add_baseline_predictions(add_lagged_features(mutated))
    cols = list(BASELINE_MODELS)
    pd.testing.assert_series_equal(
        predicted.iloc[-1][cols],
        mutated_pred.iloc[-1][cols],
        check_names=False,
    )


def test_four_baselines_match_the_locked_formulas() -> None:
    ready = modeling_frame(_slate())
    scored = add_baseline_predictions(ready)
    assert set(BASELINE_MODELS) == {
        "season_pts_mean",
        "pts_mean_10",
        "season_min_x_ppm",
        "last5_min_x_ppm",
    }
    row = scored.iloc[-1]
    assert row["season_min_x_ppm"] == pytest.approx(
        row["season_minutes"] * row["season_ppm"]
    )
    assert row["last5_min_x_ppm"] == pytest.approx(
        row["minutes_last5_mean"] * row["season_ppm"]
    )
    assert scored[list(BASELINE_MODELS)].notna().all().all()


def test_diagnostic_rescore_uses_actual_minutes_and_is_not_a_model() -> None:
    ready = add_baseline_predictions(modeling_frame(_slate()))
    diagnostic = diagnostic_actual_minutes(ready)
    assert "actual_min_x_ppm" not in BASELINE_MODELS
    assert diagnostic["actual_min_x_ppm"].equals(ready["minutes"] * ready["season_ppm"])
    assert "minutes_error_season" in diagnostic.columns
    assert "minutes_error_last5" in diagnostic.columns


def test_modeling_frame_still_refuses_holdout() -> None:
    leaked = pd.concat(
        [_slate(2), _slate(2).assign(season_year="2025-26")],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        modeling_frame(leaked)
    assert "2025-26" in HOLDOUT_SEASONS


def test_upsert_runs_replaces_the_same_model_slice() -> None:
    first = pd.DataFrame(
        [
            {
                "run_id": "a",
                "created_at": "t1",
                "model": "season_pts_mean",
                "fold_id": "2021-22",
                "test_season": "2021-22",
                "split": "test",
                "slice_type": "season",
                "slice_value": "2021-22",
                "n": 10,
                "mae": 5.0,
                "bias": 0.1,
                "rmse": 6.0,
                "baseline_model": "",
                "mae_diff": pd.NA,
                "mae_diff_ci_low": pd.NA,
                "mae_diff_ci_high": pd.NA,
                "notes": "",
            }
        ]
    )
    second = first.copy()
    second["run_id"] = "b"
    second["mae"] = 4.5
    combined = upsert_runs(first, second)
    assert len(combined) == 1
    assert float(combined["mae"].iloc[0]) == 4.5
    assert list(combined.columns) == list(RUNS_COLUMNS)


def test_baseline_to_beat_is_the_lowest_test_mae() -> None:
    table = pd.DataFrame(
        {
            "model": ["season_pts_mean", "pts_mean_10", "season_min_x_ppm"],
            "mae": [5.2, 4.8, 4.9],
        }
    )
    assert baseline_to_beat(table) == "pts_mean_10"


def test_notebook_setup_imports_baselines_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.baselines import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.baselines")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
