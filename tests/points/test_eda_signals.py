"""Lagged EDA features use only earlier games and keep holdout closed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import DEV_SEASONS, HOLDOUT_SEASONS
from points.common.features import (
    N_BUCKETS,
    add_lagged_features,
    analysis_frame,
    assign_date_buckets,
    date_cluster_interval,
    load_dev_clean,
    minutes_residual,
    scoring_residual,
    signal_bucket_table,
)

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "02_eda_signals.ipynb"


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season_year": "2023-24",
        "player_id": 1,
        "player_name": "Test Player",
        "team_id": 10,
        "opp_team_id": 20,
        "game_id": "0022300001",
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
    }
    base.update(overrides)
    return base


def _career_rows(
    *,
    player_id: int = 1,
    team_id: int = 10,
    opp_team_id: int = 20,
    n_games: int = 16,
    start: str = "2023-10-24",
    season: str = "2023-24",
    minutes: float = 20.0,
    pts: int = 10,
    fga: int = 10,
    fg3_a: int = 4,
    fta: int = 2,
    usg_pct: float = 0.20,
    team_pts: int = 110,
    opp_pts: int = 100,
    team_pace: float = 100.0,
    is_home: int = 1,
) -> list[dict[str, object]]:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    for index, date in enumerate(dates):
        rows.append(
            _row(
                season_year=season,
                player_id=player_id,
                player_name=f"P{player_id}",
                team_id=team_id,
                opp_team_id=opp_team_id,
                game_id=f"{season}-{index:03d}",
                game_date=str(date.date()),
                minutes=minutes,
                pts=pts,
                fga=fga,
                fg3_a=fg3_a,
                fta=fta,
                usg_pct=usg_pct,
                team_pts=team_pts,
                opp_pts=opp_pts,
                team_pace=team_pace,
                is_home=is_home,
            )
        )
    return rows


def _two_team_slate(
    n_games: int = 16,
    **player_kwargs: object,
) -> pd.DataFrame:
    """Twelve players so each game date can fill five buckets."""
    rows: list[dict[str, object]] = []
    specs = []
    for offset in range(6):
        specs.append((1 + offset, 10, 20, 1, 20.0 + offset, 8 + offset))
        specs.append((11 + offset, 20, 10, 0, 18.0 + offset, 7 + offset))
    for player_id, team_id, opp_id, is_home, minutes, pts in specs:
        kwargs = {
            "player_id": player_id,
            "team_id": team_id,
            "opp_team_id": opp_id,
            "n_games": n_games,
            "minutes": minutes,
            "pts": pts,
            "is_home": is_home,
            "fga": 8 + (player_id % 5),
            "fg3_a": 2 + (player_id % 3),
            "fta": 1 + (player_id % 4),
            "usg_pct": 0.15 + 0.01 * (player_id % 6),
            "team_pts": 110 if team_id == 10 else 100,
            "opp_pts": 100 if team_id == 10 else 110,
            "team_pace": 100.0 if team_id == 10 else 98.0,
        }
        kwargs.update(player_kwargs)
        rows.extend(_career_rows(**kwargs))
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def test_load_dev_clean_drops_holdout_seasons(tmp_path: Path) -> None:
    rows = _career_rows(n_games=2, season="2024-25")
    rows.extend(_career_rows(n_games=2, season="2025-26", start="2025-10-21"))
    path = tmp_path / "clean.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    loaded = load_dev_clean(path)
    assert set(loaded["season_year"].astype(str)) <= set(DEV_SEASONS)
    assert not set(loaded["season_year"].astype(str)) & set(HOLDOUT_SEASONS)
    assert loaded["season_year"].astype(str).eq("2024-25").all()


def test_analysis_refuses_holdout_rows() -> None:
    frame = _two_team_slate()
    leaked = pd.concat(
        [frame, pd.DataFrame(_career_rows(n_games=2, season="2026-27"))],
        ignore_index=True,
    )
    leaked["game_date"] = pd.to_datetime(leaked["game_date"])
    with pytest.raises(ValueError, match="holdout"):
        analysis_frame(leaked)


def test_same_game_box_score_does_not_change_lagged_features() -> None:
    frame = _two_team_slate()
    featured = add_lagged_features(frame)
    target = featured["game_id"].eq(featured["game_id"].iloc[-1]) & featured[
        "player_id"
    ].eq(1)
    mutated = frame.copy()
    mutated.loc[
        mutated["game_id"].eq(frame["game_id"].iloc[-1])
        & mutated["player_id"].eq(1),
        ["pts", "minutes", "fga", "fg3_a", "fta", "usg_pct", "opp_pts", "team_pace"],
    ] = [40, 36.0, 30, 12, 10, 0.45, 140, 110.0]
    mutated_features = add_lagged_features(mutated)
    signal_cols = [
        "form_ppm",
        "minutes_trend",
        "fga_per_min_5",
        "fg3a_per_min_5",
        "fta_per_min_5",
        "usg_5",
        "ts_delta",
        "opp_pts_allowed",
        "opp_pace",
        "rest_days",
        "is_back_to_back",
        "prior_ppm",
        "prior_minutes",
        "prior_minutes_10",
    ]
    left = featured.loc[target, signal_cols].reset_index(drop=True)
    right = mutated_features.loc[target, signal_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_form_is_last5_ppm_minus_season_ppm() -> None:
    rows = _career_rows(n_games=12, minutes=20.0, pts=10)
    for index in range(7, 12):
        rows[index]["pts"] = 20
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    featured = add_lagged_features(frame)
    last = featured.iloc[-1]
    # Game 12 sees games 1-11. Last 5 are games 7-11: four 20-pt games and one 10-pt.
    last5_pts = 10 + 20 * 4
    last5_min = 20 * 5
    season_pts = 10 * 7 + 20 * 4
    season_min = 20 * 11
    expected = (last5_pts / last5_min) - (season_pts / season_min)
    assert last["form_ppm"] == pytest.approx(expected)
    assert last["season_ppm"] == pytest.approx(season_pts / season_min)


def test_universe_requires_prior_ten_game_minutes() -> None:
    low = _two_team_slate(minutes=12.0)
    high = _two_team_slate(minutes=20.0)
    low_ready = analysis_frame(low)
    high_ready = analysis_frame(high)
    assert low_ready.empty
    assert not high_ready.empty
    assert (high_ready["prior_minutes_10"] >= 15.0).all()
    assert (high_ready["prior_appearances"] >= 10).all()


def test_minutes_trend_is_last5_minus_season_minutes() -> None:
    rows = _career_rows(n_games=12, minutes=20.0)
    for index in range(7, 12):
        rows[index]["minutes"] = 30.0
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    featured = add_lagged_features(frame)
    last = featured.iloc[-1]
    last5 = (20.0 + 30.0 * 4) / 5
    season = (20.0 * 7 + 30.0 * 4) / 11
    assert last["minutes_trend"] == pytest.approx(last5 - season)
    assert last["prior_minutes"] == pytest.approx(season)


def test_volume_and_efficiency_use_prior_totals() -> None:
    rows = _career_rows(n_games=12, minutes=20.0, pts=10, fga=10, fg3_a=4, fta=2)
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    featured = add_lagged_features(frame)
    last = featured.iloc[-1]
    assert last["fga_per_min_5"] == pytest.approx(10 / 20)
    assert last["fg3a_per_min_5"] == pytest.approx(4 / 20)
    assert last["fta_per_min_5"] == pytest.approx(2 / 20)
    assert last["usg_5"] == pytest.approx(0.20)
    expected_ts = 10 / (2 * (10 + 0.44 * 2))
    assert last["ts_recent"] == pytest.approx(expected_ts)
    assert last["ts_delta"] == pytest.approx(0.0)


def test_opponent_allowed_and_pace_use_opponent_prior_games() -> None:
    rows: list[dict[str, object]] = []
    dates = pd.date_range("2023-10-24", periods=12, freq="2D")
    for index, date in enumerate(dates):
        allowed = 90 if index < 6 else 120
        pace = 96.0 if index < 6 else 104.0
        rows.append(
            _row(
                player_id=1,
                team_id=10,
                opp_team_id=20,
                game_id=f"g{index:03d}",
                game_date=str(date.date()),
                team_pts=110,
                opp_pts=allowed,
                team_pace=100.0,
                is_home=1,
            )
        )
        rows.append(
            _row(
                player_id=3,
                team_id=20,
                opp_team_id=10,
                game_id=f"g{index:03d}",
                game_date=str(date.date()),
                matchup="NYK @ BOS",
                team_pts=allowed,
                opp_pts=110,
                team_pace=pace,
                is_home=0,
            )
        )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    featured = add_lagged_features(frame)
    last_home = featured.loc[
        featured["player_id"].eq(1) & featured["game_id"].eq("g011")
    ].iloc[0]
    # Opponent team 20 allowed 110 in each prior game; pace switched after game 6.
    assert last_home["opp_pts_allowed"] == pytest.approx(110.0)
    expected_pace = (96.0 * 6 + 104.0 * 5) / 11
    assert last_home["opp_pace"] == pytest.approx(expected_pace)


def test_rest_and_back_to_back_reset_by_season() -> None:
    rows = []
    rows.extend(
        _career_rows(n_games=3, start="2023-10-24", season="2023-24")
    )
    rows[1]["game_date"] = "2023-10-25"
    rows[2]["game_date"] = "2023-10-28"
    rows.extend(
        _career_rows(n_games=1, start="2024-10-22", season="2024-25")
    )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    featured = add_lagged_features(frame)
    rest = featured.sort_values("game_date")["rest_days"].tolist()
    b2b = featured.sort_values("game_date")["is_back_to_back"].tolist()
    assert pd.isna(rest[0])
    assert rest[1] == 1
    assert rest[2] == 3
    assert pd.isna(rest[3])
    assert b2b[1] == 1
    assert b2b[2] == 0


def test_date_buckets_are_quintiles_within_game_date() -> None:
    rows = []
    for date, values in (
        ("2023-11-01", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        ("2023-11-03", [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]),
    ):
        for index, value in enumerate(values):
            rows.append(
                {
                    "game_date": date,
                    "player_id": index,
                    "signal": value,
                }
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    buckets = assign_date_buckets(frame, "signal", n_buckets=N_BUCKETS)
    frame = frame.assign(bucket=buckets)
    for date, group in frame.groupby("game_date"):
        counts = group["bucket"].value_counts()
        assert set(counts.index) == set(range(N_BUCKETS))
        assert counts.min() == counts.max()
        low = group.loc[group["bucket"].eq(0), "signal"]
        high = group.loc[group["bucket"].eq(N_BUCKETS - 1), "signal"]
        assert low.max() < high.min()
        assert date is not None


def test_scoring_residual_uses_actual_minutes_and_prior_ppm() -> None:
    frame = pd.DataFrame(
        {
            "pts": [20.0, 12.0],
            "minutes": [30.0, 24.0],
            "prior_ppm": [0.5, 0.4],
        }
    )
    residual = scoring_residual(frame)
    assert residual.tolist() == pytest.approx([20.0 - 15.0, 12.0 - 9.6])


def test_minutes_residual_compares_actual_minutes_with_prior_average() -> None:
    frame = pd.DataFrame({"minutes": [32.0, 18.0], "prior_minutes": [28.0, 20.0]})
    residual = minutes_residual(frame)
    assert residual.tolist() == pytest.approx([4.0, -2.0])


def test_date_cluster_interval_resamples_dates_not_rows() -> None:
    frame = pd.DataFrame(
        {
            "game_date": pd.to_datetime(
                ["2023-11-01"] * 4 + ["2023-11-02"] * 4 + ["2023-11-03"] * 4
            ),
            "bucket": [0, 0, 1, 1] * 3,
            "residual": [1.0, 1.0, -1.0, -1.0, 3.0, 3.0, -3.0, -3.0, 2.0, 2.0, -2.0, -2.0],
        }
    )
    summary = date_cluster_interval(
        frame,
        residual_col="residual",
        bucket_col="bucket",
        n_boot=200,
        seed=7,
    )
    bucket0 = summary.loc[summary["bucket"].eq(0)].iloc[0]
    assert bucket0["n"] == 6
    assert bucket0["mean"] == pytest.approx(2.0)
    assert bucket0["ci_low"] < bucket0["mean"] < bucket0["ci_high"]
    again = date_cluster_interval(
        frame,
        residual_col="residual",
        bucket_col="bucket",
        n_boot=200,
        seed=7,
    )
    pd.testing.assert_frame_equal(summary, again)


def test_signal_bucket_table_reports_sample_size_and_interval() -> None:
    ready = analysis_frame(_two_team_slate(n_games=18))
    table = signal_bucket_table(
        ready,
        signal_col="form_ppm",
        residual_col="pts_residual",
        n_buckets=N_BUCKETS,
        n_boot=50,
        seed=1,
    )
    assert {"season_year", "bucket", "n", "mean", "ci_low", "ci_high"} <= set(
        table.columns
    )
    assert table["n"].gt(0).all()
    assert (table["ci_low"] <= table["mean"]).all()
    assert (table["mean"] <= table["ci_high"]).all()


def test_notebook_setup_imports_features_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.features import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.features")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
