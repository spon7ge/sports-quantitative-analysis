"""pbp player-game features stay prior-only and leave earlier notebooks alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import HOLDOUT_SEASONS
from points.common.pbp_player import (
    PBP_GROUP_A,
    PBP_GROUP_B,
    PBP_GROUP_C,
    PBP_OWN_LAGGED,
    add_pbp_player_features,
    duplicate_player_games_by_season,
    id_format_report,
    join_pbp_player_games,
    match_rate_by_season,
    normalize_game_id,
    pbp_player_sets,
    prepare_pbp_player_games,
)
from points.common.rate import RATE_ALL_FEATURES
from points.common.splits import modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05f_pbp_player.ipynb"
EARLIER_NOTEBOOKS = (
    Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05d_rate.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05e_tracking.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "08_gbm.ipynb",
)


def _appearance(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "season_year": "2019-20",
        "player_id": 1,
        "team_id": 10,
        "game_id": "0021900001",
        "game_date": "2019-10-22",
        "minutes": 20.0,
        "pts": 10,
        "is_holdout": False,
    }
    row.update(overrides)
    return row


def _pbp_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "season": "2019-20",
        "game_id": "0021900001",
        "player_id": 1,
        "minutes": 20.0,
        "fg2_a": 6.0,
        "fg3_a": 4.0,
        "shot_quality_avg": 0.50,
        "pts_assisted2s": 6.0,
        "pts_assisted3s": 3.0,
        "pts_unassisted2s": 2.0,
        "pts_unassisted3s": 0.0,
    }
    row.update(overrides)
    return row


def _slate(n_games: int = 4) -> pd.DataFrame:
    dates = pd.date_range("2019-10-22", periods=n_games, freq="2D")
    rows = []
    for index, date in enumerate(dates):
        game_id = f"00219{index:05d}"
        rows.append(
            {
                **_appearance(
                    player_id=1,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=20.0,
                ),
                "pbp_minutes": 20.0,
                "pbp_fga": 10.0,
                "shot_quality_avg": 0.40 + 0.02 * index,
                "pts_assisted": 8.0 + index,
                "pts_unassisted": 2.0,
            }
        )
        rows.append(
            {
                **_appearance(
                    player_id=2,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=10.0,
                ),
                "pbp_minutes": 10.0,
                "pbp_fga": 4.0,
                "shot_quality_avg": 0.30,
                "pts_assisted": 2.0,
                "pts_unassisted": 4.0,
            }
        )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def test_game_ids_keep_leading_zeros() -> None:
    padded = normalize_game_id(pd.Series(["0021900001", 21900001, 21900001.0]))
    assert padded.tolist() == ["0021900001", "0021900001", "0021900001"]


def test_id_format_report_records_text_and_integer_ids() -> None:
    appearances = pd.DataFrame([_appearance()])
    pbp = pd.DataFrame([_pbp_row()])
    report = id_format_report(appearances, pbp)
    clean = report.loc[report["source"].eq("clean")].iloc[0]
    pbp_ids = report.loc[report["source"].eq("pbp")].iloc[0]
    assert clean["game_id_sample"] == "0021900001"
    assert pbp_ids["game_id_sample"] == "0021900001"
    assert int(pbp_ids["player_id_integer"]) == 1


def test_duplicates_are_counted_by_season() -> None:
    pbp = pd.DataFrame(
        [
            _pbp_row(season="2019-20", game_id="0021900001", player_id=1),
            _pbp_row(season="2019-20", game_id="0021900001", player_id=1),
            _pbp_row(season="2020-21", game_id="0022000001", player_id=1),
        ]
    )
    counts = duplicate_player_games_by_season(pbp)
    first = counts.loc[counts["season"].eq("2019-20")].iloc[0]
    second = counts.loc[counts["season"].eq("2020-21")].iloc[0]
    assert int(first["rows"]) == 2
    assert int(first["duplicates"]) == 1
    assert int(second["duplicates"]) == 0


def test_join_keeps_rows_and_reports_match_rate() -> None:
    appearances = pd.DataFrame(
        [
            _appearance(player_id=1, game_id="0021900001"),
            _appearance(player_id=2, game_id="0021900001"),
        ]
    )
    pbp = pd.DataFrame([_pbp_row(player_id=1)])
    joined = join_pbp_player_games(appearances, pbp)
    assert len(joined) == 2
    matched = joined.loc[joined["player_id"].eq(1)].iloc[0]
    missing = joined.loc[joined["player_id"].eq(2)].iloc[0]
    assert matched["pts_assisted"] == 9.0
    assert matched["pbp_fga"] == 10.0
    assert pd.isna(missing["pts_assisted"])
    rates = match_rate_by_season(joined)
    assert rates.loc[0, "season_year"] == "2019-20"
    assert rates.loc[0, "match_rate"] == 0.5


def test_blank_shot_quality_stays_missing() -> None:
    pbp = pd.DataFrame(
        [
            _pbp_row(shot_quality_avg=None, fg2_a=0.0, fg3_a=0.0),
            _pbp_row(game_id="0021900002", shot_quality_avg="", fg2_a=4.0, fg3_a=1.0),
        ]
    )
    prepared = prepare_pbp_player_games(pbp)
    assert prepared["shot_quality_avg"].isna().all()
    assert (prepared["shot_quality_avg"] == 0).sum() == 0


def test_pbp_sets_keep_05d_features() -> None:
    sets = pbp_player_sets()
    assert sets["05d"] == RATE_ALL_FEATURES
    assert sets["A"] == (*RATE_ALL_FEATURES, *PBP_GROUP_A)
    assert sets["B"] == (*RATE_ALL_FEATURES, *PBP_GROUP_B)
    assert sets["C"] == (*RATE_ALL_FEATURES, *PBP_GROUP_C)
    assert sets["all"] == (*RATE_ALL_FEATURES, *PBP_GROUP_A, *PBP_GROUP_B, *PBP_GROUP_C)
    assert set(RATE_ALL_FEATURES).isdisjoint(PBP_OWN_LAGGED)


def test_own_pbp_does_not_enter_own_lagged_features() -> None:
    frame = _slate()
    featured = add_pbp_player_features(frame)
    target = featured.sort_values(["player_id", "game_date", "game_id"]).iloc[-1]
    mutated = frame.copy()
    mask = mutated["player_id"].eq(target["player_id"]) & mutated["game_id"].eq(
        target["game_id"]
    )
    mutated.loc[mask, ["shot_quality_avg", "pbp_fga", "pts_assisted", "pts_unassisted"]] = [
        0.99,
        30.0,
        40.0,
        1.0,
    ]
    after = add_pbp_player_features(mutated)
    cols = list(PBP_OWN_LAGGED)
    left = featured.loc[mask, cols].reset_index(drop=True)
    right = after.loc[
        after["player_id"].eq(target["player_id"])
        & after["game_id"].eq(target["game_id"]),
        cols,
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_shot_quality_is_weighted_by_attempts() -> None:
    frame = _slate(n_games=3)
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-22"), "shot_quality_avg"] = 0.50
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-22"), "pbp_fga"] = 10.0
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-24"), "shot_quality_avg"] = 0.40
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-24"), "pbp_fga"] = 5.0
    featured = add_pbp_player_features(frame)
    third = featured.loc[
        featured["player_id"].eq(1) & featured["game_date"].eq("2019-10-26")
    ].iloc[0]
    assert third["pbp_shot_quality_10"] == pytest.approx((0.50 * 10 + 0.40 * 5) / 15)
    unweighted = (0.50 + 0.40) / 2
    assert third["pbp_shot_quality_10"] != pytest.approx(unweighted)


def test_blank_shot_quality_is_not_treated_as_zero() -> None:
    frame = _slate(n_games=3)
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-22"), "shot_quality_avg"] = 0.50
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-22"), "pbp_fga"] = 10.0
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-24"), "shot_quality_avg"] = pd.NA
    frame.loc[frame["player_id"].eq(1) & frame["game_date"].eq("2019-10-24"), "pbp_fga"] = 8.0
    featured = add_pbp_player_features(frame)
    third = featured.loc[
        featured["player_id"].eq(1) & featured["game_date"].eq("2019-10-26")
    ].iloc[0]
    assert third["pbp_shot_quality_10"] == pytest.approx(0.50)
    assert third["pbp_shot_quality_season"] == pytest.approx(0.50)


def test_per_minute_and_share_use_summed_totals() -> None:
    frame = _slate(n_games=3)
    player = frame["player_id"].eq(1)
    frame.loc[player & frame["game_date"].eq("2019-10-22"), ["pts_assisted", "pts_unassisted", "minutes", "pbp_minutes"]] = [
        8.0,
        2.0,
        20.0,
        20.0,
    ]
    frame.loc[player & frame["game_date"].eq("2019-10-24"), ["pts_assisted", "pts_unassisted", "minutes", "pbp_minutes"]] = [
        4.0,
        12.0,
        40.0,
        40.0,
    ]
    featured = add_pbp_player_features(frame)
    third = featured.loc[
        featured["player_id"].eq(1) & featured["game_date"].eq("2019-10-26")
    ].iloc[0]
    assert third["pbp_assisted_pts_per_min_10"] == pytest.approx(12.0 / 60.0)
    assert third["pbp_unassisted_pts_per_min_10"] == pytest.approx(14.0 / 60.0)
    mean_of_rates = ((8.0 / 20.0) + (4.0 / 40.0)) / 2
    assert third["pbp_assisted_pts_per_min_10"] != pytest.approx(mean_of_rates)
    assert third["pbp_unassisted_share_10"] == pytest.approx(14.0 / 26.0)
    mean_of_shares = ((2.0 / 10.0) + (12.0 / 16.0)) / 2
    assert third["pbp_unassisted_share_10"] != pytest.approx(mean_of_shares)


def test_season_to_date_stays_inside_the_season() -> None:
    first = _slate(n_games=2)
    second = _slate(n_games=2).assign(
        season_year="2020-21",
        game_date=lambda d: pd.to_datetime(d["game_date"]) + pd.Timedelta(days=400),
        game_id=lambda d: d["game_id"].str.replace("00219", "00220"),
    )
    frame = pd.concat([first, second], ignore_index=True)
    featured = add_pbp_player_features(frame)
    opener = featured.loc[
        featured["player_id"].eq(1) & featured["season_year"].eq("2020-21")
    ].sort_values("game_date").iloc[0]
    assert pd.isna(opener["pbp_shot_quality_season"])
    assert opener["pbp_shot_quality_10"] == pytest.approx(
        featured.loc[
            featured["player_id"].eq(1) & featured["season_year"].eq("2019-20"),
            "shot_quality_avg",
        ].mean()
    )


def test_pbp_history_keeps_rows_and_modeling_frame_refuses_holdout() -> None:
    frame = _slate()
    featured = add_pbp_player_features(frame)
    assert len(featured) == len(frame)
    leaked = pd.concat(
        [
            frame.assign(season_year="2023-24"),
            _slate(n_games=2).assign(season_year="2025-26"),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        modeling_frame(leaked)
    assert "2025-26" in HOLDOUT_SEASONS


def test_nullable_ids_still_join() -> None:
    appearances = pd.DataFrame([_appearance()])
    appearances["player_id"] = appearances["player_id"].astype("Int64")
    pbp = pd.DataFrame([_pbp_row(game_id="21900001")])
    joined = join_pbp_player_games(appearances, pbp)
    assert joined.loc[0, "pts_assisted"] == 9.0


def test_notebook_setup_imports_pbp_player_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.pbp_player import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.pbp_player")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_notebook_model_names_do_not_collide_with_tracking() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert 'RATE_BASELINE = "pbp_05d_ols_rate"' in source
    assert 'POINTS_05D = "pbp_05d_ols_rate_x_xgb_minutes"' in source
    assert 'rate_col = f"pbp_{set_name}_{estimator}_rate"' in source
    runs_path = Path(__file__).resolve().parents[2] / "results" / "runs.csv"
    if not runs_path.is_file():
        return
    runs = pd.read_csv(runs_path)
    tracking = set(runs.loc[runs["run_id"].eq("points_tracking"), "model"])
    pbp = set(runs.loc[runs["run_id"].eq("points_pbp_player"), "model"])
    if tracking:
        assert len(tracking) == 16
        assert tracking.isdisjoint(pbp)


def test_earlier_notebooks_are_left_unchanged() -> None:
    for path in EARLIER_NOTEBOOKS:
        text = path.read_text()
        assert "points.common.pbp_player" not in text
        assert "05f_pbp_player" not in text
        assert "PBP_GROUP_A" not in text
