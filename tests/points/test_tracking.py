"""Tracking features stay prior-only and leave earlier notebooks alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import HOLDOUT_SEASONS
from points.common.rate import RATE_ALL_FEATURES
from points.common.splits import modeling_frame
from points.common.tracking import (
    TRACK_GROUP_A,
    TRACK_GROUP_B,
    TRACK_GROUP_C,
    TRACK_GROUP_D,
    TRACK_OWN_LAGGED,
    add_tracking_features,
    aggregate_shot_table,
    inventory_pbpstats,
    join_tracking,
    match_rate_by_season,
    normalize_game_id,
    tracking_sets,
)

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05e_tracking.ipynb"
EARLIER_NOTEBOOKS = (
    Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05d_rate.ipynb",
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


def _slate(n_games: int = 4) -> pd.DataFrame:
    dates = pd.date_range("2019-10-22", periods=n_games, freq="2D")
    rows = []
    for index, date in enumerate(dates):
        game_id = f"00219{index:05d}"
        for player_id, minutes, touches, rim, three, fga in (
            (1, 20.0, 40 + index, 4, 3, 10),
            (2, 20.0, 20, 2, 5, 10),
        ):
            rows.append(
                {
                    **_appearance(
                        player_id=player_id,
                        game_id=game_id,
                        game_date=str(date.date()),
                        minutes=minutes,
                    ),
                    "track_touches": float(touches),
                    "track_minutes": minutes,
                    "rim_fga": float(rim),
                    "three_fga": float(three),
                    "track_fga": float(fga),
                }
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def test_inventory_reads_real_headers_and_skips_empty_files(tmp_path: Path) -> None:
    logs = tmp_path / "nba_tracking"
    shots = tmp_path / "nba_tracking_shots"
    logs.mkdir()
    shots.mkdir()
    (logs / "tracking_game_logs_regular_season_2019-20.csv").write_text(
        "game_id,player_id,minutes,touches\n21900001,1,20,40\n"
    )
    (shots / "pbpstats-tracking-shots-regular-season-2019-20.csv").write_text(
        "game_id,player_id,u10_ft_fg2a,o10_ft_fg2a,fg3a\n21900001,1,2,1,3\n"
    )
    (shots / "pbpstats-tracking-shots-play-in-2026-27.csv").write_text(
        "game_id,player_id,u10_ft_fg2a,o10_ft_fg2a,fg3a\n"
    )
    inventory = inventory_pbpstats(tmp_path)
    names = set(inventory["file"])
    assert "nba_tracking/tracking_game_logs_regular_season_2019-20.csv" in names
    empty = inventory.loc[
        inventory["file"].eq(
            "nba_tracking_shots/pbpstats-tracking-shots-play-in-2026-27.csv"
        )
    ].iloc[0]
    assert int(empty["rows"]) == 0
    log_cols = inventory.loc[
        inventory["file"].str.contains("tracking_game_logs"),
        "columns",
    ].iloc[0]
    assert "touches" in log_cols
    assert "shot_quality_avg" not in log_cols
    assert "tracking_ok" not in log_cols


def test_game_ids_pad_to_ten_digits() -> None:
    padded = normalize_game_id(pd.Series([21900001, "0021900001", 21900001.0]))
    assert padded.tolist() == ["0021900001", "0021900001", "0021900001"]


def test_shot_rows_aggregate_to_one_player_game() -> None:
    shots = pd.DataFrame(
        {
            "game_id": [21900001, 21900001, 21900001],
            "player_id": [1, 1, 2],
            "u10_ft_fg2a": [2, 1, 0],
            "o10_ft_fg2a": [1, 0, 2],
            "fg3a": [0, 3, 1],
        }
    )
    grouped = aggregate_shot_table(shots)
    assert len(grouped) == 2
    player = grouped.loc[grouped["player_id"].eq(1)].iloc[0]
    assert player["game_id"] == "0021900001"
    assert player["rim_fga"] == 3
    assert player["three_fga"] == 3
    assert player["track_fga"] == 7


def test_join_keeps_rows_and_reports_match_rate() -> None:
    appearances = pd.DataFrame(
        [
            _appearance(player_id=1, game_id="0021900001"),
            _appearance(player_id=2, game_id="0021900001"),
        ]
    )
    logs = pd.DataFrame(
        {
            "game_id": [21900001],
            "player_id": [1],
            "minutes": [20.0],
            "touches": [40.0],
        }
    )
    shots = pd.DataFrame(
        {
            "game_id": [21900001, 21900001],
            "player_id": [1, 1],
            "u10_ft_fg2a": [2, 1],
            "o10_ft_fg2a": [1, 0],
            "fg3a": [0, 3],
        }
    )
    joined = join_tracking(appearances, logs, shots)
    assert len(joined) == 2
    matched = joined.loc[joined["player_id"].eq(1)].iloc[0]
    missing = joined.loc[joined["player_id"].eq(2)].iloc[0]
    assert matched["track_touches"] == 40
    assert matched["rim_fga"] == 3
    assert pd.isna(missing["track_touches"])
    rates = match_rate_by_season(joined)
    assert rates.loc[0, "season_year"] == "2019-20"
    assert rates.loc[0, "match_rate"] == 0.5


def test_tracking_ok_drops_bad_values_not_rows() -> None:
    appearances = pd.DataFrame([_appearance()])
    logs = pd.DataFrame(
        {
            "game_id": [21900001],
            "player_id": [1],
            "minutes": [20.0],
            "touches": [40.0],
            "tracking_ok": [0],
        }
    )
    shots = pd.DataFrame(
        {
            "game_id": [21900001],
            "player_id": [1],
            "u10_ft_fg2a": [2],
            "o10_ft_fg2a": [1],
            "fg3a": [3],
        }
    )
    joined = join_tracking(appearances, logs, shots)
    assert len(joined) == 1
    assert pd.isna(joined.loc[0, "track_touches"])
    assert pd.isna(joined.loc[0, "rim_fga"])


def test_tracking_sets_keep_05d_features() -> None:
    sets = tracking_sets()
    assert sets["05d"] == RATE_ALL_FEATURES
    assert TRACK_GROUP_A == ()
    assert TRACK_GROUP_B == ()
    assert sets["A"] == RATE_ALL_FEATURES
    assert sets["B"] == RATE_ALL_FEATURES
    assert sets["C"] == (*RATE_ALL_FEATURES, *TRACK_GROUP_C)
    assert sets["D"] == (*RATE_ALL_FEATURES, *TRACK_GROUP_D)
    assert sets["all"] == (*RATE_ALL_FEATURES, *TRACK_GROUP_C, *TRACK_GROUP_D)
    assert set(RATE_ALL_FEATURES).isdisjoint(TRACK_GROUP_C)
    assert set(RATE_ALL_FEATURES).isdisjoint(TRACK_GROUP_D)


def test_own_tracking_does_not_enter_own_lagged_features() -> None:
    frame = _slate()
    featured = add_tracking_features(frame)
    target = featured.sort_values(["player_id", "game_date", "game_id"]).iloc[-1]
    mutated = frame.copy()
    mask = mutated["player_id"].eq(target["player_id"]) & mutated["game_id"].eq(
        target["game_id"]
    )
    mutated.loc[mask, ["track_touches", "rim_fga", "three_fga", "track_fga"]] = [
        1.0,
        0.0,
        0.0,
        1.0,
    ]
    after = add_tracking_features(mutated)
    cols = list(TRACK_OWN_LAGGED)
    left = featured.loc[mask, cols].reset_index(drop=True)
    right = after.loc[
        after["player_id"].eq(target["player_id"])
        & after["game_id"].eq(target["game_id"]),
        cols,
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_league_average_uses_earlier_dates_only() -> None:
    frame = _slate(n_games=3)
    featured = add_tracking_features(frame)
    second = featured.loc[
        featured["player_id"].eq(1) & featured["game_date"].eq("2019-10-24")
    ].iloc[0]
    # First date league tpm = (40+20)/40 = 1.5. Player 1 prior tpm = 40/20 = 2.
    assert second["track_touches_tpm_vs_league_season"] == pytest.approx(2.0 / 1.5)

    later = frame.copy()
    later.loc[later["game_date"].eq("2019-10-26"), "track_touches"] = 400.0
    after = add_tracking_features(later)
    changed = after.loc[
        after["player_id"].eq(1) & after["game_date"].eq("2019-10-24"),
        "track_touches_tpm_vs_league_season",
    ].iloc[0]
    assert changed == pytest.approx(second["track_touches_tpm_vs_league_season"])

    same_day = frame.copy()
    same_day.loc[
        same_day["player_id"].eq(2) & same_day["game_date"].eq("2019-10-24"),
        "track_touches",
    ] = 400.0
    same_after = add_tracking_features(same_day)
    same_changed = same_after.loc[
        same_after["player_id"].eq(1) & same_after["game_date"].eq("2019-10-24"),
        "track_touches_tpm_vs_league_season",
    ].iloc[0]
    assert same_changed == pytest.approx(second["track_touches_tpm_vs_league_season"])


def test_shot_share_uses_earlier_games_only() -> None:
    frame = _slate(n_games=3)
    featured = add_tracking_features(frame)
    second = featured.loc[
        featured["player_id"].eq(1) & featured["game_date"].eq("2019-10-24")
    ].iloc[0]
    assert second["track_rim_share_10"] == pytest.approx(0.4)
    assert second["track_three_share_season"] == pytest.approx(0.3)


def test_tracking_history_keeps_rows_and_modeling_frame_refuses_holdout() -> None:
    frame = _slate()
    featured = add_tracking_features(frame)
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
    logs = pd.DataFrame(
        {
            "game_id": [21900001.0],
            "player_id": [1],
            "minutes": [20.0],
            "touches": [40.0],
        }
    )
    shots = pd.DataFrame(
        {
            "game_id": [21900001],
            "player_id": [1],
            "u10_ft_fg2a": [2],
            "o10_ft_fg2a": [1],
            "fg3a": [3],
        }
    )
    joined = join_tracking(appearances, logs, shots)
    assert joined.loc[0, "track_touches"] == 40


def test_notebook_setup_imports_tracking_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.tracking import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.tracking")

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
        assert "points.common.tracking" not in text
        assert "05e_tracking" not in text
        assert "TRACK_GROUP_C" not in text
