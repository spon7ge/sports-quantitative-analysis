"""Rate feature groups stay prior-only and leave earlier notebooks alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import HOLDOUT_SEASONS
from points.common.features import RATE_FEATURES, add_linear_features
from points.common.rate import (
    RATE_BASE_FEATURES,
    RATE_GROUP_A,
    RATE_GROUP_B,
    RATE_GROUP_C,
    RATE_GROUP_D,
    RATE_GROUP_E,
    RATE_OWN_LAGGED,
    add_rate_features,
    rate_sets,
)
from points.common.splits import modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05d_rate.ipynb"
EARLIER_NOTEBOOKS = (
    Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb",
    Path(__file__).resolve().parents[2] / "points" / "08_gbm.ipynb",
)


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
        "minutes": 28.0,
        "pts": 14,
        "fga": 12,
        "fg3_a": 4,
        "fta": 3,
        "fgm": 5,
        "fg3_m": 2,
        "ftm": 2,
        "usg_pct": 0.22,
        "tchs": 40,
        "team_fga": 88,
        "team_pts": 110,
        "opp_pts": 100,
        "team_pace": 100.0,
        "opp_pace": 99.0,
        "team_off_rating": 112.0,
        "team_def_rating": 108.0,
        "opp_def_rating": 110.0,
        "game_total": 224.5,
        "player_team_spread": -4.5,
        "is_home": 1,
        "is_holdout": False,
        "start_position": "G",
    }
    base.update(overrides)
    return base


def _season_slate(season: str, start: str, n_games: int = 12) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    specs = (
        (1, 10, 20, 1, 30.0, 18, 14, 0.26, "G", "BOS vs. NYK"),
        (2, 10, 20, 1, 28.0, 16, 13, 0.24, "F", "BOS vs. NYK"),
        (3, 10, 20, 1, 26.0, 12, 11, 0.20, "C", "BOS vs. NYK"),
        (4, 10, 20, 1, 24.0, 11, 10, 0.18, "G", "BOS vs. NYK"),
        (5, 10, 20, 1, 22.0, 9, 9, 0.16, "F", "BOS vs. NYK"),
        (6, 10, 20, 1, 16.0, 6, 6, 0.12, "", "BOS vs. NYK"),
        (7, 20, 10, 0, 29.0, 17, 13, 0.25, "G", "NYK @ BOS"),
        (8, 20, 10, 0, 27.0, 14, 12, 0.22, "F", "NYK @ BOS"),
        (9, 20, 10, 0, 25.0, 13, 11, 0.20, "C", "NYK @ BOS"),
        (11, 20, 10, 0, 23.0, 10, 9, 0.17, "G", "NYK @ BOS"),
        (12, 20, 10, 0, 21.0, 8, 8, 0.15, "F", "NYK @ BOS"),
        (13, 20, 10, 0, 15.0, 5, 5, 0.11, "", "NYK @ BOS"),
    )
    for index, date in enumerate(dates):
        game_id = f"{season}-{index:03d}"
        for (
            player_id,
            team_id,
            opp_id,
            is_home,
            mins,
            pts,
            fga,
            usg,
            start_pos,
            matchup,
        ) in specs:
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
                    pts=pts + (index % 3),
                    fga=fga,
                    usg_pct=usg,
                    tchs=20 + fga,
                    is_home=is_home,
                    start_position=start_pos,
                    team_pts=110 if team_id == 10 else 100,
                    opp_pts=100 if team_id == 10 else 110,
                    team_off_rating=114.0 if team_id == 10 else 108.0,
                    team_def_rating=107.0 if team_id == 10 else 111.0,
                    opp_def_rating=111.0 if team_id == 10 else 107.0,
                    player_team_spread=-4.5 if team_id == 10 else 4.5,
                )
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def test_rate_sets_keep_05_features_and_add_one_group() -> None:
    assert RATE_BASE_FEATURES == RATE_FEATURES
    sets = rate_sets()
    assert sets["rate05"] == RATE_BASE_FEATURES
    for name, group in (
        ("A", RATE_GROUP_A),
        ("B", RATE_GROUP_B),
        ("C", RATE_GROUP_C),
        ("D", RATE_GROUP_D),
        ("E", RATE_GROUP_E),
    ):
        assert sets[name] == (*RATE_BASE_FEATURES, *group)
        assert set(RATE_BASE_FEATURES).isdisjoint(group)
    assert sets["all"] == (
        *RATE_BASE_FEATURES,
        *RATE_GROUP_A,
        *RATE_GROUP_B,
        *RATE_GROUP_C,
        *RATE_GROUP_D,
        *RATE_GROUP_E,
    )


def test_own_results_do_not_enter_own_lagged_rate_features() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=12)
    featured = add_rate_features(frame)
    target = featured.sort_values(["player_id", "game_date", "game_id"]).iloc[-1]
    mutated = frame.copy()
    mask = mutated["player_id"].eq(target["player_id"]) & mutated["game_id"].eq(
        target["game_id"]
    )
    mutated.loc[mask, ["minutes", "pts", "fga", "fg3_a", "fta", "usg_pct", "tchs"]] = [
        3.0,
        0,
        1,
        0,
        0,
        0.01,
        2,
    ]
    after = add_rate_features(mutated)
    left = featured.loc[
        featured["player_id"].eq(target["player_id"])
        & featured["game_id"].eq(target["game_id"]),
        list(RATE_OWN_LAGGED),
    ].reset_index(drop=True)
    right = after.loc[
        after["player_id"].eq(target["player_id"])
        & after["game_id"].eq(target["game_id"]),
        list(RATE_OWN_LAGGED),
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_group_e_uses_who_appeared_and_is_zero_when_starters_play() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=12)
    featured = add_rate_features(frame)
    last_game = featured["game_id"].iloc[-1]
    teammates = featured.loc[
        featured["game_id"].eq(last_game) & featured["team_id"].eq(10)
    ]
    assert teammates["rate_out_starter_usg"].eq(0.0).all()
    assert teammates["rate_out_starter_fga_per_min"].eq(0.0).all()

    sitting = frame.loc[
        ~(frame["game_id"].eq(last_game) & frame["player_id"].eq(1))
    ].copy()
    after = add_rate_features(sitting)
    out_rows = after.loc[after["game_id"].eq(last_game) & after["team_id"].eq(10)]
    assert out_rows["rate_out_starter_usg"].gt(0.0).all()
    assert out_rows["rate_out_starter_fga_per_min"].gt(0.0).all()
    stayed = after.loc[after["game_id"].eq(last_game) & after["team_id"].eq(20)]
    assert stayed["rate_out_starter_usg"].eq(0.0).all()


def test_group_e_reads_prior_usage_of_the_missing_starter() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=12)
    last_game = frame["game_id"].iloc[-1]
    sitting = frame.loc[
        ~(frame["game_id"].eq(last_game) & frame["player_id"].eq(1))
    ].copy()
    before = add_rate_features(sitting)
    changed = sitting.copy()
    prior = changed["player_id"].eq(1)
    changed.loc[prior, "usg_pct"] = 0.40
    changed.loc[prior, "fga"] = 22
    after = add_rate_features(changed)
    left = before.loc[
        before["game_id"].eq(last_game) & before["player_id"].eq(2),
        list(RATE_GROUP_E),
    ].reset_index(drop=True)
    right = after.loc[
        after["game_id"].eq(last_game) & after["player_id"].eq(2),
        list(RATE_GROUP_E),
    ].reset_index(drop=True)
    assert not left.equals(right)


def test_nullable_player_ids_still_build_group_e() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=12)
    frame["player_id"] = frame["player_id"].astype("Int64")
    frame["team_id"] = frame["team_id"].astype("Int64")
    frame["opp_team_id"] = frame["opp_team_id"].astype("Int64")
    featured = add_rate_features(frame)
    assert featured["rate_out_starter_usg"].notna().all()


def test_rate_history_keeps_rows_and_modeling_frame_refuses_holdout() -> None:
    frame = add_linear_features(_season_slate("2023-24", "2023-10-24", n_games=12))
    featured = add_rate_features(frame)
    assert len(featured) == len(frame)
    leaked = pd.concat(
        [frame, _season_slate("2025-26", "2025-10-21", n_games=2)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        modeling_frame(leaked)
    assert "2025-26" in HOLDOUT_SEASONS


def test_notebook_setup_imports_rate_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.rate import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.rate")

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
        assert "points.common.rate" not in text
        assert "05d_rate" not in text
        assert "RATE_GROUP_A" not in text
