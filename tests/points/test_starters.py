"""Starter features stay lagged, keep 05's names, and do not drop rows."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.data import HOLDOUT_SEASONS
from points.common.features import (
    MINUTES_FEATURES,
    MODEL_FEATURES,
    RATE_FEATURES,
    STARTER_CONTROL_FEATURES,
    STARTER_PAST_FEATURES,
    STARTER_TONIGHT_FEATURES,
    add_linear_features,
    add_starter_features,
    start_change_group,
    started_from_position,
)
from points.common.splits import modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb"
LINEAR_NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb"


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
        "start_position": "G",
    }
    base.update(overrides)
    return base


def _season_slate(
    season: str,
    start: str,
    n_games: int = 14,
    starter_pattern: tuple[str, ...] = ("G", "F", "", "C"),
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    specs = (
        (1, 10, 20, 1, 22.0, 10, "BOS vs. NYK"),
        (2, 10, 20, 1, 18.0, 12, "BOS vs. NYK"),
        (3, 20, 10, 0, 16.0, 8, "NYK @ BOS"),
        (4, 20, 10, 0, 24.0, 16, "NYK @ BOS"),
    )
    for index, date in enumerate(dates):
        game_id = f"{season}-{index:03d}"
        for player_id, team_id, opp_id, is_home, mins, pts, matchup in specs:
            start_position = starter_pattern[(player_id + index) % len(starter_pattern)]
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
                    start_position=start_position,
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
        _season_slate(season, start, n_games=14) for season, start in starts.items()
    ]
    return pd.concat(pieces, ignore_index=True)


def test_05_feature_definitions_stay_locked() -> None:
    assert MODEL_FEATURES == (
        "form_ppm",
        "minutes_trend",
        "opp_pts_allowed",
        "opp_pace",
        "season_ppm",
        "season_minutes",
    )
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


def test_starter_feature_sets_use_new_names() -> None:
    assert STARTER_CONTROL_FEATURES == (
        "season_minutes",
        "minutes_last5_mean",
        "minutes_last_game",
        "rest_days",
        "is_home",
        "abs_closing_spread",
    )
    assert "minutes_trend" not in STARTER_CONTROL_FEATURES
    assert STARTER_PAST_FEATURES[: len(STARTER_CONTROL_FEATURES)] == STARTER_CONTROL_FEATURES
    assert STARTER_PAST_FEATURES[-3:] == (
        "started_last_game",
        "start_share_last5",
        "season_start_share",
    )
    assert STARTER_TONIGHT_FEATURES[: len(STARTER_PAST_FEATURES)] == STARTER_PAST_FEATURES
    assert STARTER_TONIGHT_FEATURES[-2:] == (
        "started_tonight",
        "tonight_start_x_new",
    )


def test_started_game_is_a_nonempty_start_position() -> None:
    values = pd.Series(["G", "F", "C", "", "  ", None, "G "])
    started = started_from_position(values)
    assert started.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def test_starter_features_do_not_drop_modeling_rows() -> None:
    frame = _multi_season_frame()
    ready = modeling_frame(frame)
    featured = add_starter_features(add_linear_features(frame))
    starter_cols = [
        "started_last_game",
        "start_share_last5",
        "season_start_share",
        "started_tonight",
        "tonight_start_x_new",
    ]
    aligned = ready.merge(
        featured.loc[:, ["game_id", "player_id", *starter_cols]],
        on=["game_id", "player_id"],
        how="left",
    )
    aligned = add_linear_features(aligned)
    assert len(aligned) == len(ready)
    needed = set(STARTER_TONIGHT_FEATURES)
    assert needed.issubset(aligned.columns)
    assert aligned["start_share_last5"].notna().all()


def test_past_start_features_ignore_the_current_game() -> None:
    frame = _season_slate("2023-24", "2023-10-24", n_games=14)
    featured = add_starter_features(add_linear_features(frame))
    last = featured.iloc[-1]
    prior = featured.loc[
        featured["player_id"].eq(last["player_id"])
        & featured["game_date"].lt(last["game_date"])
    ]
    season_prior = prior.loc[prior["season_year"].eq(last["season_year"])]
    assert last["started_last_game"] == pytest.approx(
        started_from_position(pd.Series([prior.iloc[-1]["start_position"]])).iloc[0]
    )
    last5 = started_from_position(prior["start_position"].tail(5))
    assert last["start_share_last5"] == pytest.approx(float(last5.mean()))
    season_started = started_from_position(season_prior["start_position"])
    assert last["season_start_share"] == pytest.approx(float(season_started.mean()))
    mutated = frame.copy()
    mutated.loc[mutated.index[-1], ["start_position", "minutes"]] = ["", 36.0]
    mutated_features = add_starter_features(add_linear_features(mutated))
    cols = ["started_last_game", "start_share_last5", "season_start_share"]
    pd.testing.assert_series_equal(
        featured.iloc[-1][cols],
        mutated_features.iloc[-1][cols],
        check_names=False,
    )
    assert mutated_features.iloc[-1]["started_tonight"] == 0.0
    assert featured.iloc[-1]["started_tonight"] == started_from_position(
        pd.Series([frame.iloc[-1]["start_position"]])
    ).iloc[0]


def test_tonight_interaction_marks_new_starters() -> None:
    frame = pd.DataFrame(
        {
            "started_tonight": [1.0, 1.0, 0.0],
            "start_share_last5": [0.0, 1.0, 0.2],
        }
    )
    interaction = frame["started_tonight"] * (1.0 - frame["start_share_last5"])
    featured = add_starter_features(
        pd.DataFrame(
            {
                "season_year": ["2023-24"] * 6,
                "player_id": [1, 1, 1, 1, 1, 1],
                "game_id": [f"g{i}" for i in range(6)],
                "game_date": pd.date_range("2023-10-24", periods=6, freq="2D"),
                "team_id": [10] * 6,
                "minutes": [20.0] * 6,
                "start_position": ["", "", "", "", "", "G"],
                "minutes_last5_mean": [20.0] * 6,
                "last5_ppm": [0.5] * 6,
                "rest_days": [2.0] * 6,
                "season_ppm": [0.5] * 6,
                "season_minutes": [20.0] * 6,
                "player_team_spread": [-3.0] * 6,
            }
        )
    )
    last = featured.iloc[-1]
    assert last["started_tonight"] == 1.0
    assert last["start_share_last5"] == pytest.approx(0.0)
    assert last["tonight_start_x_new"] == pytest.approx(1.0)
    assert interaction.tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_start_change_group_labels_new_starters_and_newly_benched() -> None:
    frame = pd.DataFrame(
        {
            "started_tonight": [1.0, 0.0, 1.0, 0.0, 1.0],
            "started_last_game": [0.0, 1.0, 1.0, 0.0, pd.NA],
        }
    )
    groups = start_change_group(frame)
    assert groups.tolist()[:4] == [
        "new_starter",
        "newly_benched",
        "kept_start",
        "kept_bench",
    ]
    assert pd.isna(groups.iloc[4])


def test_modeling_frame_still_refuses_holdout() -> None:
    leaked = pd.concat(
        [
            _season_slate("2023-24", "2023-10-24", n_games=2),
            _season_slate("2025-26", "2025-10-21", n_games=2),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="holdout"):
        modeling_frame(leaked)
    assert "2025-26" in HOLDOUT_SEASONS


def test_notebook_setup_imports_starters_from_points_directory() -> None:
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


def test_05_notebook_is_left_unchanged() -> None:
    text = LINEAR_NOTEBOOK.read_text()
    assert "STARTER_CONTROL_FEATURES" not in text
    assert "started_tonight" not in text
