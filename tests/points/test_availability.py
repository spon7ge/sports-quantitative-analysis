"""Availability features stay lagged, prior-only, and leave 05/05b alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from points.common.availability import (
    AVAIL_GROUP_A,
    AVAIL_GROUP_B,
    AVAIL_GROUP_C,
    AVAIL_GROUP_D,
    AVAIL_GROUP_E,
    AVAIL_TONIGHT_FEATURES,
    add_availability_features,
    availability_sets,
    prior_only_roster,
    starter_out_group,
)
from points.common.data import HOLDOUT_SEASONS
from points.common.features import (
    MINUTES_FEATURES,
    MODEL_FEATURES,
    RATE_FEATURES,
    STARTER_TONIGHT_FEATURES,
    add_linear_features,
    add_starter_features,
)
from points.common.splits import modeling_frame

NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05c_availability.ipynb"
STARTERS_NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05b_starters.ipynb"
LINEAR_NOTEBOOK = Path(__file__).resolve().parents[2] / "points" / "05_linear.ipynb"

OWN_RESULT_COLS = (
    "starter_rank",
    "min_avg_lN",
    "min_ewm_hl_10",
    "min_p80_10",
    "min_p80_minus_p20_10",
    "player_days_since_appearance",
    "player_appearances_prev_7d",
    "min_mean_vs_opp",
    "games_vs_opp",
    "starter_min_missing_teammates",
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


def _appearance_log() -> pd.DataFrame:
    """Two teams, missing appearances, and one player who later returns."""
    dates = pd.date_range("2023-10-24", periods=8, freq="2D")
    rows = []
    # Team 10: five regulars plus a sixth who sits game 3, and a returner.
    team10 = (
        (1, "G", 32.0),
        (2, "F", 30.0),
        (3, "C", 28.0),
        (4, "G", 26.0),
        (5, "F", 24.0),
        (6, "", 12.0),
    )
    team20 = (
        (11, "G", 31.0),
        (12, "F", 29.0),
        (13, "C", 27.0),
        (14, "G", 18.0),
        (15, "", 14.0),
    )
    for index, date in enumerate(dates):
        game_id = f"2023-24-{index:03d}"
        for player_id, start, mins in team10:
            if player_id == 5 and index == 3:
                continue
            rows.append(
                _row(
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=10,
                    opp_team_id=20,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=mins,
                    start_position=start,
                    is_home=1,
                    matchup="BOS vs. NYK",
                )
            )
        # Player 7 appears in game 0, misses games 1-2, returns in game 3.
        if index in {0, 3, 4, 5, 6, 7}:
            rows.append(
                _row(
                    player_id=7,
                    player_name="P7",
                    team_id=10,
                    opp_team_id=20,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=22.0,
                    start_position="C" if index == 0 else "",
                    is_home=1,
                    matchup="BOS vs. NYK",
                )
            )
        for player_id, start, mins in team20:
            rows.append(
                _row(
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=20,
                    opp_team_id=10,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=mins,
                    start_position=start,
                    is_home=0,
                    matchup="NYK @ BOS",
                    team_pts=100,
                    opp_pts=110,
                    team_pace=98.0,
                )
            )
    frame = pd.DataFrame(rows)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


def _season_slate(season: str, start: str, n_games: int = 14) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_games, freq="2D")
    rows = []
    specs = (
        (1, 10, 20, 1, 22.0, 10, "BOS vs. NYK", "G"),
        (2, 10, 20, 1, 18.0, 12, "BOS vs. NYK", "F"),
        (3, 20, 10, 0, 16.0, 8, "NYK @ BOS", "C"),
        (4, 20, 10, 0, 24.0, 16, "NYK @ BOS", ""),
    )
    for index, date in enumerate(dates):
        game_id = f"{season}-{index:03d}"
        for player_id, team_id, opp_id, is_home, mins, pts, matchup, start_pos in specs:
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
                    start_position=start_pos,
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


def test_05_and_05b_feature_definitions_stay_locked() -> None:
    assert MODEL_FEATURES == (
        "form_ppm",
        "minutes_trend",
        "opp_pts_allowed",
        "opp_pace",
        "season_ppm",
        "season_minutes",
    )
    assert MINUTES_FEATURES[0] == "season_minutes"
    assert RATE_FEATURES[-1] == "is_home"
    assert STARTER_TONIGHT_FEATURES[-2:] == (
        "started_tonight",
        "tonight_start_x_new",
    )
    assert AVAIL_TONIGHT_FEATURES == STARTER_TONIGHT_FEATURES


def test_availability_groups_use_new_set_names() -> None:
    assert AVAIL_GROUP_A == ("starter_rank", "min_avg_lN")
    assert AVAIL_GROUP_B == (
        "starter_min_missing_teammates",
        "total_stars_active",
    )
    assert AVAIL_GROUP_C == (
        "min_ewm_hl_10",
        "min_p80_10",
        "min_p80_minus_p20_10",
    )
    assert AVAIL_GROUP_D == (
        "player_days_since_appearance",
        "player_appearances_prev_7d",
    )
    assert AVAIL_GROUP_E == ("min_mean_vs_opp", "games_vs_opp")
    sets = availability_sets()
    assert list(sets) == ["tonight", "A", "B", "C", "D", "E", "all"]
    assert sets["tonight"] == AVAIL_TONIGHT_FEATURES
    assert sets["A"] == (*AVAIL_TONIGHT_FEATURES, *AVAIL_GROUP_A)
    assert sets["all"] == (
        *AVAIL_TONIGHT_FEATURES,
        *AVAIL_GROUP_A,
        *AVAIL_GROUP_B,
        *AVAIL_GROUP_C,
        *AVAIL_GROUP_D,
        *AVAIL_GROUP_E,
    )


def test_availability_features_do_not_drop_modeling_rows() -> None:
    frame = _multi_season_frame()
    ready = modeling_frame(frame)
    featured = add_availability_features(
        add_starter_features(add_linear_features(frame))
    )
    cols = [
        *AVAIL_GROUP_A,
        *AVAIL_GROUP_B,
        *AVAIL_GROUP_C,
        *AVAIL_GROUP_D,
        *AVAIL_GROUP_E,
    ]
    aligned = ready.merge(
        featured.loc[:, ["game_id", "player_id", *cols]],
        on=["game_id", "player_id"],
        how="left",
    )
    assert len(aligned) == len(ready)
    assert set(cols).issubset(aligned.columns)


def test_own_result_never_enters_own_features() -> None:
    frame = _appearance_log()
    featured = add_availability_features(frame)
    target = featured.loc[
        featured["player_id"].eq(1) & featured["game_id"].eq("2023-24-007")
    ].iloc[0]
    mutated = frame.copy()
    mask = mutated["player_id"].eq(1) & mutated["game_id"].eq("2023-24-007")
    mutated.loc[mask, ["minutes", "pts", "start_position"]] = [4.0, 1, ""]
    mutated_features = add_availability_features(mutated)
    changed = mutated_features.loc[
        mutated_features["player_id"].eq(1)
        & mutated_features["game_id"].eq("2023-24-007")
    ].iloc[0]
    pd.testing.assert_series_equal(
        target.loc[list(OWN_RESULT_COLS)],
        changed.loc[list(OWN_RESULT_COLS)],
        check_names=False,
    )


def test_group_b_uses_who_played_and_excludes_own_absence() -> None:
    frame = _appearance_log()
    featured = add_availability_features(frame)
    missed = featured.loc[
        featured["team_id"].eq(10) & featured["game_id"].eq("2023-24-003")
    ]
    assert missed["starter_min_missing_teammates"].nunique() == 1
    present = featured.loc[
        featured["team_id"].eq(10) & featured["game_id"].eq("2023-24-004")
    ]
    assert float(missed["starter_min_missing_teammates"].iloc[0]) > float(
        present["starter_min_missing_teammates"].iloc[0]
    )
    # A teammate sitting changes B. The modeled player's own minutes do not.
    mutated = frame.copy()
    mutated.loc[
        mutated["player_id"].eq(1) & mutated["game_id"].eq("2023-24-003"),
        "minutes",
    ] = 8.0
    mutated_features = add_availability_features(mutated)
    left = featured.loc[
        featured["player_id"].eq(1) & featured["game_id"].eq("2023-24-003"),
        "starter_min_missing_teammates",
    ]
    right = mutated_features.loc[
        mutated_features["player_id"].eq(1)
        & mutated_features["game_id"].eq("2023-24-003"),
        "starter_min_missing_teammates",
    ]
    pd.testing.assert_series_equal(left, right, check_names=False)


def test_prior_only_roster_keeps_a_player_who_later_returns() -> None:
    frame = _appearance_log()
    roster = prior_only_roster(frame)
    # Game 1 is after player 7's first appearance and before the return.
    # A last-game-of-season window would drop player 7 until the return,
    # which uses future information. The prior-only rule keeps 7.
    game1 = roster.loc[
        roster["team_id"].eq(10) & roster["game_id"].eq("2023-24-001")
    ]
    assert 7 in set(game1["player_id"])
    later_exit = frame.loc[
        ~(
            frame["player_id"].eq(7)
            & frame["game_id"].isin(
                [
                    "2023-24-003",
                    "2023-24-004",
                    "2023-24-005",
                    "2023-24-006",
                    "2023-24-007",
                ]
            )
        )
    ].copy()
    later_roster = prior_only_roster(later_exit)
    later_game1 = later_roster.loc[
        later_roster["team_id"].eq(10) & later_roster["game_id"].eq("2023-24-001")
    ]
    assert 7 in set(later_game1["player_id"])


def test_traded_player_leaves_the_old_roster_only_after_the_new_team_game() -> None:
    frame = _appearance_log()
    trade = frame.copy()
    mask = trade["player_id"].eq(7) & trade["game_id"].ge("2023-24-003")
    trade.loc[mask, ["team_id", "opp_team_id", "is_home", "matchup"]] = [
        20,
        10,
        0,
        "NYK @ BOS",
    ]
    roster = prior_only_roster(trade)
    before = roster.loc[
        roster["team_id"].eq(10) & roster["game_id"].eq("2023-24-002")
    ]
    after = roster.loc[
        roster["team_id"].eq(10) & roster["game_id"].eq("2023-24-004")
    ]
    assert 7 in set(before["player_id"])
    assert 7 not in set(after["player_id"])
    new_team = roster.loc[
        roster["team_id"].eq(20) & roster["game_id"].eq("2023-24-004")
    ]
    assert 7 in set(new_team["player_id"])


def test_lagged_minutes_shape_and_opponent_history() -> None:
    frame = pd.DataFrame(
        [
            _row(game_id="g1", game_date="2023-10-24", minutes=10.0, opp_team_id=20),
            _row(game_id="g2", game_date="2023-10-26", minutes=20.0, opp_team_id=30),
            _row(game_id="g3", game_date="2023-10-28", minutes=30.0, opp_team_id=20),
            _row(game_id="g4", game_date="2023-10-30", minutes=40.0, opp_team_id=20),
            _row(game_id="g5", game_date="2023-11-01", minutes=100.0, opp_team_id=20),
            _row(game_id="g6", game_date="2023-11-03", minutes=32.0, opp_team_id=20),
        ]
    )
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    featured = add_availability_features(frame).set_index("game_id")
    assert featured.loc["g2", "player_days_since_appearance"] == 2
    assert featured.loc["g2", "player_appearances_prev_7d"] == 1
    assert featured.loc["g3", "min_mean_vs_opp"] == pytest.approx(10.0)
    assert featured.loc["g3", "games_vs_opp"] == pytest.approx(1.0)
    assert featured.loc["g4", "min_mean_vs_opp"] == pytest.approx(20.0)
    assert featured.loc["g4", "games_vs_opp"] == pytest.approx(2.0)
    assert pd.isna(featured.loc["g1", "min_ewm_hl_10"])
    row = featured.loc["g6"]
    assert row["min_p80_10"] == pytest.approx(52.0)
    assert row["min_p80_minus_p20_10"] == pytest.approx(34.0)


def test_starter_out_group_labels_team_games() -> None:
    frame = pd.DataFrame({"main_starters_out": [0.0, 1.0, 2.0, pd.NA]})
    groups = starter_out_group(frame)
    assert groups.tolist()[:3] == ["no_starter_out", "starter_out", "starter_out"]
    assert pd.isna(groups.iloc[3])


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


def test_notebook_setup_imports_availability_from_points_directory() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    setup_sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        setup_sources.append(source)
        if "from points.common.availability import" in source:
            break
    else:
        raise AssertionError("setup cell does not import points.common.availability")

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(setup_sources)],
        cwd=NOTEBOOK.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_05_and_05b_notebooks_are_left_unchanged() -> None:
    starters = STARTERS_NOTEBOOK.read_text()
    linear = LINEAR_NOTEBOOK.read_text()
    assert "AVAIL_GROUP_A" not in starters
    assert "add_availability_features" not in starters
    assert "05c_availability" not in starters
    assert "AVAIL_GROUP_A" not in linear
    assert "add_availability_features" not in linear
