"""Starter-only tonight features, push probabilities, and market scoring."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest
from points.common.availability import add_availability_features
from points.common.data import HOLDOUT_SEASONS
from points.common.features import add_linear_features, add_starter_features
from points.common.gbm import fit_gbm_fold
from points.common.probability import over_probability
from points.common.rate import add_rate_features
from points.common.splits import modeling_frame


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
        "team_off_rating": 110.0,
        "team_def_rating": 108.0,
        "is_home": 1,
        "is_holdout": False,
        "player_team_spread": -4.5,
        "game_total": 220.5,
        "start_position": "G",
    }
    base.update(overrides)
    return base


def _starter_log() -> pd.DataFrame:
    """Usual starters, one bench scorer, and a later bench night."""
    dates = pd.date_range("2023-10-24", periods=8, freq="2D")
    team10 = (
        (1, "G", 32.0, 0.28),
        (2, "F", 30.0, 0.24),
        (3, "C", 28.0, 0.22),
        (4, "G", 26.0, 0.18),
        (5, "F", 24.0, 0.16),
        (6, "", 12.0, 0.10),
    )
    team20 = (
        (11, "G", 31.0, 0.26),
        (12, "F", 29.0, 0.23),
        (13, "C", 27.0, 0.21),
        (14, "G", 18.0, 0.14),
        (15, "", 14.0, 0.11),
    )
    rows = []
    for index, date in enumerate(dates):
        game_id = f"2023-24-{index:03d}"
        for player_id, start, mins, usg in team10:
            start_tonight = start
            minutes = mins
            # Game 6: usual starter 2 and player 5 play without starting.
            if player_id in {2, 5} and index == 6:
                start_tonight = ""
            # Game 7: player 1 is listed as starting with a tiny box score.
            if player_id == 1 and index == 7:
                minutes = 0.0
            rows.append(
                _row(
                    player_id=player_id,
                    player_name=f"P{player_id}",
                    team_id=10,
                    opp_team_id=20,
                    game_id=game_id,
                    game_date=str(date.date()),
                    minutes=minutes,
                    start_position=start_tonight,
                    usg_pct=usg,
                    pts=int(mins / 2),
                    fga=int(mins / 3) + 1,
                )
            )
        for player_id, start, mins, usg in team20:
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
                    usg_pct=usg,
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


def _featured(frame: pd.DataFrame) -> pd.DataFrame:
    from points.common.starter_only import add_starter_only_features

    history = add_linear_features(frame)
    history = add_starter_features(history)
    return add_starter_only_features(history)


def test_bench_minutes_do_not_clear_a_missing_usual_starter() -> None:
    featured = _featured(_starter_log())
    game = featured.loc[
        featured["game_id"].eq("2023-24-006") & featured["player_id"].eq(1)
    ].iloc[0]
    assert float(game["starter_min_missing_teammates"]) > 0.0
    old = add_availability_features(
        add_starter_features(add_linear_features(_starter_log()))
    )
    old_game = old.loc[
        old["game_id"].eq("2023-24-006") & old["player_id"].eq(1)
    ].iloc[0]
    assert float(old_game["starter_min_missing_teammates"]) == 0.0


def test_star_active_counts_starters_not_minutes() -> None:
    featured = _featured(_starter_log())
    started = featured.loc[
        featured["game_id"].eq("2023-24-007") & featured["team_id"].eq(10)
    ]
    # Player 1 starts with 0 minutes; stars are the top-3 by prior rank.
    assert int(started["total_stars_active"].iloc[0]) >= 1
    bench_game = featured.loc[
        featured["game_id"].eq("2023-24-006") & featured["team_id"].eq(10)
    ]
    old = add_availability_features(
        add_starter_features(add_linear_features(_starter_log()))
    )
    old_bench = old.loc[
        old["game_id"].eq("2023-24-006") & old["team_id"].eq(10)
    ]
    assert int(bench_game["total_stars_active"].iloc[0]) < int(
        old_bench["total_stars_active"].iloc[0]
    )


def test_group_e_uses_not_starting_rather_than_did_not_play() -> None:
    featured = _featured(_starter_log())
    game = featured.loc[
        featured["game_id"].eq("2023-24-006") & featured["player_id"].eq(1)
    ].iloc[0]
    assert float(game["rate_out_starter_usg"]) > 0.0
    old = add_rate_features(
        add_availability_features(
            add_starter_features(add_linear_features(_starter_log()))
        )
    )
    old_game = old.loc[
        old["game_id"].eq("2023-24-006") & old["player_id"].eq(1)
    ].iloc[0]
    assert float(old_game["rate_out_starter_usg"]) == 0.0


def test_tonight_minutes_do_not_change_starter_only_features() -> None:
    from points.common.starter_only import STARTER_ONLY_TONIGHT_FEATURES

    base = _featured(_starter_log())
    mutated = _starter_log()
    mask = mutated["game_id"].eq("2023-24-006") & mutated["player_id"].eq(5)
    mutated.loc[mask, ["minutes", "pts", "fga"]] = [40.0, 30, 20]
    changed = _featured(mutated)
    cols = [
        name
        for name in (
            "starter_min_missing_teammates",
            "total_stars_active",
            "rate_out_starter_usg",
            "rate_out_starter_fga_per_min",
            "started_tonight",
            *STARTER_ONLY_TONIGHT_FEATURES,
        )
        if name in base.columns
    ]
    left = base.loc[base["game_id"].eq("2023-24-006"), ["player_id", *cols]]
    right = changed.loc[changed["game_id"].eq("2023-24-006"), ["player_id", *cols]]
    pd.testing.assert_frame_equal(
        left.sort_values("player_id").reset_index(drop=True),
        right.sort_values("player_id").reset_index(drop=True),
        check_dtype=False,
    )


def test_start_position_can_change_tonight_availability() -> None:
    base = _featured(_starter_log())
    mutated = _starter_log()
    mask = mutated["game_id"].eq("2023-24-005") & mutated["player_id"].eq(1)
    mutated.loc[mask, "start_position"] = ""
    changed = _featured(mutated)
    left = float(
        base.loc[
            base["game_id"].eq("2023-24-005") & base["player_id"].eq(2),
            "starter_min_missing_teammates",
        ].iloc[0]
    )
    right = float(
        changed.loc[
            changed["game_id"].eq("2023-24-005") & changed["player_id"].eq(2),
            "starter_min_missing_teammates",
        ].iloc[0]
    )
    assert right > left


def test_whole_number_line_splits_over_under_and_push() -> None:
    from points.common.market_backtest import line_probabilities

    fitted = {
        "method": "empirical",
        "edges": np.array([-np.inf, np.inf]),
        "residuals": [np.array([-2.0, -0.4, 0.0, 0.6, 2.0])],
        "all_residuals": np.array([-2.0, -0.4, 0.0, 0.6, 2.0]),
    }
    pred = pd.Series([20.0])
    line = pd.Series([20.0])
    probs = line_probabilities(fitted, pred, line)
    # pred+r = 18.0, 19.6, 20.0, 20.6, 22.0
    # over if > 20.5, under if < 19.5, else push
    assert probs.loc[0, "p_over"] == pytest.approx(0.4)
    assert probs.loc[0, "p_under"] == pytest.approx(0.2)
    assert probs.loc[0, "p_push"] == pytest.approx(0.4)


def test_half_point_line_has_zero_push() -> None:
    from points.common.market_backtest import line_probabilities

    fitted = {
        "method": "empirical",
        "edges": np.array([-np.inf, np.inf]),
        "residuals": [np.array([-1.0, 0.0, 1.0])],
        "all_residuals": np.array([-1.0, 0.0, 1.0]),
    }
    probs = line_probabilities(fitted, pd.Series([20.0]), pd.Series([20.5]))
    assert probs.loc[0, "p_push"] == pytest.approx(0.0)
    assert probs.loc[0, "p_over"] + probs.loc[0, "p_under"] == pytest.approx(1.0)


def test_over_probability_source_is_unchanged() -> None:
    source = inspect.getsource(over_probability)
    assert "P(points > line)" in source
    assert "L + 0.5" not in source


def test_no_vig_and_expected_value() -> None:
    from points.common.market_backtest import (
        american_to_implied,
        expected_value,
        no_vig_over_probability,
    )

    assert american_to_implied(-110) == pytest.approx(110 / 210)
    market = no_vig_over_probability(-110, -110)
    assert market == pytest.approx(0.5)
    ev = expected_value(p_win=0.55, p_lose=0.45, price=-110)
    decimal = 1 + 100 / 110
    assert ev == pytest.approx(0.55 * (decimal - 1) - 0.45)


def test_player_game_weights_sum_to_one() -> None:
    from points.common.market_backtest import player_game_weights

    rows = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1", "g2"],
            "player_id": [1, 1, 1, 2],
            "book": ["fanduel", "pinnacle", "novig", "fanduel"],
        }
    )
    weights = player_game_weights(rows)
    assert weights.groupby([rows["game_id"], rows["player_id"]]).sum().tolist() == [
        1.0,
        1.0,
    ]
    assert weights.iloc[0] == pytest.approx(1 / 3)


def test_combined_ticket_keeps_highest_ev() -> None:
    from points.common.market_backtest import select_combined_bets

    tickets = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1"],
            "player_id": [1, 1, 1],
            "book": ["fanduel", "pinnacle", "novig"],
            "side": ["over", "over", "under"],
            "ev": [0.04, 0.06, 0.05],
            "price": [-105, -120, 110],
        }
    )
    chosen = select_combined_bets(tickets, threshold=0.03)
    assert len(chosen) == 1
    assert chosen.iloc[0]["book"] == "pinnacle"
    assert chosen.iloc[0]["ev"] == pytest.approx(0.06)


def test_existing_holdout_guards_still_refuse_closed_seasons() -> None:
    holdout = pd.DataFrame(
        {
            "season_year": ["2025-26"],
            "game_date": [pd.Timestamp("2025-10-21")],
            "game_id": ["0022500001"],
            "player_id": [1],
            "team_id": [10],
            "minutes": [30.0],
            "pts": [20],
        }
    )
    with pytest.raises(ValueError, match="holdout"):
        modeling_frame(holdout)
    fold = holdout.assign(split="train", fold_id="2026-27")
    with pytest.raises(ValueError, match="holdout"):
        fit_gbm_fold(fold, features=["season_minutes"], target="minutes")
    assert "2025-26" in HOLDOUT_SEASONS
    assert "2026-27" in HOLDOUT_SEASONS
