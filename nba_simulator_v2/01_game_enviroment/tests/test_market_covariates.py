"""Pregame market covariates. Lines are inputs; nothing here places a bet."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from l1env.config import PaceModelConfig
from l1env.market_covariates import LINE_SOURCES, attach_market_lines, game_feature_frame
from l1env.pace_model import _game_features
from l1env.possession_state_config import PossessionStateConfig


def test_market_modules_do_not_import_stage0_or_pymc():
    import l1env.market_covariates as market
    import l1env.possession_state_config as cfg

    source = inspect.getsource(market) + inspect.getsource(cfg)
    assert "00_game_state" not in source
    assert "pymc" not in source


def test_possession_state_defaults_leave_the_pace_sampler_alone():
    pace = PaceModelConfig()
    state = PossessionStateConfig()
    assert pace.use_market_total is False
    assert state.use_market_lines is True
    assert state.sigma_game == 0.025
    assert state.sigma_eps == 0.02
    assert state.shrink_k == 10.0
    assert state.league_ppg_fallback == 112.0
    assert state.total_ref == 225.0
    assert state.min_possessions == 70
    assert state.max_possessions == 130
    assert set(LINE_SOURCES) == {"pinnacle", "rotowire", "proxy_line"}


def test_game_features_without_market_total_stay_league_only():
    frame = pd.DataFrame({"league_pace": [99.0, 101.0], "game_total": [220.0, 230.0]})
    old = _game_features(frame, PaceModelConfig(), total_ref=225.0)
    new = game_feature_frame(frame, PossessionStateConfig(use_market_lines=False))
    assert list(old.columns) == ["x_league"]
    pd.testing.assert_frame_equal(new.reset_index(drop=True), old.reset_index(drop=True))


def test_game_feature_frame_scales_total_and_spread():
    games = pd.DataFrame(
        {
            "league_pace": [100.0, 110.0],
            "devig_total": [225.0, 220.0],
            "abs_spread": [0.0, 7.5],
            "line_source": ["pinnacle", "rotowire"],
        }
    )
    features = game_feature_frame(games, PossessionStateConfig(total_ref=225.0))
    assert list(features.columns) == ["x_league", "x_total", "x_abs_spread"]
    assert features["x_league"].tolist() == pytest.approx([0.0, np.log(1.1)])
    assert features["x_total"].tolist() == pytest.approx([0.0, np.log(220.0 / 225.0)])
    assert features["x_abs_spread"].tolist() == pytest.approx([0.0, 0.75])


def test_missing_market_fields_raise_only_when_the_flag_is_on():
    games = pd.DataFrame({"league_pace": [100.0]})
    with pytest.raises(ValueError, match="devig_total"):
        game_feature_frame(games, PossessionStateConfig(use_market_lines=True))
    quiet = game_feature_frame(games, PossessionStateConfig(use_market_lines=False))
    assert list(quiet.columns) == ["x_league"]


def test_rotowire_columns_are_never_labeled_pinnacle():
    games = pd.DataFrame(
        {
            "league_pace": [100.0, 100.0],
            "game_total": [228.5, 214.0],
            "player_team_spread": [-6.5, np.nan],
            "home_spread": [-9.0, -3.5],
            "team_spread": [1.0, 8.0],
        }
    )
    original = games.copy()
    attached = attach_market_lines(games)
    pd.testing.assert_frame_equal(games, original)
    assert attached["line_source"].tolist() == ["rotowire", "rotowire"]
    assert attached["devig_total"].tolist() == pytest.approx([228.5, 214.0])
    # player_team_spread wins when it is finite; otherwise home_spread, then team_spread.
    assert attached["abs_spread"].tolist() == pytest.approx([6.5, 3.5])
    assert set(attached["line_source"]) <= {"pinnacle", "rotowire", "proxy_line"}
    assert "pinnacle" not in set(attached["line_source"])


def test_team_spread_alone_maps_to_rotowire():
    games = pd.DataFrame({"game_total": [215.5], "team_spread": [-8.0], "league_pace": [100.0]})
    attached = attach_market_lines(games)
    assert attached.loc[0, "line_source"] == "rotowire"
    assert attached.loc[0, "devig_total"] == pytest.approx(215.5)
    assert attached.loc[0, "abs_spread"] == pytest.approx(8.0)


def test_pinnacle_rows_pass_through_and_incomplete_pinnacle_raises():
    games = pd.DataFrame(
        {
            "game_total": [999.0],
            "home_spread": [-20.0],
            "devig_total": [230.0],
            "abs_spread": [4.5],
            "line_source": ["pinnacle"],
            "league_pace": [100.0],
        }
    )
    attached = attach_market_lines(games)
    assert attached.loc[0, "line_source"] == "pinnacle"
    assert attached.loc[0, "devig_total"] == pytest.approx(230.0)
    assert attached.loc[0, "abs_spread"] == pytest.approx(4.5)

    broken = games.drop(columns=["devig_total"])
    with pytest.raises(ValueError, match="pinnacle"):
        attach_market_lines(broken)


def test_invalid_line_source_raises():
    games = pd.DataFrame(
        {
            "devig_total": [220.0],
            "abs_spread": [3.0],
            "line_source": ["draftkings"],
            "league_pace": [100.0],
        }
    )
    with pytest.raises(ValueError, match="line_source"):
        attach_market_lines(games)


def test_proxy_uses_only_earlier_team_games_and_the_stated_shrinkage():
    games = pd.DataFrame(
        [
            {
                "game_id": "same-day-a",
                "game_date": "2024-01-01",
                "home_team_id": 1,
                "away_team_id": 2,
                "home_points": 120,
                "away_points": 100,
                "league_pace": 100.0,
            },
            {
                "game_id": "same-day-b",
                "game_date": "2024-01-01",
                "home_team_id": 3,
                "away_team_id": 4,
                "home_points": 150,
                "away_points": 60,
                "league_pace": 100.0,
            },
            {
                "game_id": "later",
                "game_date": "2024-01-05",
                "home_team_id": 1,
                "away_team_id": 2,
                "home_points": 80,
                "away_points": 90,
                "league_pace": 100.0,
            },
        ]
    )
    attached = attach_market_lines(games)

    opening = attached[attached["game_id"].isin(["same-day-a", "same-day-b"])]
    assert opening["line_source"].tolist() == ["proxy_line", "proxy_line"]
    assert opening["devig_total"].tolist() == pytest.approx([224.0, 224.0])
    assert opening["abs_spread"].tolist() == pytest.approx([0.0, 0.0])

    later = attached[attached["game_id"].eq("later")].iloc[0]
    # League points use every team-game before the date, including teams 3 and 4.
    # This game's own 80-90, and anything on 2024-01-05, stays out.
    league = (120.0 + 100.0 + 150.0 + 60.0) / 4.0
    k = 10.0
    home_net = (120.0 - 100.0) / (1.0 + k)
    away_net = (100.0 - 120.0) / (1.0 + k)
    home_pf = (120.0 + k * league) / (1.0 + k)
    away_pf = (100.0 + k * league) / (1.0 + k)
    assert later["line_source"] == "proxy_line"
    assert later["devig_total"] == pytest.approx(home_pf + away_pf)
    assert later["abs_spread"] == pytest.approx(abs(-(home_net - away_net)))


def test_proxy_history_frame_matches_the_multi_game_shrinkage():
    history = pd.DataFrame(
        [
            {"team_id": 1, "game_date": "2024-01-01", "points_for": 120, "points_against": 100},
            {"team_id": 2, "game_date": "2024-01-01", "points_for": 100, "points_against": 120},
            {"team_id": 1, "game_date": "2024-01-05", "points_for": 110, "points_against": 90},
            {"team_id": 3, "game_date": "2024-01-05", "points_for": 90, "points_against": 110},
            # Same-day and future rows must not enter the 2024-01-10 line.
            {"team_id": 1, "game_date": "2024-01-10", "points_for": 150, "points_against": 80},
            {"team_id": 2, "game_date": "2024-01-10", "points_for": 80, "points_against": 150},
            {"team_id": 1, "game_date": "2024-01-12", "points_for": 70, "points_against": 140},
            {"team_id": 2, "game_date": "2024-01-12", "points_for": 140, "points_against": 70},
        ]
    )
    games = pd.DataFrame(
        [
            {
                "game_date": "2024-01-10",
                "home_team_id": 1,
                "away_team_id": 2,
                "home_points": 150,
                "away_points": 80,
                "league_pace": 100.0,
            }
        ]
    )
    attached = attach_market_lines(games, team_games=history)
    league = (120.0 + 100.0 + 110.0 + 90.0) / 4.0
    k = 10.0
    home_net = ((120.0 - 100.0) + (110.0 - 90.0)) / (2.0 + k)
    away_net = (100.0 - 120.0) / (1.0 + k)
    home_pf = (120.0 + 110.0 + k * league) / (2.0 + k)
    away_pf = (100.0 + k * league) / (1.0 + k)
    assert attached.loc[0, "line_source"] == "proxy_line"
    assert attached.loc[0, "devig_total"] == pytest.approx(home_pf + away_pf)
    assert attached.loc[0, "abs_spread"] == pytest.approx(abs(home_net - away_net))
    assert league == pytest.approx(105.0)


def test_team_with_no_prior_games_uses_zero_net_and_league_points():
    history = pd.DataFrame(
        [
            {"team_id": 3, "game_date": "2024-01-01", "points_for": 100, "points_against": 90},
            {"team_id": 5, "game_date": "2024-01-01", "points_for": 90, "points_against": 100},
        ]
    )
    games = pd.DataFrame(
        [{"game_date": "2024-01-08", "home_team_id": 1, "away_team_id": 2, "league_pace": 99.0}]
    )
    attached = attach_market_lines(games, team_games=history)
    league = (100.0 + 90.0) / 2.0
    assert attached.loc[0, "line_source"] == "proxy_line"
    assert attached.loc[0, "devig_total"] == pytest.approx(2.0 * league)
    assert attached.loc[0, "abs_spread"] == pytest.approx(0.0)


def test_no_history_at_all_uses_the_112_fallback():
    games = pd.DataFrame(
        [{"game_date": "2024-02-01", "home_team_id": 9, "away_team_id": 8, "league_pace": 100.0}]
    )
    attached = attach_market_lines(games)
    assert attached.loc[0, "devig_total"] == pytest.approx(224.0)
    assert attached.loc[0, "abs_spread"] == pytest.approx(0.0)
    assert attached.loc[0, "line_source"] == "proxy_line"


def test_rotowire_row_is_not_replaced_by_the_proxy():
    games = pd.DataFrame(
        [
            {
                "game_date": "2024-01-01",
                "home_team_id": 1,
                "away_team_id": 2,
                "home_points": 140,
                "away_points": 90,
                "game_total": 230.5,
                "home_spread": -5.5,
                "league_pace": 100.0,
            },
            {
                "game_date": "2024-01-03",
                "home_team_id": 1,
                "away_team_id": 2,
                "league_pace": 100.0,
            },
        ]
    )
    attached = attach_market_lines(games)
    assert attached.loc[0, "line_source"] == "rotowire"
    assert attached.loc[0, "devig_total"] == pytest.approx(230.5)
    assert attached.loc[1, "line_source"] == "proxy_line"
    assert attached.loc[1, "devig_total"] != pytest.approx(224.0)


def test_use_market_lines_false_does_not_attach_lines():
    games = pd.DataFrame(
        [{"game_date": "2024-01-01", "home_team_id": 1, "away_team_id": 2, "game_total": [220.0][0],
          "home_spread": -4.0, "league_pace": 100.0}]
    )
    attached = attach_market_lines(games, config=PossessionStateConfig(use_market_lines=False))
    assert "devig_total" not in attached.columns
    assert "line_source" not in attached.columns
