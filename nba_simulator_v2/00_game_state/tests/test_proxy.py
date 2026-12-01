"""Proxy lines from shrunk team-game nets. Used only with no posted line."""

from __future__ import annotations

from datetime import UTC, date, datetime
from fractions import Fraction

import pandas as pd
import pytest
from proxy_line import build_proxy_line


def _games() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "past-1",
                "game_date": date(2026, 1, 1),
                "team_id": "H",
                "points_for": 120,
                "points_against": 100,
            },
            {
                "game_id": "past-1",
                "game_date": date(2026, 1, 1),
                "team_id": "A",
                "points_for": 100,
                "points_against": 120,
            },
            {
                "game_id": "past-2",
                "game_date": date(2026, 1, 5),
                "team_id": "H",
                "points_for": 110,
                "points_against": 108,
            },
            {
                "game_id": "past-2",
                "game_date": date(2026, 1, 5),
                "team_id": "X",
                "points_for": 108,
                "points_against": 110,
            },
        ]
    )


def test_proxy_shrinks_with_k_10_and_labels_proxy_line() -> None:
    # League points before 2026-01-10: 120, 100, 110, 108. Mean = 109.5.
    # H: n=2, sum net = 22, sum points = 230
    #   net = 22/12, pf = (230 + 10*109.5)/12 = 1325/12
    # A: n=1, sum net = -20, sum points = 100
    #   net = -20/11, pf = (100 + 10*109.5)/11 = 1195/11
    out = build_proxy_line(_games(), "G-target", date(2026, 1, 10), "H", "A")
    margin = Fraction(22, 12) - Fraction(-20, 11)
    total = Fraction(1325, 12) + Fraction(1195, 11)
    assert out.game_id == "G-target"
    assert out.line_source == "proxy_line"
    assert out.line_source != "pinnacle"
    assert out.line_source != "rotowire"
    assert out.mean_margin_home == pytest.approx(float(margin))
    assert out.spread_home == pytest.approx(float(-margin))
    assert out.total_line == pytest.approx(float(total))
    assert out.mean_total == pytest.approx(float(total))
    assert out.p_home_cover == 0.5
    assert out.p_away_cover == 0.5
    assert out.p_over == 0.5
    assert out.p_under == 0.5
    assert out.margin_shifted is False
    assert out.total_shifted is False
    assert out.margin_sd == 12.5
    assert out.total_sd == 18.0 or out.total_sd == 18
    assert out.decision_ts == datetime(2026, 1, 10, tzinfo=UTC)
    assert out.snapshot_ts == datetime(2026, 1, 10, tzinfo=UTC)
    assert margin != Fraction(20 - (-20), 1)  # shrink changed the raw net gap


def test_same_date_and_future_games_are_excluded() -> None:
    base = _games()
    extra = pd.DataFrame(
        [
            {
                "game_id": "same-day",
                "game_date": date(2026, 1, 10),
                "team_id": "H",
                "points_for": 40,
                "points_against": 150,
            },
            {
                "game_id": "future",
                "game_date": date(2026, 1, 11),
                "team_id": "A",
                "points_for": 160,
                "points_against": 70,
            },
        ]
    )
    without = build_proxy_line(base, "G-target", date(2026, 1, 10), "H", "A")
    with_extra = build_proxy_line(
        pd.concat([base, extra], ignore_index=True),
        "G-target",
        date(2026, 1, 10),
        "H",
        "A",
    )
    assert with_extra.mean_margin_home == pytest.approx(without.mean_margin_home)
    assert with_extra.total_line == pytest.approx(without.total_line)


def test_no_history_uses_112_and_still_labels_proxy_line() -> None:
    empty = _games().iloc[0:0]
    out = build_proxy_line(empty, "G-cold", date(2026, 2, 1), "H", "A")
    assert out.line_source == "proxy_line"
    assert out.mean_margin_home == 0.0
    assert out.spread_home == 0.0
    assert out.total_line == 224.0
    assert out.mean_total == 224.0
    assert out.p_home_cover == 0.5
    assert out.p_over == 0.5
    assert out.margin_shifted is False
    assert out.total_shifted is False


def test_team_with_no_games_shrinks_to_league_when_others_have_history() -> None:
    # One prior team-game. League ppg is that row's points. Away has n=0.
    frame = pd.DataFrame(
        [
            {
                "game_id": "only",
                "game_date": "2026-01-02",
                "team_id": "H",
                "points_for": 130,
                "points_against": 100,
            }
        ]
    )
    out = build_proxy_line(frame, "G", date(2026, 1, 3), "H", "A")
    # home net = 30/11, home pf = (130 + 10*130)/11 = 1430/11
    # away net = 0, away pf = 130
    margin = Fraction(30, 11)
    total = Fraction(1430, 11) + 130
    assert out.mean_margin_home == pytest.approx(float(margin))
    assert out.total_line == pytest.approx(float(total))
    assert out.line_source == "proxy_line"


def test_bad_proxy_inputs_raise() -> None:
    with pytest.raises(ValueError):
        build_proxy_line(
            _games().drop(columns=["points_against"]),
            "G",
            date(2026, 1, 10),
            "H",
            "A",
        )
    bad = _games()
    bad.loc[0, "points_for"] = -1
    with pytest.raises(ValueError):
        build_proxy_line(bad, "G", date(2026, 1, 10), "H", "A")
    with pytest.raises(ValueError):
        build_proxy_line(_games(), "G", date(2026, 1, 10), "H", "H")
