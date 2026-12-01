"""Pregame minute targets use the market spread and total, not a sampled margin."""

from __future__ import annotations

import numpy as np
import pytest

from minutes_gbm.config import MAX_MINUTES
from minutes_gbm.pregame_targets import minute_target_distribution
from pregame_config import OPEN_DECISION_DEFAULT, P_DNP_FLOOR


def _row(**overrides) -> dict:
    row = {
        "min_last": 32.0,
        "spread": 14.0,
        "abs_spread": 14.0,
        "game_total": 210.0,
        "player_team_spread": 14.0,
    }
    row.update(overrides)
    return row


def test_market_means_replace_the_row_spread_before_prediction():
    seen = {}

    def model(frame):
        seen["spread"] = float(frame["spread"].iloc[0])
        seen["abs_spread"] = float(frame["abs_spread"].iloc[0])
        seen["game_total"] = float(frame["game_total"].iloc[0])
        seen["player_team_spread"] = float(frame["player_team_spread"].iloc[0])
        return [18.0, 24.0, 30.0, 35.0, 40.0]

    original = _row()
    result = minute_target_distribution(
        original,
        market_spread=-6.5,
        market_total=227.5,
        line_source="pinnacle",
        availability_source="report",
        model=model,
    )

    assert seen == {
        "spread": -6.5,
        "abs_spread": 6.5,
        "game_total": 227.5,
        "player_team_spread": 14.0,
    }
    assert original["spread"] == 14.0
    assert result["quantiles"] == {
        "q10": 18.0,
        "q25": 24.0,
        "q50": 30.0,
        "q75": 35.0,
        "q90": 40.0,
    }
    assert result["line_source"] == "pinnacle"
    assert result["availability_source"] == "report"
    assert result["p_dnp"] == 0.0
    assert result["open_decision"] == OPEN_DECISION_DEFAULT
    assert result["scales_template_for_blowout"] is False


def test_booster_list_uses_predict_quantiles_on_the_market_row():
    seen = []

    class _Level:
        def __init__(self, value: float) -> None:
            self.value = value

        def predict(self, features):
            seen.append(np.asarray(features, dtype=float).copy())
            return np.full(len(features), self.value)

    result = minute_target_distribution(
        _row(),
        market_spread=-3.0,
        market_total=220.0,
        line_source="rotowire",
        availability_source="oracle_availability",
        model=[_Level(-5.0), _Level(90.0), _Level(20.0), _Level(30.0), _Level(40.0)],
    )

    assert seen[0][0, 1] == pytest.approx(-3.0)
    assert seen[0][0, 2] == pytest.approx(3.0)
    assert seen[0][0, 3] == pytest.approx(220.0)
    assert result["quantiles"]["q10"] == pytest.approx(0.0)
    assert result["quantiles"]["q90"] == pytest.approx(MAX_MINUTES)
    assert result["line_source"] == "rotowire"
    ordered = [result["quantiles"][name] for name in ("q10", "q25", "q50", "q75", "q90")]
    assert ordered == sorted(ordered)


def test_out_player_is_a_certain_zero_and_is_not_scored():
    def model(frame):
        raise AssertionError("an out player is not sent to the quantile model")

    result = minute_target_distribution(
        _row(),
        market_spread=-6.5,
        market_total=227.5,
        line_source="proxy_line",
        availability_source="report",
        model=model,
        available=False,
        p_dnp=0.0,
    )

    assert result["p_dnp"] == 1.0
    assert result["p0"] == 1.0
    assert result["quantiles"] == {name: 0.0 for name in ("q10", "q25", "q50", "q75", "q90")}
    assert result["availability_source"] == "report"


@pytest.mark.parametrize("line_source", ["pinnacle", "rotowire", "proxy_line"])
@pytest.mark.parametrize("availability_source", ["oracle_availability", "report"])
def test_accepted_sources_are_echoed(line_source, availability_source):
    result = minute_target_distribution(
        _row(),
        -1.0,
        215.0,
        line_source,
        availability_source,
        model=lambda frame: [10.0, 20.0, 30.0, 36.0, 42.0],
    )
    assert result["line_source"] == line_source
    assert result["availability_source"] == availability_source
    assert result["availability_source"] in {"oracle_availability", "report"}


@pytest.mark.parametrize("line_source", ["Pinnacle", "historical", "sampled"])
def test_unknown_line_source_raises(line_source):
    with pytest.raises(ValueError, match="line_source"):
        minute_target_distribution(
            _row(),
            -1.0,
            215.0,
            line_source,
            "report",
            model=lambda frame: [10.0, 20.0, 30.0, 36.0, 42.0],
        )


def test_unknown_availability_source_raises():
    with pytest.raises(ValueError, match="availability_source"):
        minute_target_distribution(
            _row(),
            -1.0,
            215.0,
            "rotowire",
            "box_score",
            model=lambda frame: [10.0, 20.0, 30.0, 36.0, 42.0],
        )


def test_positive_q10_has_no_dnp_mass_unless_the_caller_supplies_it():
    def model(frame):
        return [8.0, 16.0, 28.0, 34.0, 40.0]

    plain = minute_target_distribution(_row(), -2.0, 224.0, "pinnacle", "report", model=model)
    floored = minute_target_distribution(
        _row(),
        -2.0,
        224.0,
        "pinnacle",
        "report",
        model=model,
        p_dnp_floor=0.2,
    )
    supplied = minute_target_distribution(
        _row(),
        -2.0,
        224.0,
        "pinnacle",
        "report",
        model=model,
        p_dnp=0.15,
    )

    assert P_DNP_FLOOR is None
    assert plain["p_dnp"] == 0.0
    assert floored["p_dnp"] == 0.0
    assert supplied["p_dnp"] == pytest.approx(0.15)


def test_zero_q10_uses_caller_mass_or_an_explicit_floor_and_does_not_invent_one():
    def model(frame):
        return [0.0, 4.0, 18.0, 26.0, 33.0]

    omitted = minute_target_distribution(_row(), 5.0, 230.0, "rotowire", "oracle_availability", model=model)
    floored = minute_target_distribution(
        _row(),
        5.0,
        230.0,
        "rotowire",
        "oracle_availability",
        model=model,
        p_dnp_floor=0.05,
    )
    supplied = minute_target_distribution(
        _row(),
        5.0,
        230.0,
        "rotowire",
        "oracle_availability",
        model=model,
        p_dnp=0.2,
        p_dnp_floor=0.05,
    )

    assert omitted["p_dnp"] == 0.0
    assert floored["p_dnp"] == pytest.approx(0.05)
    assert supplied["p_dnp"] == pytest.approx(0.2)
    assert omitted["quantiles"]["q10"] == 0.0
    assert omitted["quantiles"]["q25"] == 4.0
    assert omitted["early_exit"]["second_adjustment"] is False


def test_lower_quantiles_are_the_early_exit_component():
    result = minute_target_distribution(
        _row(),
        -4.0,
        222.0,
        "proxy_line",
        "report",
        model=lambda frame: [6.0, 14.0, 27.0, 33.0, 39.0],
    )
    note = result["early_exit"]["note"].lower()
    assert result["early_exit"]["component"] == "lightgbm_lower_quantiles"
    assert result["early_exit"]["q10"] == 6.0
    assert result["early_exit"]["q25"] == 14.0
    assert "minutes_dist" in note
    assert "second" in note


def test_available_player_without_a_model_raises():
    with pytest.raises(ValueError, match="model"):
        minute_target_distribution(_row(), -4.0, 222.0, "pinnacle", "report")


def test_open_decision_is_the_config_default():
    text = OPEN_DECISION_DEFAULT
    assert "market line" in text
    assert "Stage 3" in text
    assert "does not scale the template" in text
