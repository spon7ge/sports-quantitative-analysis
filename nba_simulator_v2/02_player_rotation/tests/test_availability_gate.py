"""Availability is one source per result, and out players never reach the template."""

from __future__ import annotations

import pytest

from src.availability_gate import gate_available, rotation_call_from_availability, simulate_gated_rotation


def test_oracle_availability_zeros_players_missing_from_the_box():
    result = gate_available([1, 2, 3, 4, 5, 9], [1, 2, 3, 4, 5], "oracle_availability")
    assert result["availability_source"] == "oracle_availability"
    assert result["available_player_ids"] == [1, 2, 3, 4, 5]
    assert result["out_player_ids"] == [9]
    assert result["minutes"] == {9: 0.0}
    assert result["p_dnp"] == {9: 1.0}
    assert "report" not in result.values()


def test_report_source_is_a_separate_label():
    result = gate_available([1, 2, 3], [2, 3], "report")
    assert result["availability_source"] == "report"
    assert result["out_player_ids"] == [1]
    assert result["minutes"][1] == 0.0
    assert result["p_dnp"][1] == 1.0


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="availability_source"):
        gate_available([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], "oracle")


def test_available_ids_off_the_roster_raise():
    with pytest.raises(ValueError, match="roster"):
        gate_available([1, 2, 3], [1, 2, 3, 99], "report")


def test_rotation_call_drops_out_players_before_template_selection():
    seen = {}

    def runner(**kwargs):
        seen.update(kwargs)
        return {"minutes": {player: 10.0 for player in kwargs["available_player_ids"]}}

    call = rotation_call_from_availability(
        [1, 2, 3, 4, 5, 8],
        [1, 2, 3, 4, 5],
        "report",
        team_id=1,
        starting_five=[1, 2, 3, 4, 5],
    )
    assert call["simulate_rotation_kwargs"]["available_player_ids"] == [1, 2, 3, 4, 5]
    assert 8 not in call["simulate_rotation_kwargs"]["available_player_ids"]
    assert call["minutes"] == {8: 0.0}
    assert call["p_dnp"] == {8: 1.0}
    assert call["availability_source"] == "report"

    result = simulate_gated_rotation(
        [1, 2, 3, 4, 5, 8],
        [1, 2, 3, 4, 5],
        "oracle_availability",
        runner=runner,
        team_id=1,
        starting_five=[1, 2, 3, 4, 5],
    )
    assert seen["available_player_ids"] == [1, 2, 3, 4, 5]
    assert seen["input_provenance"]["availability_source"] == "oracle_availability"
    assert result["availability_source"] == "oracle_availability"
    assert result["out_minutes"] == {8: 0.0}
    assert result["out_p_dnp"] == {8: 1.0}
    assert "report" not in result["input_provenance"].values()


def test_scratched_starter_is_rejected_before_the_runner():
    def runner(**kwargs):
        raise AssertionError("template sampling should not run when a starter is out")

    with pytest.raises(ValueError, match="starting_five"):
        simulate_gated_rotation(
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 6],
            "report",
            runner=runner,
            starting_five=[1, 2, 3, 4, 5],
        )


def test_two_availability_sources_cannot_share_one_call():
    with pytest.raises(ValueError, match="mix"):
        rotation_call_from_availability(
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
            "report",
            starting_five=[1, 2, 3, 4, 5],
            input_provenance={"availability_source": "oracle_availability"},
        )
