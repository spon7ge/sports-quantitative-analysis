"""Joint pregame Monte Carlo: one path resamples pace, minutes, attempts, and makes."""

import numpy as np
import pandas as pd
import pytest
from simulate import possession_schedule, simulate_pregame

HOME = 10
AWAY = 20


def _quantiles() -> pd.DataFrame:
    rows = []
    for team_id, player_id in ((HOME, 1), (AWAY, 2)):
        rows.append({"team_id": team_id, "player_id": player_id, "q10": 10, "q25": 15, "q50": 20, "q75": 25, "q90": 30})
    return pd.DataFrame(rows)


def _rotation(team_id, _seed):
    return {"status": "supported", "team_id": team_id, "minutes": {1: 30.0, 2: 30.0}}


def _environment(index):
    return {"sample_index": int(index)}


def _opportunities(environment, rotations, _seed, sample_parameters):
    assert sample_parameters is True
    assert "sample_index" in environment
    return {"status": "supported", "rotations": rotations}


def _scenario(opportunities, draw_index):
    return {"opportunities": opportunities, "draw_index": draw_index}


def _outcome(_scenario, seed, n_draws, sample_parameters):
    assert n_draws == 1
    assert sample_parameters is True
    points = float(int(seed) % 97)
    return {
        "status": "supported",
        "draws": [
            {
                "teams": {HOME: {"points": points}, AWAY: {"points": points - 1}},
                "players": {1: {"points": points, "fg3m": 3}},
            }
        ],
    }


def _run(**overrides):
    arguments = dict(
        n_draws=4,
        random_state=11,
        pace_home=np.array([90.0, 95.0, 100.0, 105.0]),
        pace_away=np.array([91.0, 96.0, 101.0, 106.0]),
        environment_at=_environment,
        draw_rotation=_rotation,
        draw_opportunities=_opportunities,
        scenario_from_opportunities=_scenario,
        draw_outcome=_outcome,
        home_team_id=HOME,
        away_team_id=AWAY,
        player_ids=[1, 2],
    )
    arguments.update(overrides)
    return simulate_pregame(**arguments)


def test_pace_cloud_is_used_without_replacement_when_it_covers_the_draws():
    seen = []

    def environment_at(index):
        seen.append(int(index))
        return {"sample_index": int(index)}

    result = _run(environment_at=environment_at)
    assert sorted(seen) == [0, 1, 2, 3]
    assert result["n_completed"] == 4
    assert result["minutes_source"] == "template_schedule"
    assert set(np.diff(result["home_score"])) != {0}
    assert result["player_points"][2].tolist() == [0, 0, 0, 0]
    assert result["player_fg3m"][1].tolist() == [3, 3, 3, 3]


def test_same_seed_repeats_the_arrays():
    first = _run(n_draws=6, pace_home=np.arange(3, dtype=float), pace_away=np.arange(3, dtype=float) + 0.5)
    second = _run(n_draws=6, pace_home=np.arange(3, dtype=float), pace_away=np.arange(3, dtype=float) + 0.5)
    assert first["home_score"].tolist() == second["home_score"].tolist()
    assert first["player_points"][1].tolist() == second["player_points"][1].tolist()


def test_minutes_draw_retargets_each_team_before_the_attempt_draw():
    seen = []

    def retarget(record, rows, random_state, mode):
        assert mode == "draw"
        assert isinstance(random_state, (int, np.integer))
        seen.append((record["team_id"], set(rows["player_id"]), mode))
        copied = dict(record)
        copied["retargeted"] = True
        return copied

    def opportunities(_environment, rotations, _seed, sample_parameters):
        assert sample_parameters is True
        assert all(rotation["retargeted"] for rotation in rotations.values())
        return {"status": "supported"}

    result = _run(retarget_rotation=retarget, minutes_quantiles=_quantiles(), draw_opportunities=opportunities)
    assert result["minutes_source"] == "minutes_quantile_draw"
    assert {(team, frozenset(players)) for team, players, _mode in seen} == {(HOME, frozenset({1})), (AWAY, frozenset({2}))}
    assert len(seen) == 8


def test_an_unsupported_rotation_is_skipped_and_reported():
    calls = {"home": 0}

    def rotation(team_id, _seed):
        if team_id == HOME:
            calls["home"] += 1
            if calls["home"] == 1:
                return {"status": "unsupported", "unsupported_reason": "no_feasible_template"}
        return _rotation(team_id, _seed)

    result = _run(n_draws=2, draw_rotation=rotation)
    assert result["n_completed"] == 1
    assert result["skipped"] == ["no_feasible_template"]


def test_inputs_are_rejected_before_any_layer_is_called():
    def fail(*_args, **_kwargs):
        raise AssertionError("a layer was called")

    with pytest.raises(ValueError, match="n_draws"):
        _run(n_draws=True, draw_rotation=fail)
    with pytest.raises(ValueError, match="pace"):
        _run(pace_away=np.array([1.0, 2.0]), draw_rotation=fail)
    with pytest.raises(ValueError, match="retarget"):
        _run(minutes_quantiles=_quantiles(), retarget_rotation=None, draw_rotation=fail)
    with pytest.raises(RuntimeError, match="completed"):
        _run(draw_rotation=lambda *_args: {"status": "unsupported", "unsupported_reason": "no_feasible_template"})


HOME_FIVE = [5, 4, 3, 2, 1]
AWAY_FIVE = [15, 14, 13, 12, 11]
SECOND_FIVE = [9, 8, 7, 6, 2]


def _rotation_schedule(*stretches: tuple[int, float, float, list[int]], overtime: bool = False) -> dict:
    segments = [
        {"period": period, "start_s": start, "end_s": end, "lineup": lineup}
        for period, start, end, lineup in stretches
    ]
    if overtime:
        segments.append({"period": 5, "start_s": 0.0, "end_s": 300.0, "lineup": stretches[-1][3]})
    return {"status": "supported", "segments": segments}


def _full_rotation(lineup: list[int], overtime: bool = False) -> dict:
    return _rotation_schedule(*[(period, 0.0, 720.0, lineup) for period in range(1, 5)], overtime=overtime)


def test_equal_counts_alternate_home_first_across_the_four_periods():
    frame = possession_schedule(
        {"home": 4, "away": 4},
        _full_rotation(HOME_FIVE),
        _full_rotation(AWAY_FIVE),
    )
    assert list(frame.columns) == [
        "offense_side", "period", "off_1", "off_2", "off_3", "off_4", "off_5",
        "def_1", "def_2", "def_3", "def_4", "def_5",
    ]
    assert frame["offense_side"].tolist() == ["home", "away"] * 4
    assert frame["period"].tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    home = frame[frame["offense_side"].eq("home")].iloc[0]
    assert home[["off_1", "off_2", "off_3", "off_4", "off_5"]].tolist() == [1, 2, 3, 4, 5]
    assert home[["def_1", "def_2", "def_3", "def_4", "def_5"]].tolist() == [11, 12, 13, 14, 15]
    away = frame[frame["offense_side"].eq("away")].iloc[0]
    assert away[["off_1", "off_2", "off_3", "off_4", "off_5"]].tolist() == [11, 12, 13, 14, 15]
    assert away[["def_1", "def_2", "def_3", "def_4", "def_5"]].tolist() == [1, 2, 3, 4, 5]


def test_possessions_are_split_in_proportion_to_time_on_the_floor():
    home = _rotation_schedule(
        *[(period, 0.0, 720.0, HOME_FIVE) for period in range(1, 4)],
        (4, 0.0, 720.0, SECOND_FIVE),
    )
    frame = possession_schedule({"home": 100, "away": 1}, home, _full_rotation(AWAY_FIVE))
    home_rows = frame[frame["offense_side"].eq("home")]
    first = home_rows["off_1"].eq(1)
    assert int(first.sum()) == 75
    assert int((~first).sum()) == 25
    assert set(home_rows.loc[~first, "period"]) == {4}


def test_a_substitution_is_the_lineup_at_the_possession_start():
    home = _rotation_schedule(
        (1, 0.0, 360.0, HOME_FIVE),
        (1, 360.0, 720.0, SECOND_FIVE),
        *[(period, 0.0, 720.0, SECOND_FIVE) for period in range(2, 5)],
    )
    frame = possession_schedule({"home": 8, "away": 8}, home, _full_rotation(AWAY_FIVE))
    home_rows = frame[frame["offense_side"].eq("home")]
    assert home_rows.iloc[0]["period"] == 1
    assert home_rows.iloc[0]["off_1"] == 1
    assert home_rows.iloc[1]["period"] == 1
    assert home_rows.iloc[1]["off_1"] == 2


def test_a_fractional_pace_draw_rounds_to_the_nearest_possession():
    frame = possession_schedule(
        {"home": 2.5, "away": 4.4},
        _full_rotation(HOME_FIVE),
        _full_rotation(AWAY_FIVE),
    )
    assert int(frame["offense_side"].eq("home").sum()) == 3
    assert int(frame["offense_side"].eq("away").sum()) == 4


def test_overtime_segments_receive_no_possessions():
    frame = possession_schedule(
        {"home": 4, "away": 4},
        _full_rotation(HOME_FIVE, overtime=True),
        _full_rotation(AWAY_FIVE, overtime=True),
    )
    assert set(frame["period"]) == {1, 2, 3, 4}


def test_the_same_draw_repeats_the_same_frame():
    arguments = ({"home": 17, "away": 19}, _full_rotation(HOME_FIVE), _full_rotation(AWAY_FIVE))
    assert possession_schedule(*arguments).equals(possession_schedule(*arguments))


def test_a_pace_draw_or_a_broken_schedule_is_rejected():
    home = _full_rotation(HOME_FIVE)
    away = _full_rotation(AWAY_FIVE)
    with pytest.raises(ValueError, match="pace"):
        possession_schedule({"home": 0.4, "away": 100}, home, away)
    with pytest.raises(ValueError, match="pace"):
        possession_schedule({"home": float("nan"), "away": 100}, home, away)
    gapped = _rotation_schedule(
        (1, 0.0, 300.0, HOME_FIVE),
        (1, 360.0, 720.0, HOME_FIVE),
        *[(period, 0.0, 720.0, HOME_FIVE) for period in range(2, 5)],
    )
    with pytest.raises(ValueError, match="cover"):
        possession_schedule({"home": 4, "away": 4}, gapped, away)
    with pytest.raises(ValueError, match="both"):
        possession_schedule({"home": 4, "away": 4}, home, _full_rotation(HOME_FIVE))
    unsupported = {"status": "unsupported", "unsupported_reason": "no_feasible_template", "segments": []}
    with pytest.raises(ValueError, match="unsupported"):
        possession_schedule({"home": 4, "away": 4}, unsupported, away)
