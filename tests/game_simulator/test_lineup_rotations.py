"""Lineup-aware rotations: reconstruction, shrinkage, and a shared clock.

The historical tests use synthetic team-games so the failure mode is the
model, not a missing parquet extract. Official logs are not in this repo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from game_rotations import minutes_from_process
from game_rotations.lineup import (
    build_participation_table,
    classify_permanent_exit,
    compare_minute_models,
    counting_stat_sensitivity,
    dump_lineup_model,
    evaluate_margin_definitions,
    fit_foul_return,
    fit_lineup_model,
    foul_return_spells,
    foul_trouble_sit_probability,
    fouled_out,
    lineup_compatibility,
    lineup_events,
    FoulReturnModel,
    load_lineup_model,
    minute_mixture,
    personal_foul_mean,
    player_profile,
    rank_substitution_actions,
    reconstruction_quality,
    return_to_court_probability,
    score_minutes,
    simulate_lineup_rotations,
    substitution_probability,
)
from game_rotations.pbp import Reconstruction
from game_rotations.process import (
    BlowoutRule,
    ClosingRule,
    ExitMixture,
    FoulProcess,
    RotationProcess,
    StintHazard,
)
from game_rotations.segments import invalid_segment_count

_STARTERS = ["1", "2", "3", "4", "5"]
_BENCH = ["6", "7", "8"]


def _segment(
    game,
    date,
    team,
    period,
    start,
    end,
    players,
    margin,
    *,
    validated=True,
    n_ot=0,
    game_minutes=48.0,
):
    return {
        "game_id": game,
        "game_date": date,
        "team_id": team,
        "period": period,
        "start_min": start,
        "end_min": end,
        "players": list(players),
        "margin": margin,
        "n_ot": n_ot,
        "game_minutes": game_minutes,
        "validated": validated,
    }


def _cover(game, date, team, pieces, margin, **kwargs):
    rows = []
    for period, start, end, players in pieces:
        rows.append(
            _segment(
                game, date, team, period, start, end, players, margin, **kwargs
            )
        )
    return rows


def _steady(game, date, team, players, margin=1.0, **kwargs):
    return _cover(
        game,
        date,
        team,
        [(period, 0.0, 12.0, players) for period in range(1, 5)],
        margin,
        **kwargs,
    )


def _quiet_process() -> RotationProcess:
    return RotationProcess(
        stint=StintHazard(-20.0, 0.0, 0.0, 0.0),
        foul=FoulProcess(-20.0, 0.0),
        blowout=BlowoutRule(80.0, 0.0, 1.0, 0.0),
        exits=ExitMixture(0.0, 0.0, 0.0, 0.0),
        closing=ClosingRule(0.0, 8.0, 0.5),
    )


def _roster(extra_fouls=None, sit=None, ejection=None):
    ids = _STARTERS + _BENCH
    frame = pd.DataFrame(
        {
            "player_id": ids,
            "team_id": "10",
            "is_starter": [player in _STARTERS for player in ids],
            "position": ["PG", "SG", "SF", "PF", "C", "PG", "SG", "SF"],
        }
    )
    if extra_fouls is not None:
        frame["opening_fouls"] = extra_fouls
    if sit is not None:
        frame["foul_sit_rate"] = sit
    if ejection is not None:
        frame["ejection_rate"] = ejection
    return frame


def _path(margin, n_ticks=48):
    return np.full(n_ticks, margin, dtype=float)


def _career(
    n_games, team, players, margin, *, start="2024-01-01", swap=None, prefix=None
):
    rows = []
    label = team if prefix is None else prefix
    for index in range(n_games):
        day = (pd.Timestamp(start) + pd.Timedelta(days=index)).date().isoformat()
        game = f"{label}-{index}"
        if swap is None:
            rows.extend(_steady(game, day, team, players, margin))
            continue
        out, inn, minute = swap
        first = list(players)
        second = [player for player in first if player not in out] + list(inn)
        pieces = []
        for period in range(1, 5):
            pieces.append((period, 0.0, minute, first))
            pieces.append((period, minute, 12.0, second))
        rows.extend(_cover(game, day, team, pieces, margin))
    return rows


def test_unreliable_lineups_are_excluded_and_logged(caplog):
    rows = _steady("ok", "2024-01-01", "10", _STARTERS, 1.0)
    broken = _steady("bad", "2024-01-02", "10", ["1", "1", "2", "3", "4"], 1.0)
    short = _segment(
        "short",
        "2024-01-03",
        "10",
        1,
        0.0,
        12.0,
        ["1", "2", "3", "4"],
        1.0,
    )
    caplog.set_level("WARNING")

    model = fit_lineup_model(pd.DataFrame(rows + broken + [short]))

    assert model.n_team_games == 1
    assert "bad" in caplog.text
    assert "short" in caplog.text


def test_sparse_starter_rate_shrinks_toward_the_career_mix():
    rows = []
    rows.extend(_career(30, "10", _STARTERS, 1.0, prefix="vet"))
    # Players 6 and 7 appear, and they are not in the opening five.
    rows.extend(
        _career(
            30,
            "10",
            ["2", "3", "4", "5", "8"],
            1.0,
            start="2024-04-01",
            swap=(("4", "5"), ("6", "7"), 6.0),
            prefix="bench",
        )
    )
    rows.extend(
        _career(
            12,
            "10",
            ["2", "3", "4", "5", "8"],
            1.0,
            start="2024-05-01",
            swap=(("8",), ("10",), 6.0),
            prefix="spot",
        )
    )
    one = _career(
        1, "10", ["9", "2", "3", "4", "5"], 1.0, start="2024-06-01", prefix="new"
    )
    model = fit_lineup_model(pd.DataFrame(rows + one), prior_strength=8.0)
    veteran = player_profile(model, "10", "1")
    sparse = player_profile(model, "10", "9")

    assert sparse.games == 1
    assert veteran.games == 30
    assert sparse.information == "new_joiner"
    assert sparse.prior_weight == pytest.approx(16.0)
    assert veteran.prior_weight == pytest.approx(8.0)
    # The team rate is weighted by games played, so a one-game starter is
    # pulled toward a starter-heavy team rather than toward an unweighted
    # average of every player. He still sits below the thirty-game starter.
    assert sparse.starter_rate < veteran.starter_rate
    assert sparse.starter_rate < 0.9
    assert veteran.starter_rate > 0.85
    assert sparse.stint_quantiles is None


def test_role_does_not_follow_a_player_to_a_new_team():
    rows = _career(12, "10", _STARTERS, 2.0)
    bench_unit = ["9", "6", "7", "8", "5"]
    # Player 9 starts nowhere. On team 20 he only appears in a short bench stint.
    for index in range(12):
        day = (pd.Timestamp("2024-02-01") + pd.Timedelta(days=index)).date().isoformat()
        pieces = []
        for period in range(1, 5):
            pieces.append((period, 0.0, 10.0, ["1", "2", "3", "4", "5"]))
            pieces.append((period, 10.0, 12.0, bench_unit))
        rows.extend(_cover(f"20-{index}", day, "20", pieces, 2.0))
    model = fit_lineup_model(pd.DataFrame(rows))

    assert player_profile(model, "10", "1").role == "starting"
    assert player_profile(model, "20", "9").role != "starting"
    assert player_profile(model, "30", "1") is None


def test_final_margin_is_not_treated_as_the_live_margin():
    rows = _steady("g", "2024-01-01", "10", _STARTERS, 1.0)
    frame = pd.DataFrame(rows).drop(columns=["margin"])
    frame["team_margin"] = 40.0
    model = fit_lineup_model(frame)

    assert model.margin_observed is False
    assert all(state != "severe_blowout" for state, _rate, _n in model.state_sub_rates)


def test_fit_keeps_the_reporting_bins_on_a_short_sample():
    rows = _steady("g", "2024-01-01", "10", _STARTERS, 1.0)
    table = evaluate_margin_definitions(pd.DataFrame(rows))
    model = fit_lineup_model(pd.DataFrame(rows))

    assert not bool(table["selectable"].any())
    assert model.margin_bins.close == pytest.approx(5.0)
    assert model.margin_curve.fitted is False


def test_historical_two_man_bundle_outranks_a_single_swap():
    rows = _career(
        8,
        "10",
        _STARTERS,
        0.0,
        swap=(("4", "5"), ("6", "7"), 6.0),
    )
    model = fit_lineup_model(pd.DataFrame(rows))
    ranked = rank_substitution_actions(
        model,
        team_id="10",
        on_court=tuple(_STARTERS),
        available=tuple(_STARTERS + ["6", "7", "8"]),
        state="close",
    )

    outgoing, incoming, score = ranked[0]
    assert set(outgoing) == {"4", "5"}
    assert set(incoming) == {"6", "7"}
    assert score > ranked[1][2]


def test_five_guards_keep_a_positive_score_when_the_lineup_was_used():
    guards = ["1", "2", "3", "6", "7"]
    rows = _career(6, "10", guards, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows))
    positions = {player: "PG" for player in guards}
    seen = lineup_compatibility(model, "10", guards, positions)
    unseen = lineup_compatibility(
        model, "10", ["1", "2", "3", "8", "9"], {**positions, "8": "PG", "9": "PG"}
    )

    assert seen > unseen
    assert seen > 0


def test_substitution_events_keep_five_and_flag_bad_games():
    rows = _career(1, "10", _STARTERS, 2.0, swap=(("5",), ("6",), 6.0))
    rows.append(
        _segment("bad", "2024-01-08", "10", 1, 0.0, 12.0, ["1", "2", "3"], 2.0)
    )
    events, issues = lineup_events(pd.DataFrame(rows))
    subs = events.loc[events["event_type"] == "substitution"]

    assert set(issues["game_id"]) == {"bad"}
    assert (subs["outgoing"].map(lambda value: set(value)) == {"5"}).any()
    assert (subs["incoming"].map(lambda value: set(value)) == {"6"}).any()
    assert subs["source"].eq("observed").all()
    assert subs["lineup"].map(len).eq(5).all()


def test_permanent_exit_labels_do_not_invent_an_injury():
    assert (
        classify_permanent_exit(
            ejected=False, fouled_out=False, returned=False, injury_reported=False
        )
        == "unknown_exit"
    )
    assert (
        classify_permanent_exit(
            ejected=True, fouled_out=False, returned=False, injury_reported=False
        )
        == "ejection"
    )
    assert (
        classify_permanent_exit(
            ejected=False, fouled_out=True, returned=False, injury_reported=True
        )
        == "foul_out"
    )


def test_reconstruction_quality_reports_coverage_and_minute_error():
    comparisons = pd.DataFrame(
        [
            {"game_id": "g1", "team_id": "10", "validated": True, "error": 0.5},
            {"game_id": "g1", "team_id": "10", "validated": True, "error": -0.5},
            {"game_id": "g2", "team_id": "10", "validated": False, "error": np.nan},
        ]
    )
    issues = pd.DataFrame(
        [{"game_id": "g2", "team_id": "10", "period": 1, "reason": "clock"}]
    )
    report = reconstruction_quality(
        Reconstruction(pd.DataFrame(), comparisons, issues)
    )

    assert report["team_games"] == 2
    assert report["validated_team_games"] == 1
    assert report["coverage"] == pytest.approx(0.5)
    assert report["minute_mae"] == pytest.approx(0.5)
    assert report["excluded_team_games"] == 1


def test_as_of_drops_the_game_and_cache_rejects_a_stale_definition():
    rows = _steady("early", "2024-01-01", "10", _STARTERS, 1.0)
    rows.extend(_steady("late", "2024-02-01", "10", _STARTERS, 1.0))
    model = fit_lineup_model(pd.DataFrame(rows), as_of="2024-02-01")
    payload = dump_lineup_model(model)
    restored = load_lineup_model(payload)
    payload["feature_version"] = "stale"

    assert model.n_team_games == 1
    assert model.as_of == "2024-02-01"
    assert restored.data_hash == model.data_hash
    with pytest.raises(ValueError, match="feature version"):
        load_lineup_model(payload)


def test_foul_response_is_separate_from_foul_occurrence():
    assert personal_foul_mean(0.25, 2.0) == pytest.approx(0.5)
    assert foul_trouble_sit_probability(3, 1, 0.0) == 0.0
    assert foul_trouble_sit_probability(6, 1, 1.0) == 0.0
    # A sit rate of one sits him. The period line does not veto a foul under it.
    assert foul_trouble_sit_probability(3, 1, 1.0) == 1.0
    assert foul_trouble_sit_probability(1, 1, 1.0) == 1.0
    under = foul_trouble_sit_probability(3, 3, 0.5, above_weight=1.5)
    over = foul_trouble_sit_probability(5, 3, 0.5, above_weight=1.5)
    assert 0.0 < under < over < 1.0
    assert fouled_out(6)
    assert not fouled_out(5)


def test_timeout_lift_cannot_exceed_one():
    rows = _steady("g", "2024-01-01", "10", _STARTERS, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows))
    from dataclasses import replace

    lifted = replace(
        model,
        reg_sub_rate=0.4,
        timeout_sub_lift=10.0,
        state_sub_rates=(("close", 0.4, 48),),
    )
    assert substitution_probability(lifted, "close", timeout=False) == pytest.approx(0.4)
    assert substitution_probability(lifted, "close", timeout=True) == pytest.approx(1.0)


def test_quiet_close_and_overtime_clocks_stay_feasible():
    rows = _career(4, "10", _STARTERS, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows))
    roster = _roster()
    regulation = simulate_lineup_rotations(
        model, roster, _path(1.0), np.random.default_rng(0), team_id="10"
    )
    overtime = simulate_lineup_rotations(
        model, roster, _path(1.0, 53), np.random.default_rng(0), team_id="10"
    )

    assert regulation.minutes[0, :5] == pytest.approx(48.0)
    assert regulation.minutes[0, 5:] == pytest.approx(0.0)
    assert regulation.minutes.sum() == pytest.approx(5 * 48)
    assert overtime.minutes.sum() == pytest.approx(5 * 53)
    assert overtime.segments[0][-1]["period"] == 5
    for draw, length, n_ot in ((regulation, 48.0, 0.0), (overtime, 53.0, 1.0)):
        assert invalid_segment_count(
            draw.segments[0], roster, game_minutes=length, n_ot=n_ot
        ) == 0


def test_other_teams_bundles_do_not_move_this_roster():
    rows = _career(6, "10", _STARTERS, 0.0, swap=(("4", "5"), ("6", "7"), 6.0))
    model = fit_lineup_model(pd.DataFrame(rows), allow_unseen_lineups=False)
    from dataclasses import replace

    forced = replace(
        model,
        reg_sub_rate=1.0,
        historical_regime=True,
        state_sub_rates=(("close", 1.0, 48),),
    )
    draw = simulate_lineup_rotations(
        forced,
        _roster(),
        _path(0.0),
        np.random.default_rng(1),
        team_id="30",
    )

    assert draw.minutes[0, :5] == pytest.approx(48.0)


def test_ejection_and_foul_out_never_return():
    rows = _career(3, "10", _STARTERS, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows), allow_unseen_lineups=True)
    ejected = np.zeros(8)
    ejected[0] = 1.0
    gone = simulate_lineup_rotations(
        model,
        _roster(ejection=ejected),
        _path(1.0),
        np.random.default_rng(2),
        team_id="10",
        exits=ExitMixture(0.0, 0.0, 0.0, 0.0),
    )
    fouls = np.zeros(8)
    fouls[1] = 6.0
    out = simulate_lineup_rotations(
        model,
        _roster(extra_fouls=fouls),
        _path(1.0),
        np.random.default_rng(3),
        team_id="10",
    )

    assert gone.minutes[0, 0] == pytest.approx(0.0)
    assert gone.exit_reason[0][0] == "ejection"
    assert all("1" not in segment["players"] for segment in gone.segments[0])
    assert out.minutes[0, 1] == pytest.approx(0.0)
    assert out.exit_reason[0][1] == "foul_out"
    assert all("2" not in segment["players"] for segment in out.segments[0])
    assert gone.minutes.sum() == pytest.approx(5 * 48)
    assert out.minutes.sum() == pytest.approx(5 * 48)


def test_foul_trouble_sits_without_using_the_foul_rate():
    rows = _career(3, "10", _STARTERS, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows))
    fouls = np.zeros(8)
    fouls[0] = 3.0
    sits = np.zeros(8)
    sits[0] = 1.0
    held = simulate_lineup_rotations(
        model,
        _roster(extra_fouls=fouls, sit=sits),
        _path(1.0),
        np.random.default_rng(4),
        team_id="10",
    )
    stays = simulate_lineup_rotations(
        model,
        _roster(extra_fouls=fouls, sit=np.zeros(8)),
        _path(1.0),
        np.random.default_rng(4),
        team_id="10",
    )

    assert held.minutes[0, 0] == pytest.approx(0.0)
    assert stays.minutes[0, 0] == pytest.approx(48.0)
    assert held.exit_reason[0][0] != "injury"
    assert held.minutes.sum() == pytest.approx(5 * 48)


def _return_model(intercept, **slopes):
    names = (
        "personal_fouls",
        "period",
        "above_line",
        "margin",
        "time_remaining",
        "starter",
        "replacements",
        "frontcourt",
    )
    return FoulReturnModel(
        intercept=intercept,
        coefficients=tuple((name, float(slopes.get(name, 0.0))) for name in names),
        center=tuple((name, 0.0) for name in names),
        scale=tuple((name, 1.0) for name in names),
        n_spells=0,
        prior_strength=8.0,
        mean_return=0.5,
    )


def test_period_line_shifts_the_return_and_six_fouls_end_it():
    model = _return_model(0.0, above_line=-0.8, starter=1.2, margin=-0.05)
    common = dict(period=3, time_remaining=8.0, replacements=2, position="SF")
    starter = return_to_court_probability(
        model, personal_fouls=4, margin=2.0, role="starting", **common
    )
    bench = return_to_court_probability(
        model, personal_fouls=4, margin=18.0, role="rotation_bench", **common
    )
    over = return_to_court_probability(
        model, personal_fouls=5, margin=2.0, role="starting", **common
    )

    assert starter > bench
    assert starter > over
    assert 0.0 < bench < 1.0
    assert 0.0 < over < 1.0
    assert return_to_court_probability(
        model, personal_fouls=6, margin=2.0, role="starting", **common
    ) == 0.0


def test_fitted_return_keeps_four_fouls_in_the_third_from_one_rule():
    rows = []
    for _ in range(30):
        rows.append(
            {
                "personal_fouls": 4,
                "period": 3,
                "margin": 2.0,
                "time_remaining": 8.0,
                "role": "starting",
                "returned": 1,
            }
        )
        rows.append(
            {
                "personal_fouls": 4,
                "period": 3,
                "margin": 18.0,
                "time_remaining": 8.0,
                "role": "rotation_bench",
                "returned": 0,
            }
        )
    for fouls, period, returned in ((2, 1, 1), (5, 3, 0), (4, 4, 0), (3, 2, 1)):
        for _ in range(12):
            rows.append(
                {
                    "personal_fouls": fouls,
                    "period": period,
                    "margin": 0.0,
                    "time_remaining": 20.0,
                    "role": "rotation_bench",
                    "returned": returned,
                }
            )
    fitted = fit_foul_return(pd.DataFrame(rows), prior_strength=4.0)
    close_starter = return_to_court_probability(
        fitted,
        personal_fouls=4,
        period=3,
        margin=2.0,
        time_remaining=8.0,
        role="starting",
    )
    blowout_bench = return_to_court_probability(
        fitted,
        personal_fouls=4,
        period=3,
        margin=18.0,
        time_remaining=8.0,
        role="rotation_bench",
    )

    assert close_starter > blowout_bench
    assert 0.0 < blowout_bench < close_starter < 1.0


def test_a_return_draw_is_not_the_six_foul_pace():
    rows = _career(3, "10", _STARTERS, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows))
    fouls = np.zeros(8)
    fouls[0] = 3.0
    sits = np.zeros(8)
    sits[0] = 1.0
    roster = _roster(extra_fouls=fouls, sit=sits)
    back = simulate_lineup_rotations(
        model,
        roster,
        _path(1.0),
        np.random.default_rng(4),
        team_id="10",
        foul_return=_return_model(40.0),
    )
    disqualified = np.zeros(8)
    disqualified[0] = 6.0
    out = simulate_lineup_rotations(
        model,
        _roster(extra_fouls=disqualified, sit=sits),
        _path(1.0),
        np.random.default_rng(4),
        team_id="10",
        foul_return=_return_model(40.0),
    )

    assert back.minutes[0, 0] == pytest.approx(47.0)
    assert out.minutes[0, 0] == pytest.approx(0.0)
    assert out.exit_reason[0][0] == "foul_out"
    assert all("1" not in segment["players"] for segment in out.segments[0])


def test_foul_spell_marks_a_later_return_and_keeps_the_exit_score():
    feed = pd.DataFrame(
        [
            {
                "gameId": "g",
                "actionId": 1,
                "actionNumber": 1,
                "period": 3,
                "clock": "PT08M00.00S",
                "teamId": 10,
                "personId": 1,
                "playerName": "Alpha One",
                "actionType": "Foul",
                "subType": "Personal",
                "scoreHome": 40,
                "scoreAway": 38,
                "location": "h",
                "description": "Alpha One P.FOUL",
            },
            {
                "gameId": "g",
                "actionId": 2,
                "actionNumber": 2,
                "period": 3,
                "clock": "PT08M00.00S",
                "teamId": 10,
                "personId": 1,
                "playerName": "Alpha One",
                "actionType": "Substitution",
                "subType": "",
                "scoreHome": None,
                "scoreAway": None,
                "location": "h",
                "description": "SUB: Foxtrot Six FOR Alpha One",
            },
            {
                "gameId": "g",
                "actionId": 3,
                "actionNumber": 3,
                "period": 3,
                "clock": "PT04M00.00S",
                "teamId": 10,
                "personId": 6,
                "playerName": "Foxtrot Six",
                "actionType": "Substitution",
                "subType": "",
                "scoreHome": 48,
                "scoreAway": 46,
                "location": "h",
                "description": "SUB: Alpha One FOR Foxtrot Six",
            },
        ]
    )
    spells = foul_return_spells(feed)
    spell = spells.iloc[0]

    assert len(spells) == 1
    assert spell.returned == 1
    assert spell.personal_fouls == 1
    assert spell.period == 3
    assert spell.above_line == pytest.approx(-3.0)
    assert spell.margin == pytest.approx(2.0)
    assert spell.role == "starting"


def test_rejected_action_and_blowout_bundle_keep_a_legal_five():
    rows = _career(6, "10", _STARTERS, 25.0, swap=(("4", "5"), ("6", "7"), 1.0))
    model = fit_lineup_model(pd.DataFrame(rows), allow_unseen_lineups=False)
    from dataclasses import replace

    from game_rotations.lineup import SubstitutionBundle

    forward = SubstitutionBundle(
        team_id="10",
        outgoing=("4", "5"),
        incoming=("6", "7"),
        state="severe_blowout",
        count=20.0,
    )
    forced = replace(
        model,
        reg_sub_rate=1.0,
        historical_regime=True,
        state_sub_rates=(("severe_blowout", 1.0, 20),),
        bundles=(forward,),
    )
    blowout = simulate_lineup_rotations(
        forced, _roster(), _path(25.0), np.random.default_rng(5), team_id="10"
    )
    rejected = replace(
        forced,
        bundles=(
            SubstitutionBundle(
                team_id="10",
                outgoing=("1",),
                incoming=("99",),
                state="severe_blowout",
                count=12.0,
            ),
        ),
    )
    kept = simulate_lineup_rotations(
        rejected, _roster(), _path(25.0), np.random.default_rng(6), team_id="10"
    )

    assert blowout.minutes[0, 3] == pytest.approx(0.0)
    assert blowout.minutes[0, 4] == pytest.approx(0.0)
    assert blowout.minutes[0, 5] == pytest.approx(48.0)
    assert blowout.minutes[0, 6] == pytest.approx(48.0)
    assert kept.minutes[0, :5] == pytest.approx(48.0)
    assert invalid_segment_count(
        blowout.segments[0], _roster(), game_minutes=48.0, n_ot=0.0
    ) == 0


def test_closing_five_follows_the_historical_closer():
    rows = []
    for index in range(8):
        day = (pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)).date().isoformat()
        pieces = [(period, 0.0, 12.0, _STARTERS) for period in range(1, 4)]
        pieces.append((4, 0.0, 6.0, _STARTERS))
        pieces.append((4, 6.0, 12.0, ["1", "2", "3", "4", "6"]))
        rows.extend(_cover(f"c{index}", day, "10", pieces, 2.0))
    model = fit_lineup_model(pd.DataFrame(rows))
    from dataclasses import replace

    applied = replace(
        model,
        closing_apply=1.0,
        reg_sub_rate=0.0,
        historical_regime=True,
        state_sub_rates=(),
    )
    draw = simulate_lineup_rotations(
        applied, _roster(), _path(2.0), np.random.default_rng(7), team_id="10"
    )

    assert draw.minutes[0, 4] == pytest.approx(42.0)
    assert draw.minutes[0, 5] == pytest.approx(6.0)
    assert set(draw.segments[0][-1]["players"]) == {"1", "2", "3", "4", "6"}


def test_fewer_than_five_available_players_is_an_error():
    rows = _steady("g", "2024-01-01", "10", _STARTERS, 1.0)
    model = fit_lineup_model(pd.DataFrame(rows))
    roster = _roster().iloc[:4].reset_index(drop=True)

    with pytest.raises(ValueError, match="fewer than five"):
        simulate_lineup_rotations(
            model, roster, _path(1.0), np.random.default_rng(8), team_id="10"
        )


def test_minutes_from_process_uses_the_lineup_model_in_roster_order():
    rows = _career(6, "10", _STARTERS, 25.0, swap=(("4", "5"), ("6", "7"), 1.0))
    model = fit_lineup_model(pd.DataFrame(rows), allow_unseen_lineups=False)
    from dataclasses import replace

    from game_rotations.lineup import SubstitutionBundle

    model = replace(
        model,
        reg_sub_rate=1.0,
        historical_regime=True,
        state_sub_rates=(("severe_blowout", 1.0, 20),),
        bundles=(
            SubstitutionBundle(
                team_id="10",
                outgoing=("4", "5"),
                incoming=("6", "7"),
                state="severe_blowout",
                count=20.0,
            ),
        ),
    )
    order = ["5", "4", "3", "2", "1", "9", "8", "7", "6"]
    role = pd.DataFrame(
        {
            "player_id": order,
            "team_id": "10",
            "is_starter": [player in _STARTERS for player in order],
            "available": 1,
        }
    )
    environment = pd.DataFrame({"team_margin": [25.0]})
    environment.attrs["margin_path"] = [_path(25.0)]

    minutes, schedules = minutes_from_process(
        _quiet_process(),
        role,
        environment,
        np.random.default_rng(9),
        lineup_model=model,
    )

    assert list(minutes.columns) == order
    assert minutes.loc[minutes.index[0], "4"] == pytest.approx(0.0)
    assert minutes.loc[minutes.index[0], "5"] == pytest.approx(0.0)
    assert minutes.loc[minutes.index[0], "6"] == pytest.approx(48.0)
    assert minutes.loc[minutes.index[0], "9"] == pytest.approx(0.0)
    assert "9" not in {player for segment in schedules[0] for player in segment["players"]}
    assert minutes.to_numpy().sum() == pytest.approx(5 * 48)


def test_score_minutes_and_the_counting_stat_translation():
    actual = np.array([[10.0, 30.0], [0.0, 20.0]])
    draws = np.array(
        [
            [[10.0, 20.0], [10.0, 40.0]],
            [[0.0, 20.0], [0.0, 20.0]],
        ]
    )
    # draws shape (n_games, n_sims, n_players) — rebuild explicitly.
    draws = np.zeros((2, 2, 2))
    draws[0, :, 0] = 10.0
    draws[0, 0, 1] = 20.0
    draws[0, 1, 1] = 40.0
    draws[1, :, 1] = 20.0
    scored = score_minutes(actual, draws)
    compared = compare_minute_models(
        actual, {"lineup": draws, "flat": np.zeros_like(draws)}
    )
    translated = counting_stat_sensitivity(
        np.array([1.0, 2.0]),
        np.array([10.0, 30.0]),
        np.array([12.0, 28.0]),
    )

    assert scored["mae"] == pytest.approx(2.5)
    assert scored["bias"] == pytest.approx(0.0)
    assert "brier_over_20" in scored
    assert compared.sort_values("mae").iloc[0]["model"] == "lineup"
    assert translated["mae"] == pytest.approx(3.0)
    assert "Layer 4" in translated["note"]


def test_overtime_sub_rate_pools_toward_regulation():
    rows = _career(10, "10", _STARTERS, 1.0)
    pieces = [(period, 0.0, 12.0, _STARTERS) for period in range(1, 5)]
    pieces.append((5, 0.0, 1.0, _STARTERS))
    pieces.append((5, 1.0, 5.0, ["1", "2", "3", "4", "6"]))
    rows.extend(
        _cover(
            "ot",
            "2024-05-01",
            "10",
            pieces,
            1.0,
            n_ot=1,
            game_minutes=53.0,
        )
    )
    model = fit_lineup_model(pd.DataFrame(rows), prior_strength=8.0)

    assert model.ot_sub_rate < 0.2
    assert model.ot_sub_rate > 0.0
    assert player_profile(model, "10", "1").overtime_rate > 0.0


def test_minute_mixture_puts_mass_on_zero_when_the_player_may_sit():
    mixture = minute_mixture(0.30, 14.0)

    assert mixture["p_zero"] == pytest.approx(0.70)
    assert mixture["mean"] == pytest.approx(4.2)
    assert mixture["minutes_given_played"] == pytest.approx(14.0)


def test_participation_keeps_inactive_dnp_and_missing_apart():
    roster = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "game_date": "2024-01-01",
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "1",
                "minutes": 18,
                "is_starter": False,
            },
            {
                "game_id": "g1",
                "game_date": "2024-01-01",
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "2",
                "minutes": 0,
                "dnp": True,
                "comment": "DNP - Coach's Decision",
            },
            {
                "game_id": "g1",
                "game_date": "2024-01-01",
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "3",
                "minutes": 0,
                "inactive": True,
                "comment": "Inactive - Injury",
            },
            {
                "game_id": "g1",
                "game_date": "2024-01-01",
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "4",
                "minutes": 0,
                "availability": "out",
                "availability_as_of": "2024-01-03",
            },
            {
                "game_id": "g1",
                "game_date": "2024-01-01",
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "6",
                "minutes": 0,
                "availability": "out",
                "availability_as_of": "2023-12-30",
            },
            {
                "game_id": "g2",
                "game_date": "2024-02-01",
                "team_id": "10",
                "player_id": "1",
                "minutes": 20,
            },
        ]
    )

    table = build_participation_table(roster, as_of="2024-02-01")
    by_player = {row.player_id: row for row in table.itertuples(index=False)}

    assert set(table["game_id"]) == {"g1"}
    assert by_player["1"].status == "played"
    assert bool(by_player["1"].appeared)
    assert by_player["1"].minutes == pytest.approx(18)
    assert by_player["1"].opponent_id == "20"
    assert by_player["2"].status == "dnp"
    assert not bool(by_player["2"].appeared)
    assert by_player["2"].minutes == pytest.approx(0)
    assert by_player["3"].status == "inactive"
    assert by_player["4"].status == "unknown"
    assert by_player["4"].availability == "unknown"
    assert by_player["6"].status == "inactive"
    assert by_player["6"].availability == "out"
    assert "5" not in by_player
    with pytest.raises(ValueError, match="twice"):
        build_participation_table(pd.concat([roster.iloc[:1], roster.iloc[:1]]))


def test_rare_appearances_stay_rare_when_healthy_dnps_are_in_the_denominator():
    rows = []
    roster = []
    for index in range(20):
        day = (pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)).date().isoformat()
        game = f"p{index}"
        played = index < 2
        if played:
            pieces = [(1, 0.0, 4.0, _STARTERS), (1, 4.0, 12.0, ["1", "2", "3", "4", "D"])]
            pieces.extend((period, 0.0, 12.0, _STARTERS) for period in range(2, 5))
            rows.extend(_cover(game, day, "10", pieces, 1.0))
        else:
            rows.extend(_steady(game, day, "10", _STARTERS, 1.0))
        for player in _STARTERS:
            roster.append(
                {
                    "game_id": game,
                    "game_date": day,
                    "team_id": "10",
                    "opponent_id": "20",
                    "player_id": player,
                    "minutes": 48,
                    "is_starter": True,
                }
            )
        roster.append(
            {
                "game_id": game,
                "game_date": day,
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "D",
                "minutes": 8 if played else 0,
                "dnp": not played,
                "is_starter": False,
            }
        )
        roster.append(
            {
                "game_id": game,
                "game_date": day,
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "E",
                "minutes": 0,
                "inactive": True,
            }
        )
        roster.append(
            {
                "game_id": game,
                "game_date": day,
                "team_id": "10",
                "opponent_id": "20",
                "player_id": "F",
                "minutes": 0,
            }
        )
    table = build_participation_table(pd.DataFrame(roster))
    model = fit_lineup_model(pd.DataFrame(rows), participation=table, prior_strength=8.0)
    rare = player_profile(model, "10", "D")
    regular = player_profile(model, "10", "1")

    assert rare.appearances == 2
    assert rare.eligible_games == 20
    assert rare.appearance_rate < 0.5
    assert rare.appearance_rate < regular.appearance_rate
    assert rare.minutes_given_played > rare.minutes_mean
    assert rare.minutes_mean < regular.minutes_mean
    assert rare.role == "situational"
    assert player_profile(model, "10", "E") is None
    assert player_profile(model, "10", "F") is None
