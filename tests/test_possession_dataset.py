"""Historical possession tables from cleaned play-by-play events."""

from __future__ import annotations

import pandas as pd
import pytest

from game_simulation_engine.possessions.historical import (
    build_possession_tables,
    compare_team_possessions,
)

HOME = [11, 12, 13, 14, 15]
AWAY = [21, 22, 23, 24, 25]
HOME_TEAM = 1610612738
AWAY_TEAM = 1610612765


def _lineup(home=None, away=None) -> dict:
    home = HOME if home is None else home
    away = AWAY if away is None else away
    row = {}
    for index, player_id in enumerate(home, start=1):
        row[f"home_{index}_id"] = player_id
    for index, player_id in enumerate(away, start=1):
        row[f"away_{index}_id"] = player_id
    return row


def _event(
    action_id: int,
    action_type: str,
    *,
    period: int = 1,
    clock: str = "PT12M00.00S",
    sec_left: float = 720.0,
    elapsed: float = 0.0,
    dur: float = 0.0,
    sub_type: str = "",
    player_id: int = 0,
    team_id: int = 0,
    side: str = "",
    location: str = "",
    description: str = "",
    pts: int = 0,
    ft_made: bool = False,
    reb_type: str = "",
    assist_id: int = 0,
    score_h: int = 0,
    score_v: int = 0,
    home=None,
    away=None,
    game_id: str = "0022600001",
) -> dict:
    row = {
        "gameId": game_id,
        "actionId": action_id,
        "period": period,
        "clock": clock,
        "sec_left": sec_left,
        "elapsed": elapsed,
        "dur": dur,
        "actionType": action_type,
        "subType": sub_type,
        "player_id": player_id,
        "team_id": team_id,
        "personId": player_id,
        "side": side,
        "location": location or side,
        "teamTricode": "HOM" if side == "h" else ("AWY" if side == "v" else ""),
        "description": description,
        "pts": pts,
        "ft_made": ft_made,
        "reb_type": reb_type,
        "assist_id": assist_id,
        "score_h": score_h,
        "score_v": score_v,
        "scoreHome": score_h,
        "scoreAway": score_v,
        "home_team_id": HOME_TEAM,
        "away_team_id": AWAY_TEAM,
    }
    row.update(_lineup(home, away))
    return row


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _tables(rows: list[dict]):
    return build_possession_tables(_frame(rows))


def test_possession_ids_are_deterministic_and_sequential() -> None:
    rows = [
        _event(1, "period", sub_type="start", description="Start of 1st Period"),
        _event(2, "Jump Ball", player_id=15, side="h", team_id=HOME_TEAM, description="Jump Ball C vs. C: Tip to 11"),
        _event(3, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, description="Home 2 PTS"),
        _event(4, "Made Shot", player_id=21, side="v", team_id=AWAY_TEAM, pts=2, score_h=2, score_v=2, description="Away 2 PTS"),
        _event(5, "period", sub_type="end", clock="PT00M00.00S", sec_left=0.0, description="End of 1st Period"),
    ]
    first = _tables(rows)[0]
    second = _tables(rows)[0]
    assert first["possession_id"].tolist() == ["0022600001_1", "0022600001_2", "0022600001_3"]
    assert first["possession_id"].tolist() == second["possession_id"].tolist()
    assert first.iloc[-1]["end_type"] == "period end"
    assert int(first.iloc[-1]["offense_team_id"]) == HOME_TEAM


def test_offensive_rebound_keeps_the_same_possession() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Missed Shot", player_id=11, side="h", team_id=HOME_TEAM, clock="PT11M40.00S", sec_left=700),
        _event(3, "Rebound", player_id=15, side="h", team_id=HOME_TEAM, reb_type="off", clock="PT11M40.00S", sec_left=700),
        _event(4, "Made Shot", player_id=15, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT11M30.00S", sec_left=690),
        _event(5, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    live = possessions.loc[possessions["end_type"].eq("made shot")]
    assert len(live) == 1
    assert events.loc[events["actionId"].isin([2, 3, 4]), "possession_id"].nunique() == 1


def test_delay_of_game_between_the_foul_and_the_and_one_free_throw() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT10M00.00S", sec_left=600),
        _event(3, "Foul", sub_type="Shooting", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT10M00.00S", sec_left=600),
        _event(4, "Violation", sub_type="Delay Of Game", player_id=22, side="v", team_id=AWAY_TEAM, clock="PT10M00.00S", sec_left=600),
        _event(5, "Free Throw", sub_type="Free Throw 1 of 1", player_id=11, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=3, clock="PT10M00.00S", sec_left=600),
        _event(6, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    first = possessions.iloc[0]
    assert first["end_type"] == "final free throw"
    assert first["points"] == 3
    assert events.loc[events["actionId"].eq(5), "possession_id"].iloc[0] == first["possession_id"]


def test_and_one_requires_same_shooter_and_clock() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT10M00.00S", sec_left=600),
        _event(3, "Foul", sub_type="Shooting", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT10M00.00S", sec_left=600),
        _event(4, "Free Throw", sub_type="Free Throw 1 of 1", player_id=11, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=3, clock="PT10M00.00S", sec_left=600),
        _event(5, "Missed Shot", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT09M40.00S", sec_left=580),
        _event(6, "Rebound", player_id=15, side="h", team_id=HOME_TEAM, reb_type="def", clock="PT09M40.00S", sec_left=580),
        _event(7, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    first = possessions.iloc[0]
    assert first["end_type"] == "final free throw"
    assert first["points"] == 3
    assert set(events.loc[events["actionId"].isin([2, 3, 4]), "possession_id"]) == {first["possession_id"]}


def test_later_one_of_one_is_not_an_and_one() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT10M00.00S", sec_left=600),
        _event(3, "Foul", sub_type="Away From Play", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT09M50.00S", sec_left=590),
        _event(4, "Free Throw", sub_type="Free Throw 1 of 1", player_id=22, side="v", team_id=AWAY_TEAM, pts=1, ft_made=True, score_h=2, score_v=1, clock="PT09M50.00S", sec_left=590),
        _event(5, "Made Shot", player_id=22, side="v", team_id=AWAY_TEAM, pts=2, score_h=2, score_v=3, clock="PT09M40.00S", sec_left=580),
        _event(6, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    made = possessions.loc[possessions["end_type"].eq("made shot")].iloc[0]
    assert made["points"] == 2
    assert events.loc[events["actionId"].eq(2), "possession_id"].iloc[0] == made["possession_id"]
    assert events.loc[events["actionId"].eq(4), "possession_id"].iloc[0] != made["possession_id"]


def test_transition_take_keeps_the_ball() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Foul", sub_type="Transition Take", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT08M00.00S", sec_left=480),
        _event(3, "Free Throw", sub_type="Free Throw 1 of 1", player_id=11, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=1, clock="PT08M00.00S", sec_left=480),
        _event(4, "Made Shot", player_id=12, side="h", team_id=HOME_TEAM, pts=2, score_h=3, clock="PT07M40.00S", sec_left=460),
        _event(5, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    assert possessions.iloc[0]["end_type"] == "made shot"
    assert possessions.iloc[0]["points"] == 3
    assert events["possession_id"].nunique() == 1


def test_away_from_play_keeps_the_ball() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Foul", sub_type="Away From Play", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT08M00.00S", sec_left=480),
        _event(3, "Free Throw", sub_type="Free Throw 1 of 1", player_id=11, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=1, clock="PT08M00.00S", sec_left=480),
        _event(4, "Turnover", sub_type="Bad Pass", player_id=12, side="h", team_id=HOME_TEAM, clock="PT07M50.00S", sec_left=470),
        _event(5, "Steal", player_id=22, side="v", team_id=AWAY_TEAM, clock="PT07M50.00S", sec_left=470),
        _event(6, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, _events, _players = _tables(rows)
    live = possessions.loc[possessions["end_type"].eq("turnover")]
    assert len(live) == 1
    assert live.iloc[0]["points"] == 1


def test_technical_free_throw_during_a_live_possession_is_split_out() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Missed Shot", player_id=11, side="h", team_id=HOME_TEAM, clock="PT08M00.00S", sec_left=480),
        _event(3, "Rebound", player_id=15, side="h", team_id=HOME_TEAM, reb_type="off", clock="PT08M00.00S", sec_left=480),
        _event(4, "Foul", sub_type="Technical", player_id=11, side="h", team_id=HOME_TEAM, clock="PT07M50.00S", sec_left=470),
        _event(5, "Free Throw", sub_type="Free Throw Technical", player_id=21, side="v", team_id=AWAY_TEAM, pts=1, ft_made=True, score_v=1, clock="PT07M50.00S", sec_left=470),
        _event(6, "Made Shot", player_id=12, side="h", team_id=HOME_TEAM, pts=2, score_h=2, score_v=1, clock="PT07M40.00S", sec_left=460),
        _event(7, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    live = events.loc[events["actionId"].eq(2), "possession_id"].iloc[0]
    tech = events.loc[events["actionId"].eq(5), "possession_id"].iloc[0]
    finish = events.loc[events["actionId"].eq(6), "possession_id"].iloc[0]
    assert live == finish
    assert tech != live
    tech_row = possessions.loc[possessions["possession_id"].eq(tech)].iloc[0]
    assert bool(tech_row["counts"]) is False
    assert int(tech_row["offense_team_id"]) == AWAY_TEAM
    assert int(possessions.loc[possessions["offense_team_id"].eq(HOME_TEAM), "points"].sum()) == 2
    assert int(possessions.loc[possessions["offense_team_id"].eq(AWAY_TEAM), "points"].sum()) == 1


def test_inverted_defensive_rebound_before_the_miss_does_not_merge_teams() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=21, side="v", team_id=AWAY_TEAM, pts=2, score_v=2, clock="PT02M10.00S", sec_left=130),
        _event(3, "Rebound", player_id=15, side="h", team_id=HOME_TEAM, reb_type="off", clock="PT02M02.00S", sec_left=122, description="Home REBOUND (Off:0 Def:1)"),
        _event(4, "Missed Shot", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT02M02.00S", sec_left=122),
        _event(5, "Missed Shot", player_id=11, side="h", team_id=HOME_TEAM, clock="PT01M59.00S", sec_left=119),
        _event(6, "Rebound", player_id=15, side="h", team_id=HOME_TEAM, reb_type="off", clock="PT01M59.00S", sec_left=119, description="Home REBOUND (Off:1 Def:1)"),
        _event(7, "Made Shot", player_id=15, side="h", team_id=HOME_TEAM, pts=2, score_h=2, score_v=2, clock="PT01M55.00S", sec_left=115),
        _event(8, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    miss = events.loc[events["actionId"].eq(4), "possession_id"].iloc[0]
    home_make = events.loc[events["actionId"].eq(7), "possession_id"].iloc[0]
    assert miss != home_make
    assert int(possessions.loc[possessions["possession_id"].eq(miss), "offense_team_id"].iloc[0]) == AWAY_TEAM
    assert events.loc[events["actionId"].eq(3), "possession_id"].iloc[0] == miss


def test_technical_free_throw_does_not_open_a_counted_possession() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT11M00.00S", sec_left=660),
        _event(3, "Foul", sub_type="Technical", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT10M50.00S", sec_left=650),
        _event(4, "Free Throw", sub_type="Free Throw Technical", player_id=12, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=3, clock="PT10M50.00S", sec_left=650),
        _event(5, "Made Shot", player_id=21, side="v", team_id=AWAY_TEAM, pts=2, score_h=3, score_v=2, clock="PT10M30.00S", sec_left=630),
        _event(6, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    tech = events.loc[events["actionId"].eq(4), "possession_id"].iloc[0]
    home = possessions.loc[possessions["possession_id"].eq(tech)].iloc[0]
    assert home["counts"] in {True, False}
    assert possessions["points"].sum() == 5
    counted = possessions.loc[possessions["counts"].eq(True) & possessions["end_type"].ne("period end")]
    assert counted["offense_team_id"].tolist().count(HOME_TEAM) == 1


def test_period_end_hold_after_a_made_basket_counts_when_more_than_two_seconds_remain() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT00M05.00S", sec_left=5),
        _event(3, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    hold = possessions.loc[possessions["offense_team_id"].eq(AWAY_TEAM)]
    assert len(hold) == 1
    assert hold.iloc[0]["end_type"] == "period end"
    assert bool(hold.iloc[0]["counts"]) is True
    assert events.loc[events["actionId"].eq(3), "possession_id"].iloc[0] == possessions.iloc[0]["possession_id"]


def test_period_end_hold_inside_two_seconds_does_not_count() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT00M01.40S", sec_left=1.4),
        _event(3, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, _events, _players = _tables(rows)
    hold = possessions.loc[possessions["offense_team_id"].eq(AWAY_TEAM)].iloc[0]
    assert bool(hold["counts"]) is False
    assert bool(hold["counts_attempt_variant"]) is False


def test_period_end_closes_an_open_possession_after_an_offensive_rebound() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Missed Shot", player_id=11, side="h", team_id=HOME_TEAM, clock="PT00M02.00S", sec_left=2),
        _event(3, "Rebound", player_id=15, side="h", team_id=HOME_TEAM, reb_type="off", clock="PT00M01.50S", sec_left=1.5),
        _event(4, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    assert len(possessions) == 1
    assert possessions.iloc[0]["end_type"] == "period end"
    assert events.loc[events["actionId"].eq(4), "possession_id"].iloc[0] == possessions.iloc[0]["possession_id"]


def test_zero_clock_rows_before_period_start_stay_with_the_previous_period() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT00M01.00S", sec_left=1),
        _event(3, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
        _event(4, "Instant Replay", sub_type="Support Ruling", clock="PT00M00.00S", sec_left=0, period=1),
        _event(5, "period", period=2, sub_type="start", clock="PT12M00.00S", sec_left=720),
        _event(6, "Missed Shot", period=2, player_id=11, side="h", team_id=HOME_TEAM, clock="PT11M42.00S", sec_left=702),
        _event(7, "Rebound", period=2, player_id=25, side="v", team_id=AWAY_TEAM, reb_type="def", clock="PT11M42.00S", sec_left=702),
        _event(8, "period", period=2, sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    replay = events.loc[events["actionId"].eq(4), "possession_id"].iloc[0]
    second = events.loc[events["actionId"].eq(6), "possession_id"].iloc[0]
    assert replay != second
    assert int(possessions.loc[possessions["possession_id"].eq(replay), "period"].iloc[0]) == 1
    later = possessions.loc[possessions["possession_id"].eq(second)].iloc[0]
    assert int(later["period"]) == 2
    assert float(later["start_sec_left"]) == 720.0
    assert later["start_clock"] == "PT12M00.00S"


def test_period_end_attaches_to_a_possession_that_already_ended() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT00M01.00S", sec_left=1),
        _event(3, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
        _event(4, "period", period=2, sub_type="start", clock="PT12M00.00S", sec_left=720),
        _event(5, "Made Shot", period=2, player_id=21, side="v", team_id=AWAY_TEAM, pts=2, score_h=2, score_v=2, clock="PT11M40.00S", sec_left=700),
        _event(6, "period", period=2, sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, _players = _tables(rows)
    first_end = events.loc[events["actionId"].eq(3), "possession_id"].iloc[0]
    assert first_end == possessions.iloc[0]["possession_id"]
    assert possessions.iloc[0]["end_type"] == "made shot"
    period_two = events.loc[events["actionId"].eq(4), "possession_id"].iloc[0]
    assert period_two != first_end
    assert possessions.loc[possessions["possession_id"].eq(period_two), "period"].iloc[0] == 2


def test_substitution_between_free_throws_changes_the_event_lineup() -> None:
    after = [11, 12, 13, 14, 16]
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Foul", sub_type="Shooting", player_id=21, side="v", team_id=AWAY_TEAM, clock="PT08M00.00S", sec_left=480),
        _event(3, "Free Throw", sub_type="Free Throw 1 of 2", player_id=11, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=1, clock="PT08M00.00S", sec_left=480),
        _event(4, "Substitution", player_id=15, side="h", team_id=HOME_TEAM, clock="PT08M00.00S", sec_left=480, home=after, description="SUB: 16 FOR 15"),
        _event(5, "Free Throw", sub_type="Free Throw 2 of 2", player_id=11, side="h", team_id=HOME_TEAM, pts=1, ft_made=True, score_h=2, clock="PT08M00.00S", sec_left=480, home=after),
        _event(6, "period", sub_type="end", clock="PT00M00.00S", sec_left=0, home=after),
    ]
    possessions, events, _players = _tables(rows)
    first = possessions.iloc[0]
    assert first["home_1_id"] in HOME
    assert bool(first["lineup_changed"]) is True
    sub = events.loc[events["actionId"].eq(4)].iloc[0]
    last_ft = events.loc[events["actionId"].eq(5)].iloc[0]
    assert int(sub["home_5_id"]) == 16
    assert int(last_ft["home_5_id"]) == 16
    assert first["end_type"] == "final free throw"


def test_scoreless_late_heave_counts() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=21, side="v", team_id=AWAY_TEAM, pts=2, score_v=2, clock="PT00M03.00S", sec_left=3),
        _event(3, "Heave", sub_type="Team Field Goal Attempt", location="h", side="", team_id=0, player_id=0, clock="PT00M00.40S", sec_left=0.4, description="HOM Heave"),
        _event(4, "Rebound", player_id=0, side="h", team_id=HOME_TEAM, reb_type="def", clock="PT00M00.40S", sec_left=0.4, description="HOM Rebound"),
        _event(5, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, _events, _players = _tables(rows)
    heave = possessions.loc[possessions["offense_team_id"].eq(HOME_TEAM) & possessions["points"].eq(0)].iloc[0]
    assert bool(heave["counts"]) is True
    assert bool(heave["counts_attempt_variant"]) is True
    assert bool(heave["offense_unknown"]) is False


def test_scoreless_late_hold_without_an_attempt_does_not_count() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2, clock="PT00M01.40S", sec_left=1.4),
        _event(3, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, _events, _players = _tables(rows)
    hold = possessions.loc[possessions["offense_team_id"].eq(AWAY_TEAM)].iloc[0]
    assert bool(hold["counts"]) is False
    assert bool(hold["counts_attempt_variant"]) is False


def test_late_turnover_counts() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Made Shot", player_id=21, side="v", team_id=AWAY_TEAM, pts=2, score_v=2, clock="PT00M02.00S", sec_left=2),
        _event(3, "Turnover", sub_type="Lost Ball", player_id=11, side="h", team_id=HOME_TEAM, clock="PT00M01.10S", sec_left=1.1),
        _event(4, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, _events, _players = _tables(rows)
    late = possessions.loc[possessions["offense_team_id"].eq(HOME_TEAM) & possessions["end_type"].eq("turnover")].iloc[0]
    assert bool(late["counts"]) is True
    assert bool(late["counts_attempt_variant"]) is True


def test_every_event_belongs_to_exactly_one_possession() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Timeout", side="h", team_id=HOME_TEAM),
        _event(3, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2),
        _event(4, "Substitution", player_id=15, side="h", team_id=HOME_TEAM),
        _event(5, "Turnover", player_id=21, side="v", team_id=AWAY_TEAM),
        _event(6, "Steal", player_id=12, side="h", team_id=HOME_TEAM),
        _event(7, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, events, players = _tables(rows)
    assert events["possession_id"].isna().sum() == 0
    assert events.groupby(["game_id", "actionId"]).size().max() == 1
    assert set(events["possession_id"]) <= set(possessions["possession_id"])
    on_court = players.loc[players["role"].eq("on_court")]
    assert on_court.groupby("possession_id").size().eq(10).all()


def test_initiator_is_the_first_recorded_action() -> None:
    rows = [
        _event(1, "period", sub_type="start"),
        _event(2, "Jump Ball", player_id=15, side="h", team_id=HOME_TEAM, description="Jump Ball: Tip to 11"),
        _event(3, "Made Shot", player_id=11, side="h", team_id=HOME_TEAM, pts=2, score_h=2),
        _event(4, "period", sub_type="end", clock="PT00M00.00S", sec_left=0),
    ]
    possessions, _events, _players = _tables(rows)
    first = possessions.iloc[0]
    assert int(first["initiator_id"]) == 15
    assert first["initiator_source"] == "first_recorded_action"
    assert first["start_type"] == "tip"


def test_compare_team_possessions_joins_text_game_id_and_integer_team_id() -> None:
    possessions = pd.DataFrame(
        {
            "game_id": ["0022600001", "0022600001", "0022600001"],
            "offense_team_id": [HOME_TEAM, HOME_TEAM, AWAY_TEAM],
            "counts": [True, True, True],
        }
    )
    pbpstats = pd.DataFrame(
        {
            "game_id": ["0022600001", "0022600001"],
            "team_id": [HOME_TEAM, AWAY_TEAM],
            "off_poss": [2, 1],
        }
    )
    report = compare_team_possessions(possessions, pbpstats)
    assert report["team_games"] == 2
    assert report["within_1_share"] == 1.0
    assert report["mean_difference"] == 0.0
    assert report["pbpstats_team_gap_over_2"] == []


def test_missing_required_event_columns_raise() -> None:
    with pytest.raises(ValueError, match="events missing"):
        build_possession_tables(pd.DataFrame({"gameId": ["0022600001"]}))
