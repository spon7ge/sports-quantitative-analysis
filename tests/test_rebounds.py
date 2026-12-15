import pandas as pd
import pytest

from game_simulation_engine.rebounds.rebounds import MISSES, Rebounds, pbp_rebound_counts


def _box(game_ids):
    n = len(game_ids)
    return pd.DataFrame(
        {
            "game_id": list(game_ids),
            "game_date": ["2026-12-01"] * n,
            "team_id": [10] * n,
            "player_id": [7] * n,
            "min": [30.0] * n,
            "oreb": [1.0] * n,
            "dreb": [3.0] * n,
            "fga": [10.0] * n,
            "fgm": [4.0] * n,
            "fta": [2.0] * n,
            "ftm": [1.0] * n,
        }
    )


def _events(rows):
    return pd.DataFrame(rows)


def test_counts_follow_cleaned_player_id_not_team_person_id():
    """Team rows keep the team in personId. The rebounder is player_id."""
    events = _events(
        {
            "gameId": ["g1", "g1", "g1"],
            # actionNumber is not play order on the cleaned feed.
            "actionNumber": [3, 2, 1],
            "actionId": [1, 2, 3],
            "actionType": ["Missed Shot", "Rebound", "Rebound"],
            "shotArea": ["Restricted Area", pd.NA, pd.NA],
            "personId": [1610612744, 1610612744, 1610612744],
            "player_id": [7, 7, 0],
            "teamId": [10, 10, 10],
            "reb_type": ["", "off", "off"],
            "ft_made": [False, False, False],
        }
    )

    counts = pbp_rebound_counts(events, [7])
    row = counts.loc[counts["game_id"].eq("g1")]

    assert row["rim_n"].sum() == 1
    assert row["rim_off"].sum() == 1
    assert row["fg2_n"].sum() == 1
    assert row["fg2_off"].sum() == 1


def test_player_rebound_counts_when_reb_type_says_dead():
    events = _events(
        {
            "gameId": ["g1", "g1", "g1"],
            "actionNumber": [1, 2, 3],
            "actionId": [1, 2, 3],
            "actionType": ["Missed Shot", "Rebound", "Rebound"],
            "shotArea": ["left corner 3", pd.NA, pd.NA],
            "personId": [7, 7, 8],
            "player_id": [7, 7, 8],
            "teamId": [10, 10, 20],
            "reb_type": ["", "dead", "def"],
            "ft_made": [False, False, False],
        }
    )

    counts = pbp_rebound_counts(events, [7, 8])
    row = counts.loc[counts["game_id"].eq("g1")]

    assert row["corner3_n"].sum() == 2
    assert row["corner3_off"].sum() == 1
    assert row["fg3_n"].sum() == 2
    assert row["fg3_off"].sum() == 1


def test_made_free_throw_does_not_create_an_ft_miss():
    events = _events(
        {
            "gameId": ["g1", "g1", "g1", "g1"],
            "actionNumber": [1, 2, 3, 4],
            "actionId": [1, 2, 3, 4],
            "actionType": ["Free Throw", "Rebound", "Free Throw", "Rebound"],
            "shotArea": [pd.NA, pd.NA, pd.NA, pd.NA],
            "personId": [7, 8, 7, 8],
            "player_id": [7, 8, 7, 8],
            "teamId": [10, 20, 10, 20],
            "reb_type": ["", "off", "", "def"],
            "ft_made": [True, False, False, False],
        }
    )

    counts = pbp_rebound_counts(events, [7, 8])
    row = counts.loc[counts["game_id"].eq("g1")]

    assert row["ft_n"].sum() == 1
    assert row["ft_off"].sum() == 0


def test_heave_does_not_count_as_a_missed_shot():
    events = _events(
        {
            "gameId": ["g1", "g1", "g1"],
            "actionNumber": [1, 2, 3],
            "actionId": [1, 2, 3],
            "actionType": ["Missed Shot", "Heave", "Rebound"],
            "shotArea": ["Restricted Area", "center 3", pd.NA],
            "personId": [7, 7, 8],
            "player_id": [7, 7, 8],
            "teamId": [10, 10, 20],
            "reb_type": ["", "", "def"],
            "ft_made": [False, False, False],
        }
    )

    counts = pbp_rebound_counts(events, [7, 8])
    row = counts.loc[counts["game_id"].eq("g1")]

    assert row["rim_n"].sum() == 1
    assert row["rim_off"].sum() == 0
    assert row["above_break3_n"].sum() == 0
    assert row["ft_n"].sum() == 0


def test_older_feed_uses_person_id_and_team_id():
    events = _events(
        {
            "gameId": ["g1", "g1", "g1", "g1", "g1"],
            "actionNumber": [1, 2, 3, 4, 5],
            "actionType": ["Missed Shot", "Rebound", "Missed Shot", "Rebound", "Rebound"],
            "shotArea": ["Paint(Non-RA)", pd.NA, "Paint(Non-RA)", pd.NA, pd.NA],
            "personId": [7, 8, 7, 9, 1610612744],
            "teamId": [10, 10, 10, 20, 10],
        }
    )

    counts = pbp_rebound_counts(events, [8, 9])
    row = counts.loc[counts["game_id"].eq("g1")]

    assert row["paint_n"].sum() == 2
    assert row["paint_off"].sum() == 1
    assert row["fg2_n"].sum() == 2
    assert row["fg2_off"].sum() == 1


def test_missing_box_games_warn_and_ids_match_as_strings():
    events = _events(
        {
            "gameId": ["1", "1"],
            "actionNumber": [1, 2],
            "actionId": [1, 2],
            "actionType": ["Missed Shot", "Rebound"],
            "shotArea": ["mid-range center", pd.NA],
            "personId": [1610612744, 1610612744],
            "player_id": [7, 7],
            "teamId": [10, 10],
            "reb_type": ["", "def"],
            "ft_made": [False, False],
        }
    )

    with pytest.warns(UserWarning, match=r"1 box games have no play-by-play"):
        model = Rebounds(_box([1, 2]), pbp=events)

    assert model.misses["game_id"].tolist() == ["1"]


def test_no_matching_game_is_an_error():
    events = _events(
        {
            "gameId": ["other"],
            "actionNumber": [1],
            "actionId": [1],
            "actionType": ["Rebound"],
            "shotArea": [pd.NA],
            "personId": [7],
            "player_id": [7],
            "teamId": [10],
            "reb_type": ["def"],
            "ft_made": [False],
        }
    )

    with pytest.raises(ValueError, match="no play-by-play gameId matches"):
        Rebounds(_box(["g1"]), pbp=events)


def test_from_logs_uses_the_box_score_fallback():
    rebounds = Rebounds.from_logs("2026-27")
    rates = rebounds.league_rates(before="2026-12-13")
    factors = [f"{miss}_factor" for miss in MISSES]

    assert rebounds.misses is None
    assert rates[factors].eq(1.0).all()


def test_box_mode_keeps_miss_factors_at_one():
    direct = Rebounds(_box(["g1"]))
    from_logs = Rebounds.from_logs("2026-27", pbp=None)
    factors = [f"{miss}_factor" for miss in MISSES]

    assert direct.misses is None
    assert from_logs.misses is None
    assert direct.league_rates()[factors].eq(1.0).all()
    assert from_logs.league_rates(before="2026-12-13")[factors].eq(1.0).all()
