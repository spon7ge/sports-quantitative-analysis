import pandas as pd
import pytest
from game_simulation_engine.assists.assists import Assists, pbp_assisted_counts


def _shots(rows):
    return pd.DataFrame(rows, columns=["gameId", "personId", "actionType", "description", "shotArea"])


def test_games_with_no_assist_text_are_dropped_from_the_counts():
    events = _shots(
        [
            ["g1", 7, "Made Shot", "Driving Layup (Holiday 1 AST)", "Restricted Area"],
            ["g2", 7, "Made Shot", "Cutting Dunk Shot", "Restricted Area"],
        ]
    )

    with pytest.warns(UserWarning, match="no assist text"):
        counts = pbp_assisted_counts(events)

    assert list(counts["game_id"]) == ["g1"]
    assert counts.loc[0, "rim"] == 1
    assert counts.loc[0, "rim_ast"] == 1


def test_an_unassisted_make_stays_when_the_game_has_another_assist():
    events = _shots(
        [
            ["g1", 7, "Made Shot", "Dunk Shot", "Restricted Area"],
            ["g1", 8, "Made Shot", "Jump Shot (Holiday 1 AST)", "Restricted Area"],
        ]
    )

    counts = pbp_assisted_counts(events).set_index("player_id")

    assert counts.loc[7, "rim"] == 1
    assert counts.loc[7, "rim_ast"] == 0
    assert counts.loc[8, "rim_ast"] == 1


def test_assist_id_marks_the_make_without_parsing_the_description():
    events = pd.DataFrame(
        {
            "gameId": ["g1", "g1"],
            "player_id": [7, 8],
            "actionType": ["Made Shot", "Made Shot"],
            "shotArea": ["Restricted Area", "Restricted Area"],
            "assist_id": [8, 0],
        }
    )

    counts = pbp_assisted_counts(events).set_index("player_id")

    assert counts.loc[7, "rim"] == 1
    assert counts.loc[7, "rim_ast"] == 1
    assert counts.loc[8, "rim_ast"] == 0


def test_from_logs_uses_the_box_score_fallback():
    assists = Assists.from_logs("2026-27")
    league = assists.league_rates(before="2026-12-13")

    assert not assists.pbp
    assert list(league.index) == ["ast_rate"]
    assert 0 < league["ast_rate"] < 1


def test_a_feed_with_no_assist_text_still_raises():
    events = _shots(
        [
            ["g1", 7, "Made Shot", "Cutting Dunk Shot", "Restricted Area"],
        ]
    )

    with pytest.raises(ValueError, match="assist"):
        pbp_assisted_counts(events)
