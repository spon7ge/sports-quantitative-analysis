"""The play-by-play clean keeps the feed clock, PT12M00.00S."""

from pathlib import Path

import pandas as pd

from src.pbp_clean import A, H, LABELS, build_id_map, load, merge_logs


def test_load_reads_the_iso_period_clock(tmp_path: Path) -> None:
    path = tmp_path / "pbp.parquet"
    pd.DataFrame(
        {
            "gameId": ["g", "g", "g"],
            "actionId": [1, 2, 3],
            "clock": ["PT12M00.00S", "PT11M48.00S", "12:00"],
            "period": [1, 1, 1],
            "description": ["Jump ball", "MISS shot", "tip"],
            "subType": ["", "Jump Shot", ""],
            "actionType": ["Jump Ball", "Missed Shot", "Jump Ball"],
            "personId": [1631105, 1628381, 1631105],
            "teamId": [1610612765, 1610612765, 1610612765],
        }
    ).to_parquet(path)

    loaded = load(path)

    assert loaded.sec_left.tolist()[:2] == [720.0, 708.0]
    assert loaded.elapsed.tolist()[:2] == [0.0, 12.0]
    assert pd.isna(loaded.sec_left.iloc[2])


def test_merge_logs_leaves_starter_unknown_when_the_box_score_lists_nobody() -> None:
    played = {
        "gameId": ["g1"],
        "player_id": [1],
        "team_id": [10],
        "player_name": ["Played"],
        "starter": [True],
        "side": ["h"],
        "seconds": [60.0],
        **{name: [1] for name in LABELS.values()},
    }
    box_stats = {name: [1, 0] for name in LABELS}
    logs = pd.DataFrame(
        {
            "game_id": ["g1", "g2"],
            "player_id": [1, 2],
            "team_id": [10, 11],
            "player_name": ["Played", "Unknown"],
            "game_date": ["2026-01-01", "2026-01-02"],
            "matchup": ["BOS vs. DET", "DET @ BOS"],
            "pos": ["G", "G"],
            "start_position": ["G", ""],
            "game_total": [200, 200],
            "player_team_spread": [1.5, 1.5],
            **box_stats,
        }
    )

    merged = merge_logs(pd.DataFrame(played), logs)

    unknown = merged.loc[merged.gameId.eq("g2"), "starter"]
    assert unknown.isna().all()

    matched = merge_logs(pd.DataFrame(played), logs[logs.game_id.eq("g1")])
    assert matched.starter.tolist() == [True]


def test_build_id_map_skips_rows_with_no_player_name() -> None:
    unnamed = {
        "player_id": [259],
        "team_id": [0],
        "playerName": [None],
        "playerNameI": [None],
        "actionType": ["Instant Replay"],
        "side": [""],
        "home_team_id": [1],
        "away_team_id": [2],
        **{column: [None] for column in H + A},
    }

    mapping, unresolved = build_id_map(pd.DataFrame(unnamed))

    assert mapping == {}
    assert unresolved == []
