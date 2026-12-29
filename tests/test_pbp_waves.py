"""Fetched raw play-by-play is cleaned, then handed to the new cleaner."""

from pathlib import Path

import pandas as pd
from src.pbp_clean import load
from src.pbp_cleaning import clean_pbp
from src.pipeline import pbp as pbp_pipeline
from src.pipeline.pbp import clean_fetched_pbp
from tests.test_pbp_lineups import (
    HOME_ID,
    _openers,
    _rotation_with_return,
    _row,
)
from tests.test_pbp_lineups import (
    _box as _lineup_box,
)


def _box() -> pd.DataFrame:
    rows = []
    for team, names in (
        ("BOS", ["A One", "A Two", "A Three", "A Four", "A Five"]),
        ("DET", ["B One", "B Two", "B Three", "B Four", "B Five"]),
    ):
        for index, name in enumerate(names):
            rows.append(
                {
                    "game_id": "0022600001",
                    "team_abbreviation": team,
                    "player_id": 100 + len(rows),
                    "player_name": name,
                    "start_position": ["G", "G", "F", "F", "C"][index],
                }
            )
    return pd.DataFrame(rows)


def _raw() -> pd.DataFrame:
    box = _box()
    rows = []
    for number, row in enumerate(box.itertuples(index=False), start=1):
        rows.append(
            {
                "gameId": row.game_id,
                "actionId": number,
                "period": 1,
                "clock": "PT12M00.00S" if number == 1 else "PT11M48.00S",
                "teamId": 1610612738 if row.team_abbreviation == "BOS" else 1610612765,
                "teamTricode": row.team_abbreviation,
                "personId": row.player_id,
                "playerName": row.player_name.split()[-1],
                "playerNameI": row.player_name[0] + ". " + row.player_name.split()[-1],
                "actionType": "Rebound",
                "subType": "Offensive",
                "description": f"{row.player_name.split()[-1]} REBOUND (Off:1 Def:0)",
                "scoreHome": 0,
                "scoreAway": 0,
                "xLegacy": 0,
                "yLegacy": 0,
                "shotDistance": 0,
                "shotValue": 0,
                "location": "h" if row.team_abbreviation == "BOS" else "v",
            }
        )
    return pd.DataFrame(rows)


def test_old_cleaner_keeps_the_feed_clock_for_the_new_cleaner() -> None:
    cleaned = clean_pbp(_raw(), _box())

    assert cleaned.clock.tolist()[0] == "PT12M00.00S"
    assert cleaned.player_1.notna().all()


def test_wave_two_file_is_readable_by_the_new_cleaner(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.parquet"
    logs_path = tmp_path / "logs.parquet"
    cleaned_path = tmp_path / "cleaned.parquet"
    _raw().to_parquet(raw_path, index=False)
    _box().to_parquet(logs_path, index=False)

    clean_fetched_pbp(raw_path, logs_path, cleaned_path)
    loaded = load(cleaned_path)

    assert loaded.sec_left.tolist()[0] == 720.0
    assert loaded.player_1.notna().all()


def test_wave_two_keeps_the_games_it_can_line_up(tmp_path: Path) -> None:
    raw = pd.concat(
        [_raw(), _raw().assign(gameId="0022600265")],
        ignore_index=True,
    )
    raw_path = tmp_path / "raw.parquet"
    cleaned_path = tmp_path / "cleaned.parquet"
    raw.to_parquet(raw_path, index=False)
    _box().to_parquet(tmp_path / "logs.parquet", index=False)

    clean_fetched_pbp(raw_path, tmp_path / "logs.parquet", cleaned_path)

    written = pd.read_parquet(cleaned_path)
    assert set(written.gameId) == {"0022600001"}


def test_repaired_game_fetches_its_own_rotation_when_another_game_was_filled(
    tmp_path: Path, monkeypatch
) -> None:
    rows = _openers()
    rows.extend(
        [
            _row(
                20,
                "PT08M00.00S",
                "HOM",
                HOME_ID["A Five"],
                "Substitution",
                "SUB: A Six FOR A Five",
            ),
            _row(
                21,
                "PT07M40.00S",
                "HOM",
                HOME_ID["A Six"],
                "Made Shot",
                "Six Layup (2 PTS)",
                sub_type="Layup",
            ),
            _row(22, "PT06M00.00S", "HOM", HOME_ID["A One"], "Rebound", "One REBOUND"),
            _row(
                23, "PT04M00.00S", "HOM", HOME_ID["A Five"], "Rebound", "Five REBOUND"
            ),
            _row(
                24,
                "PT03M40.00S",
                "HOM",
                HOME_ID["A Five"],
                "Made Shot",
                "Five Layup (2 PTS)",
                sub_type="Layup",
            ),
        ]
    )
    raw_path = tmp_path / "raw.parquet"
    cleaned_path = tmp_path / "cleaned.parquet"
    pd.DataFrame(rows).to_parquet(raw_path, index=False)
    _lineup_box().to_parquet(tmp_path / "logs.parquet", index=False)
    other_rotation = _rotation_with_return().assign(GAME_ID="0022600265")
    fetched: list[list[str]] = []

    def fake_fetch(game_ids: list[str]) -> pd.DataFrame:
        fetched.append(list(game_ids))
        return _rotation_with_return()

    monkeypatch.setattr(pbp_pipeline, "fetch_rotations", fake_fetch)

    clean_fetched_pbp(
        raw_path,
        tmp_path / "logs.parquet",
        cleaned_path,
        rotation=other_rotation,
    )

    written = pd.read_parquet(cleaned_path)
    five = {
        written.loc[written.actionId.eq(22), f"player_{n}"].iloc[0] for n in range(1, 6)
    }
    assert fetched == [["0022600999"]]
    assert "A Five" in five
    assert "A Six" not in five
