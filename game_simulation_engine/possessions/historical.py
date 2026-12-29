"""Build historical possession tables from cleaned play-by-play events.

Reads ``data/PlayByPlay/built/sXX/events.parquet`` and writes
``data/PlayByPlay/possessions/sXX/``. Does not change the source events
or ``possessions.py``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from game_simulation_engine.data.loaders_helpers import ROOT, built_season_file

LINEUP_HOME = [f"home_{index}_id" for index in range(1, 6)]
LINEUP_AWAY = [f"away_{index}_id" for index in range(1, 6)]
LINEUP_IDS = [*LINEUP_HOME, *LINEUP_AWAY]
REQUIRED_EVENT_COLUMNS = (
    "gameId",
    "actionId",
    "period",
    "clock",
    "sec_left",
    "dur",
    "actionType",
    "subType",
    "player_id",
    "team_id",
    "side",
    "location",
    "description",
    "pts",
    "ft_made",
    "reb_type",
    "assist_id",
    "score_h",
    "score_v",
    "home_team_id",
    "away_team_id",
    *LINEUP_IDS,
)
ADMIN_ACTIONS = {
    "period",
    "Substitution",
    "Timeout",
    "Instant Replay",
    "Ejection",
}
COMPANION_ACTIONS = {"Steal", "Block"}
SEQUENCE_SKIP = ADMIN_ACTIONS | COMPANION_ACTIONS | {"Violation"}
RETAINED_FOULS = {
    "Flagrant Type 1",
    "Flagrant Type 2",
    "Clear Path",
    "Defense 3 Second",
    "Transition Take",
    "Personal Take",
    "Away From Play",
}
AND_ONE_WINDOW = 5.0
TECHNICAL_FOULS = {
    "Technical",
    "Double Technical",
    "Delay Technical",
    "Hanging Technical",
    "Too Many Players Technical",
}
_FT_OF = re.compile(r"(\d+)\s+of\s+(\d+)", re.I)
_REB_COUNT = re.compile(r"Off:(\d+)\s+Def:(\d+)")
LIVE_OFFENSE_ACTIONS = {"Made Shot", "Missed Shot", "Free Throw", "Turnover", "Heave"}
PBPSTATS_TEAM_GAMES = ROOT / "data" / "pbpstats" / "team_games" / "pbpstats_team_game.parquet"
SILVER_GAMELOGS = ROOT / "data" / "silver" / "nba"


def possessions_dir(season: str, root: Path | None = None) -> Path:
    base = ROOT if root is None else Path(root)
    return base / "data" / "PlayByPlay" / "possessions" / f"s{season[-2:]}"


def team_games_from_possessions(season: str, root: Path | None = None) -> pd.DataFrame:
    """Team-game counts from possessions with counts=true.

    Home, away, and periods come from built events, because the possession
    table does not store them. Counted possessions with unknown offense are
    left out of the team totals. The table matches Possessions team_games:
    gameId, side, poss, periods, home_team_id, away_team_id.
    """
    folder = possessions_dir(season, root)
    possessions_path = folder / "possessions.parquet"
    if not possessions_path.is_file():
        raise FileNotFoundError(f"possession tables are missing: {possessions_path}")
    events = load_season_events(season, root)
    possessions = pd.read_parquet(possessions_path)
    _require_columns(possessions, ("game_id", "offense_team_id", "counts"), "possessions")
    _require_columns(events, ("gameId", "period", "home_team_id", "away_team_id"), "events")

    counted = possessions.loc[possessions["counts"].eq(True)].copy()
    counted = counted.loc[counted["offense_team_id"].notna()].copy()
    counted["game_id"] = counted["game_id"].map(_game_id)
    counted["offense_team_id"] = counted["offense_team_id"].astype("int64")
    counts = (
        counted.groupby(["game_id", "offense_team_id"], as_index=False)
        .size()
        .rename(columns={"size": "poss"})
    )

    events = events.copy()
    events["gameId"] = events["gameId"].map(_game_id)
    meta = events.groupby("gameId", as_index=False).agg(
        periods=("period", "max"),
        home_team_id=("home_team_id", "first"),
        away_team_id=("away_team_id", "first"),
    )
    meta["home_team_id"] = meta["home_team_id"].astype("int64")
    meta["away_team_id"] = meta["away_team_id"].astype("int64")
    meta["periods"] = meta["periods"].astype("int64")

    rows = []
    missing_sides = []
    for game in meta.itertuples(index=False):
        home_poss = counts.loc[
            counts["game_id"].eq(game.gameId) & counts["offense_team_id"].eq(game.home_team_id),
            "poss",
        ]
        away_poss = counts.loc[
            counts["game_id"].eq(game.gameId) & counts["offense_team_id"].eq(game.away_team_id),
            "poss",
        ]
        if home_poss.empty or away_poss.empty:
            missing_sides.append(game.gameId)
            continue
        rows.append(
            {
                "gameId": game.gameId,
                "side": "h",
                "poss": int(home_poss.iloc[0]),
                "periods": int(game.periods),
                "home_team_id": int(game.home_team_id),
                "away_team_id": int(game.away_team_id),
            }
        )
        rows.append(
            {
                "gameId": game.gameId,
                "side": "v",
                "poss": int(away_poss.iloc[0]),
                "periods": int(game.periods),
                "home_team_id": int(game.home_team_id),
                "away_team_id": int(game.away_team_id),
            }
        )
    if missing_sides:
        raise ValueError(f"counted possessions missing a team side: {missing_sides[:8]}")
    if not rows:
        raise ValueError(f"no team-game possession counts for {season}")
    return pd.DataFrame(rows)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing {missing}")


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _int(value) -> int:
    if value is None or pd.isna(value):
        return 0
    return int(value)


def _game_id(value) -> str:
    text = _text(value)
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit():
        return text.zfill(10)
    return text


def _lineup(row) -> tuple[int, ...]:
    return tuple(_int(row[column]) for column in LINEUP_IDS)


def _lineup_flags(ids: tuple[int, ...]) -> tuple[bool, bool]:
    missing = any(player_id <= 0 for player_id in ids)
    home = ids[:5]
    away = ids[5:]
    inconsistent = (
        (not missing)
        and (
            len(set(home)) != 5
            or len(set(away)) != 5
            or bool(set(home) & set(away))
        )
    )
    return missing, inconsistent


def _team_from_side(row, side: str) -> int:
    if side == "h":
        return _int(row["home_team_id"])
    if side == "v":
        return _int(row["away_team_id"])
    return 0


def _event_team(row) -> int:
    team_id = _int(row["team_id"])
    if team_id > 0:
        return team_id
    side = _text(row["side"]) or _text(row["location"])
    return _team_from_side(row, side)


def _is_admin(row) -> bool:
    return _text(row["actionType"]) in ADMIN_ACTIONS


def _is_technical_ft(row) -> bool:
    return _text(row["actionType"]) == "Free Throw" and "Technical" in _text(row["subType"])


def _is_technical_foul(row) -> bool:
    return _text(row["actionType"]) == "Foul" and _text(row["subType"]) in TECHNICAL_FOULS


def _reb_counts(row) -> tuple[int, int] | None:
    match = _REB_COUNT.search(_text(row["description"]))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _next_shot_index(rows: list[dict], start: int) -> int | None:
    for cursor in range(start, len(rows)):
        action = _text(rows[cursor]["actionType"])
        if action in {"Made Shot", "Missed Shot", "Heave"}:
            return cursor
        if action in {"Turnover", "Free Throw", "period"}:
            return None
    return None


def _prepare_rows(rows: list[dict]) -> tuple[list[dict], set[int]]:
    """Correct rebounds that the feed records before the shot they belong to."""

    premature: set[int] = set()
    inverted: set[int] = set()
    for index, row in enumerate(rows):
        if _text(row["actionType"]) != "Rebound":
            continue
        shot_index = _next_shot_index(rows, index + 1)
        if shot_index is None:
            continue
        rebound_team = _event_team(row)
        shot_team = _event_team(rows[shot_index])
        if rebound_team <= 0 or shot_team <= 0 or rebound_team == shot_team:
            continue
        counts = _reb_counts(row)
        duplicate = False
        if counts is not None:
            player_id = _int(row["player_id"])
            for later in rows[shot_index + 1 : shot_index + 6]:
                if (
                    _text(later["actionType"]) == "Rebound"
                    and _int(later["player_id"]) == player_id
                    and _reb_counts(later) == counts
                ):
                    duplicate = True
                    break
        if duplicate:
            premature.add(_int(row["actionId"]))
        else:
            inverted.add(_int(row["actionId"]))

    ordered: list[dict] = []
    held: list[dict] = []
    index = 0
    while index < len(rows):
        row = rows[index]
        if _int(row["actionId"]) in inverted:
            held.append(row)
            index += 1
            continue
        ordered.append(row)
        if held and _text(row["actionType"]) in {"Made Shot", "Missed Shot", "Heave"}:
            cursor = index + 1
            while cursor < len(rows) and _text(rows[cursor]["actionType"]) in COMPANION_ACTIONS:
                ordered.append(rows[cursor])
                cursor += 1
            ordered.extend(held)
            held.clear()
            index = cursor
            continue
        index += 1
    ordered.extend(held)
    return ordered, premature


def _infer_end(events: list[dict]) -> str:
    for row in reversed(events):
        action = _text(row["actionType"])
        if action == "Made Shot":
            return "made shot"
        if action == "Turnover":
            return "turnover"
        if action == "Rebound" and _text(row["reb_type"]) == "def":
            return "defensive rebound"
        if action == "Free Throw" and bool(row["ft_made"]):
            return "final free throw"
        if action in {"Missed Shot", "Heave"}:
            return "defensive rebound"
    return "period end"


def _ft_numbers(sub_type: str) -> tuple[int, int] | None:
    match = _FT_OF.search(sub_type)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _last_foul_subtype(events: list[dict], index: int) -> str:
    for cursor in range(index - 1, -1, -1):
        action = _text(events[cursor]["actionType"])
        if action == "Foul":
            return _text(events[cursor]["subType"])
        if action in {"Made Shot", "Missed Shot", "Turnover", "Heave", "Rebound", "period"}:
            break
        if action == "Free Throw" and not _is_technical_ft(events[cursor]):
            break
    return ""


def _and_one(events: list[dict], index: int) -> bool:
    shot = events[index]
    team_id = _event_team(shot)
    start_sec = float(shot["sec_left"]) if not pd.isna(shot["sec_left"]) else 0.0
    if team_id <= 0:
        return False
    for cursor in range(index + 1, len(events)):
        row = events[cursor]
        action = _text(row["actionType"])
        if action in SEQUENCE_SKIP or action in {"Foul", "Violation"}:
            continue
        sec_left = float(row["sec_left"]) if not pd.isna(row["sec_left"]) else start_sec
        if start_sec - sec_left > AND_ONE_WINDOW:
            return False
        if _retained_free_throw(events, cursor):
            continue
        if action == "Free Throw":
            return _text(row["subType"]) == "Free Throw 1 of 1" and _event_team(row) == team_id
        other = _event_team(row)
        if other > 0 and other != team_id:
            return False
        if action in {"Made Shot", "Missed Shot", "Heave", "Turnover", "Rebound", "Free Throw"}:
            return False
    return False


def _later_free_throw(events: list[dict], index: int) -> bool:
    technical = _is_technical_ft(events[index])
    for cursor in range(index + 1, len(events)):
        action = _text(events[cursor]["actionType"])
        if action in SEQUENCE_SKIP:
            continue
        if action == "Free Throw":
            if technical:
                return _is_technical_ft(events[cursor])
            return not _is_technical_ft(events[cursor])
        return False
    return False


def _retain_after_ft(events: list[dict], index: int) -> bool:
    return _retained_free_throw(events, index)


def _retained_free_throw(events: list[dict], index: int) -> bool:
    row = events[index]
    if _text(row["actionType"]) != "Free Throw":
        return False
    if _is_technical_ft(row):
        return True
    foul = _last_foul_subtype(events, index)
    if foul in RETAINED_FOULS or foul in TECHNICAL_FOULS or "Flagrant" in foul or "Take" in foul:
        return True
    sub_type = _text(row["subType"])
    return "Flagrant" in sub_type or "Technical" in sub_type or "Clear Path" in sub_type


def _start_type(previous_end: str | None, previous_steal: bool, opening: list[dict]) -> str:
    if any(_text(row["actionType"]) == "Jump Ball" for row in opening):
        return "tip"
    if previous_end in {"made shot", "final free throw"}:
        return "made basket"
    if previous_end == "defensive rebound":
        return "defensive rebound"
    if previous_end == "turnover" and previous_steal:
        return "steal"
    return "dead ball"


def _first_player(events: list[dict]) -> int | None:
    for row in events:
        player_id = _int(row["player_id"])
        if player_id > 0:
            return player_id
    return None


def _offense_team(events: list[dict]) -> int:
    for index, row in enumerate(events):
        action = _text(row["actionType"])
        if action == "Free Throw" and _retained_free_throw(events, index):
            continue
        if action in {"Made Shot", "Missed Shot", "Free Throw", "Turnover", "Heave"}:
            team_id = _event_team(row)
            if team_id > 0:
                return team_id
        if action == "Rebound" and _text(row["reb_type"]) == "off":
            team_id = _event_team(row)
            if team_id > 0:
                return team_id
    for row in events:
        if _text(row["actionType"]) == "Jump Ball":
            description = _text(row["description"])
            if "Tip to" in description:
                for later in events:
                    if _text(later["actionType"]) in {"Made Shot", "Missed Shot", "Turnover", "Heave"}:
                        team_id = _event_team(later)
                        if team_id > 0:
                            return team_id
    return 0


def _retained_foul(row: dict) -> bool:
    if _text(row["actionType"]) != "Foul":
        return False
    sub_type = _text(row["subType"])
    return (
        sub_type in RETAINED_FOULS
        or sub_type in TECHNICAL_FOULS
        or "Flagrant" in sub_type
        or "Take" in sub_type
        or "Technical" in sub_type
    )


def _waits_for_live_play(events: list[dict], index: int) -> bool:
    row = events[index]
    return _retained_foul(row) or _retained_free_throw(events, index)


def _ender_id(events: list[dict], end_type: str) -> int | None:
    wanted = {
        "made shot": {"Made Shot"},
        "defensive rebound": {"Rebound"},
        "turnover": {"Turnover"},
        "final free throw": {"Free Throw"},
        "period end": {"Made Shot", "Missed Shot", "Free Throw", "Turnover", "Rebound", "Heave", "Foul"},
    }[end_type]
    for row in reversed(events):
        if _text(row["actionType"]) in wanted:
            player_id = _int(row["player_id"])
            return player_id if player_id > 0 else None
    return None


def _technical_only(events: list[dict]) -> bool:
    live = [
        row
        for row in events
        if _text(row["actionType"]) not in ADMIN_ACTIONS | COMPANION_ACTIONS | {"Foul", "Jump Ball", "Violation"}
    ]
    if not live:
        return any(_text(row["actionType"]) == "Foul" and _text(row["subType"]) in TECHNICAL_FOULS for row in events)
    return all(_is_technical_ft(row) or _text(row["reb_type"]) == "dead" for row in live)


def _has_attempt_ft_or_turnover(events: list[dict]) -> bool:
    return any(_text(row["actionType"]) in {"Made Shot", "Missed Shot", "Heave", "Free Throw", "Turnover"} for row in events)


def _counts(
    points: int,
    start_sec: float,
    events: list[dict],
    apply_late_rule: bool,
    late_cutoff: float = 2,
) -> bool:
    if _technical_only(events):
        return False
    if apply_late_rule and points == 0 and start_sec <= late_cutoff:
        return False
    return True


def _foul_only(events: list[dict]) -> bool:
    live = [
        _text(row["actionType"])
        for row in events
        if _text(row["actionType"]) not in ADMIN_ACTIONS | COMPANION_ACTIONS | {"Jump Ball"}
    ]
    return bool(live) and all(action in {"Foul", "Violation"} for action in live)


def _has_heave(events: list[dict]) -> bool:
    return any(_text(row["actionType"]) == "Heave" for row in events)


def _counts_attempt_variant(start_sec: float, end_type: str, events: list[dict]) -> bool:
    if _has_attempt_ft_or_turnover(events):
        return True
    return end_type == "period end" and start_sec > 2


def _new_possession(game_id: str, number: int, start_type: str, score_h: int, score_v: int) -> dict:
    return {
        "game_id": game_id,
        "number": number,
        "possession_id": f"{game_id}_{number}",
        "start_type": start_type,
        "score_before_home": score_h,
        "score_before_away": score_v,
        "events": [],
        "closed": False,
        "end_type": None,
        "steal": False,
    }


def _close(possession: dict, end_type: str) -> None:
    possession["closed"] = True
    possession["end_type"] = end_type


def _other_team(row: dict, team_id: int) -> int:
    home = _int(row["home_team_id"])
    away = _int(row["away_team_id"])
    if team_id == home:
        return away
    if team_id == away:
        return home
    return 0


def _holder_after(possession: dict) -> int:
    events = possession["events"]
    if not events:
        return int(possession.get("hold_team_id") or 0)
    offense = _offense_team(events)
    end_type = possession["end_type"]
    if end_type in {"made shot", "final free throw", "turnover"}:
        return _other_team(events[-1], offense)
    if end_type == "defensive rebound":
        for row in reversed(events):
            if _text(row["actionType"]) == "Rebound":
                return _event_team(row)
    return 0


_CLOCK_SKIP = {"period", "Instant Replay", "Substitution", "Timeout"}
_END_ACTION = {
    "made shot": "Made Shot",
    "turnover": "Turnover",
    "defensive rebound": "Rebound",
    "final free throw": "Free Throw",
}


def _period_length(period: int) -> float:
    return 300.0 if period > 4 else 720.0


def _period_clock(period: int) -> str:
    return "PT05M00.00S" if period > 4 else "PT12M00.00S"


def _ending_event(possession: dict) -> dict | None:
    wanted = _END_ACTION.get(possession.get("end_type") or "")
    last = None
    for row in reversed(possession["events"]):
        action = _text(row["actionType"])
        if action in _CLOCK_SKIP:
            continue
        if last is None:
            last = row
        if wanted is None:
            if action in {"Made Shot", "Missed Shot", "Heave", "Turnover", "Rebound", "Free Throw"}:
                return row
            continue
        if action == wanted:
            return row
    return last


def _close_seconds(possession: dict) -> float:
    row = _ending_event(possession)
    if row is not None and not pd.isna(row["sec_left"]):
        return float(row["sec_left"])
    if possession.get("hold_seconds") is not None:
        return float(possession["hold_seconds"])
    return 0.0


def _clock_at_close(possession: dict) -> str:
    row = _ending_event(possession)
    if row is not None:
        return _text(row["clock"])
    if possession.get("hold_clock"):
        return str(possession["hold_clock"])
    return ""


def _period_of(possession: dict) -> int:
    for row in reversed(possession["events"]):
        return _int(row["period"])
    if possession.get("hold_row") is not None:
        return _int(possession["hold_row"]["period"])
    return 0


def segment_game(events: pd.DataFrame) -> list[dict]:
    """Assign every event in one game to exactly one possession."""

    rows = events.sort_values("actionId", kind="stable").to_dict("records")
    if not rows:
        return []
    rows, premature_rebounds = _prepare_rows(rows)
    game_id = _game_id(rows[0]["gameId"])
    possessions: list[dict] = []
    current: dict | None = None
    pending: list[dict] = []
    previous_end: str | None = None
    previous_steal = False
    previous_offense = 0
    previous_close_sec: float | None = None
    previous_close_clock: str | None = None
    previous_close_period: int | None = None
    score_h = 0
    score_v = 0
    number = 0
    rebound_counts: dict[int, tuple[int, int]] = {}

    def effective_reb_type(row: dict) -> str:
        recorded = _text(row["reb_type"])
        player_id = _int(row["player_id"])
        counts = _reb_counts(row)
        if counts is None or player_id <= 0:
            return recorded
        previous = rebound_counts.get(player_id, (0, 0))
        inferred = recorded
        if counts[1] > previous[1] and counts[0] == previous[0]:
            inferred = "def"
        elif counts[0] > previous[0] and counts[1] == previous[1]:
            inferred = "off"
        rebound_counts[player_id] = counts
        return inferred

    def open_possession(start_rows: list[dict]) -> dict:
        nonlocal number, current
        number += 1
        opening = start_rows + pending
        possession = _new_possession(
            game_id,
            number,
            _start_type(previous_end, previous_steal, opening),
            score_h,
            score_v,
        )
        possession["previous_end"] = previous_end
        possession["previous_steal"] = previous_steal
        possession["prev_offense"] = previous_offense
        possession["prev_close_sec"] = previous_close_sec
        possession["prev_close_clock"] = previous_close_clock
        possession["prev_close_period"] = previous_close_period
        possession["events"].extend(pending)
        pending.clear()
        current = possession
        possessions.append(possession)
        return possession

    for index, row in enumerate(rows):
        action = _text(row["actionType"])
        sub_type = _text(row["subType"])
        incoming_h = _int(row["score_h"]) if not pd.isna(row["score_h"]) else score_h
        incoming_v = _int(row["score_v"]) if not pd.isna(row["score_v"]) else score_v

        if action == "period" and sub_type == "start":
            if current is not None and not current["closed"]:
                _close(current, "period end")
                previous_end = "period end"
                previous_steal = False
                offense = _offense_team(current["events"]) or previous_offense
                if offense > 0:
                    previous_offense = offense
                previous_close_sec = _close_seconds(current)
                previous_close_clock = _clock_at_close(current)
                previous_close_period = _period_of(current)
            if current is not None and pending:
                kept = []
                new_period = _int(row["period"])
                for item in pending:
                    if _int(item["period"]) < new_period:
                        current["events"].append(item)
                    else:
                        kept.append(item)
                pending = kept
            open_possession([])
            current["events"].append(row)
            score_h = incoming_h
            score_v = incoming_v
            continue

        if _int(row["actionId"]) in premature_rebounds:
            if current is not None and not current["closed"]:
                current["events"].append(row)
            elif current is not None:
                current["events"].append(row)
            else:
                pending.append(row)
            score_h = incoming_h
            score_v = incoming_v
            continue

        if (
            current is not None
            and not current["closed"]
            and action in LIVE_OFFENSE_ACTIONS
            and not _retained_free_throw(rows, index)
        ):
            offense = _offense_team(current["events"])
            team_id = _event_team(row)
            if offense > 0 and team_id > 0 and team_id != offense:
                _close(current, _infer_end(current["events"]))
                previous_end = current["end_type"]
                previous_steal = bool(current["steal"])
                previous_offense = offense
                previous_close_sec = _close_seconds(current)
                previous_close_clock = _clock_at_close(current)
                previous_close_period = _period_of(current)

        reb_type = effective_reb_type(row) if action == "Rebound" else ""

        if current is None or current["closed"]:
            if action == "period" and sub_type == "end":
                if current is not None:
                    current["events"].extend(pending)
                    pending.clear()
                    current["events"].append(row)
                    holder = _holder_after(current)
                    offense = _offense_team(current["events"]) or int(current.get("hold_team_id") or 0) or previous_offense
                    if holder <= 0 and offense > 0:
                        holder = _other_team(row, offense)
                    seconds = _close_seconds(current)
                    merge_heave = _has_heave(current["events"]) and holder in {0, offense}
                    if merge_heave and current["end_type"] != "period end":
                        _close(current, "period end")
                        previous_end = "period end"
                        previous_steal = False
                        previous_offense = offense
                        previous_close_sec = seconds
                        previous_close_clock = _clock_at_close(current)
                        previous_close_period = _int(row["period"])
                    elif (
                        holder > 0
                        and seconds > 0
                        and current["end_type"] != "period end"
                        and not current.get("hold_team_id")
                    ):
                        previous_end = current["end_type"]
                        previous_steal = bool(current["steal"])
                        previous_offense = offense
                        previous_close_sec = seconds
                        previous_close_clock = _clock_at_close(current)
                        previous_close_period = _int(row["period"])
                        open_possession([])
                        current["hold_team_id"] = holder
                        current["hold_row"] = row
                        current["hold_seconds"] = seconds
                        current["hold_clock"] = previous_close_clock or _text(row["clock"])
                        _close(current, "period end")
                        previous_end = "period end"
                        previous_steal = False
                        previous_offense = holder
                        previous_close_sec = 0.0
                        previous_close_clock = _text(row["clock"])
                        previous_close_period = _int(row["period"])
                else:
                    pending.append(row)
                score_h = incoming_h
                score_v = incoming_v
                continue
            if _is_admin(row) or action in COMPANION_ACTIONS or _waits_for_live_play(rows, index):
                pending.append(row)
                score_h = incoming_h
                score_v = incoming_v
                continue
            open_possession([])
            current["events"].append(row)
        else:
            current["events"].append(row)

        if action == "Steal":
            current["steal"] = True

        if current["closed"]:
            score_h = incoming_h
            score_v = incoming_v
            continue

        if action == "Made Shot":
            if not _and_one(rows, index):
                _close(current, "made shot")
        elif action == "Turnover":
            _close(current, "turnover")
        elif action == "Rebound" and reb_type == "def":
            _close(current, "defensive rebound")
        elif action == "Free Throw" and not _later_free_throw(rows, index):
            if _retain_after_ft(rows, index):
                pass
            elif bool(row["ft_made"]):
                _close(current, "final free throw")
        elif action == "period" and sub_type == "end":
            _close(current, "period end")

        if current is not None and current["closed"]:
            previous_end = current["end_type"]
            previous_steal = bool(current["steal"])
            offense = _offense_team(current["events"]) or int(current.get("hold_team_id") or 0)
            if offense > 0:
                previous_offense = offense
            previous_close_sec = _close_seconds(current)
            previous_close_clock = _clock_at_close(current)
            previous_close_period = _period_of(current)

        score_h = incoming_h
        score_v = incoming_v

    if pending:
        if current is None:
            open_possession([])
        current["events"].extend(pending)
        pending.clear()
    if current is not None and not current["closed"]:
        _close(current, "period end")
    return possessions


def _possession_row(possession: dict, apply_late_rule: bool) -> dict:
    events = possession["events"]
    if not events:
        anchor = possession["hold_row"]
        start_ids = _lineup(anchor)
        missing, inconsistent = _lineup_flags(start_ids)
        offense = int(possession["hold_team_id"])
        if offense <= 0 and int(possession.get("prev_offense") or 0) > 0:
            offense = _other_team(anchor, int(possession["prev_offense"]))
        home_team = _int(anchor["home_team_id"])
        away_team = _int(anchor["away_team_id"])
        defense = away_team if offense == home_team else home_team if offense == away_team else 0
        start_sec = float(possession["hold_seconds"])
        start_clock = str(possession["hold_clock"])
        if (
            possession.get("prev_close_sec") is not None
            and possession.get("prev_close_period") == _int(anchor["period"])
        ):
            start_sec = float(possession["prev_close_sec"])
            start_clock = str(possession.get("prev_close_clock") or start_clock)
        record = {
            "game_id": possession["game_id"],
            "possession_id": possession["possession_id"],
            "possession_number": possession["number"],
            "period": _int(anchor["period"]),
            "offense_team_id": offense,
            "defense_team_id": defense if defense > 0 else pd.NA,
            "start_clock": start_clock,
            "end_clock": _text(anchor["clock"]),
            "start_sec_left": start_sec,
            "score_before_home": possession["score_before_home"],
            "score_before_away": possession["score_before_away"],
            "points": 0,
            "initiator_id": pd.NA,
            "initiator_source": "first_recorded_action",
            "start_type": possession["start_type"],
            "ender_id": pd.NA,
            "end_type": "period end",
            "counts": _counts(0, start_sec, [], apply_late_rule),
            "counts_3s": _counts(0, start_sec, [], apply_late_rule, late_cutoff=3),
            "counts_without_late_rule": True,
            "counts_attempt_variant": _counts_attempt_variant(start_sec, "period end", []),
            "lineup_changed": False,
            "lineup_missing": missing,
            "lineup_inconsistent": inconsistent,
            "initiator_unknown": True,
            "ender_unknown": True,
            "offense_unknown": offense <= 0,
        }
        for column, player_id in zip(LINEUP_IDS, start_ids, strict=True):
            record[column] = player_id if player_id > 0 else pd.NA
        return record
    first = events[0]
    last = events[-1]
    start_ids = _lineup(first)
    missing, inconsistent = _lineup_flags(start_ids)
    changed = any(_lineup(row) != start_ids for row in events)
    offense = _offense_team(events)
    home_team = _int(first["home_team_id"])
    away_team = _int(first["away_team_id"])
    if offense <= 0 and int(possession.get("prev_offense") or 0) > 0:
        offense = _other_team(first, int(possession["prev_offense"]))
    defense = 0
    if offense == home_team:
        defense = away_team
    elif offense == away_team:
        defense = home_team
    points = int(sum(_int(row["pts"]) for row in events))
    period = _int(first["period"])
    for row in events:
        if _text(row["actionType"]) != "period":
            period = _int(row["period"])
            break
    if (
        possession.get("prev_close_sec") is not None
        and possession.get("prev_close_period") == period
    ):
        start_sec = float(possession["prev_close_sec"])
        start_clock = str(possession.get("prev_close_clock") or _period_clock(period))
    else:
        start_sec = _period_length(period)
        start_clock = _period_clock(period)
    initiator = _first_player(events)
    end_type = possession["end_type"] or "period end"
    ender = _ender_id(events, end_type)
    record = {
        "game_id": possession["game_id"],
        "possession_id": possession["possession_id"],
        "possession_number": possession["number"],
        "period": period,
        "offense_team_id": offense if offense > 0 else pd.NA,
        "defense_team_id": defense if defense > 0 else pd.NA,
        "start_clock": start_clock,
        "end_clock": _text(last["clock"]),
        "start_sec_left": start_sec,
        "score_before_home": possession["score_before_home"],
        "score_before_away": possession["score_before_away"],
        "points": points,
        "initiator_id": initiator if initiator is not None else pd.NA,
        "initiator_source": "first_recorded_action",
        "start_type": _start_type(
            possession.get("previous_end"),
            bool(possession.get("previous_steal")),
            events,
        ),
        "ender_id": ender if ender is not None else pd.NA,
        "end_type": end_type,
        "counts": _counts(points, start_sec, events, apply_late_rule),
        "counts_3s": _counts(points, start_sec, events, apply_late_rule, late_cutoff=3),
        "counts_without_late_rule": _counts(points, start_sec, events, False),
        "counts_attempt_variant": _counts_attempt_variant(start_sec, end_type, events),
        "lineup_changed": changed,
        "lineup_missing": missing,
        "lineup_inconsistent": inconsistent,
        "initiator_unknown": initiator is None,
        "ender_unknown": ender is None,
        "offense_unknown": offense <= 0,
    }
    for column, player_id in zip(LINEUP_IDS, start_ids, strict=True):
        record[column] = player_id if player_id > 0 else pd.NA
    return record


def _event_rows(possession: dict) -> list[dict]:
    rows = []
    for order, row in enumerate(possession["events"], start=1):
        action = _text(row["actionType"])
        record = {
            "possession_id": possession["possession_id"],
            "game_id": possession["game_id"],
            "event_order": order,
            "actionId": _int(row["actionId"]),
            "event_type": action,
            "sub_type": _text(row["subType"]),
            "clock": _text(row["clock"]),
            "period": _int(row["period"]),
            "team_id": _event_team(row) or pd.NA,
            "player_id": _int(row["player_id"]) or pd.NA,
            "assist_id": _int(row["assist_id"]) or pd.NA,
            "pts": _int(row["pts"]),
            "admin": action in ADMIN_ACTIONS,
            "dur": float(row["dur"]) if not pd.isna(row["dur"]) else 0.0,
        }
        for column in LINEUP_IDS:
            player_id = _int(row[column])
            record[column] = player_id if player_id > 0 else pd.NA
        rows.append(record)
    return rows


def _player_rows(possession: dict) -> list[dict]:
    events = possession["events"]
    anchor = events[0] if events else possession["hold_row"]
    start_ids = [player_id for player_id in _lineup(anchor) if player_id > 0]
    rows = [
        {
            "possession_id": possession["possession_id"],
            "game_id": possession["game_id"],
            "player_id": player_id,
            "role": "on_court",
        }
        for player_id in start_ids
    ]
    seen = {(row["player_id"], row["role"]) for row in rows}

    def add(player_id: int, role: str) -> None:
        if player_id <= 0 or (player_id, role) in seen:
            return
        seen.add((player_id, role))
        rows.append(
            {
                "possession_id": possession["possession_id"],
                "game_id": possession["game_id"],
                "player_id": player_id,
                "role": role,
            }
        )

    pending_shooting_foul = False
    for row in events:
        action = _text(row["actionType"])
        player_id = _int(row["player_id"])
        if action in {"Made Shot", "Missed Shot", "Heave"}:
            add(player_id, "shooter")
            add(_int(row["assist_id"]), "assist")
        elif action == "Rebound":
            add(player_id, "rebounder")
        elif action == "Turnover":
            add(player_id, "turnover")
        elif action == "Steal":
            add(player_id, "steal")
        elif action == "Block":
            add(player_id, "block")
        elif action == "Foul":
            add(player_id, "fouler")
            pending_shooting_foul = _text(row["subType"]) == "Shooting"
        elif action == "Free Throw":
            add(player_id, "shooter")
            if pending_shooting_foul:
                add(player_id, "fouled")
                pending_shooting_foul = False
    return rows


def build_possession_tables(
    events: pd.DataFrame,
    apply_late_rule: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return possessions, possession_events, and possession_players."""

    _require_columns(events, REQUIRED_EVENT_COLUMNS, "events")
    possession_rows = []
    event_rows = []
    player_rows = []
    ordered = events.copy()
    ordered["gameId"] = ordered["gameId"].map(_game_id)
    for _game_id_value, game in ordered.groupby("gameId", sort=True):
        for possession in segment_game(game):
            possession_rows.append(_possession_row(possession, apply_late_rule))
            event_rows.extend(_event_rows(possession))
            player_rows.extend(_player_rows(possession))
    possessions = pd.DataFrame(possession_rows)
    possession_events = pd.DataFrame(event_rows)
    possession_players = pd.DataFrame(player_rows)
    return possessions, possession_events, possession_players


def _late_heave_team_games(possessions: pd.DataFrame, possession_events: pd.DataFrame) -> set[tuple[str, int]]:
    attempts = possession_events.loc[
        possession_events["event_type"].isin(["Made Shot", "Missed Shot", "Heave"]),
        ["possession_id"],
    ].drop_duplicates()
    late = possessions.loc[
        possessions["points"].eq(0)
        & possessions["start_sec_left"].le(2)
        & possessions["offense_team_id"].notna()
        & possessions["possession_id"].isin(set(attempts["possession_id"]))
    ]
    return {(str(row.game_id), int(row.offense_team_id)) for row in late.itertuples(index=False)}


def _split_match_by_late_heave(
    possessions: pd.DataFrame,
    pbpstats: pd.DataFrame,
    counts_column: str,
    late_heave_keys: set[tuple[str, int]],
) -> dict:
    counted = possessions.loc[possessions[counts_column].eq(True) & possessions["offense_team_id"].notna()]
    ours = (
        counted.groupby(["game_id", "offense_team_id"], as_index=False)
        .size()
        .rename(columns={"offense_team_id": "team_id", "size": "possessions"})
    )
    ours["game_id"] = ours["game_id"].map(_game_id)
    ours["team_id"] = ours["team_id"].astype("int64")
    other = pbpstats.loc[:, ["game_id", "team_id", "off_poss"]].copy()
    other["game_id"] = other["game_id"].map(_game_id)
    other["team_id"] = other["team_id"].astype("int64")
    both = ours.merge(other, on=["game_id", "team_id"], how="inner")
    both["difference"] = both["possessions"] - both["off_poss"]
    both["late_heave"] = [
        (str(game_id), int(team_id)) in late_heave_keys
        for game_id, team_id in zip(both["game_id"], both["team_id"], strict=True)
    ]
    out = {}
    for flag, label in ((True, "with_late_heave"), (False, "without_late_heave")):
        part = both.loc[both["late_heave"].eq(flag)]
        out[label] = {
            "team_games": int(len(part)),
            "within_1_share": float((part["difference"].abs() <= 1).mean()) if len(part) else 0.0,
            "mean_difference": float(part["difference"].mean()) if len(part) else 0.0,
        }
    return out


def compare_team_possessions(
    possessions: pd.DataFrame,
    pbpstats: pd.DataFrame,
    counts_column: str = "counts",
) -> dict:
    """Compare counted team possessions with pbpstats ``off_poss``."""

    _require_columns(possessions, ("game_id", "offense_team_id", counts_column), "possessions")
    _require_columns(pbpstats, ("game_id", "team_id", "off_poss"), "pbpstats")
    counted = possessions.loc[possessions[counts_column].eq(True) & possessions["offense_team_id"].notna()]
    ours = (
        counted.groupby(["game_id", "offense_team_id"], as_index=False)
        .size()
        .rename(columns={"offense_team_id": "team_id", "size": "possessions"})
    )
    ours["game_id"] = ours["game_id"].map(_game_id)
    ours["team_id"] = ours["team_id"].astype("int64")
    other = pbpstats.loc[:, ["game_id", "team_id", "off_poss"]].copy()
    other["game_id"] = other["game_id"].map(_game_id)
    other["team_id"] = other["team_id"].astype("int64")
    merged = ours.merge(other, on=["game_id", "team_id"], how="outer", indicator=True)
    both = merged.loc[merged["_merge"].eq("both")].copy()
    both["difference"] = both["possessions"] - both["off_poss"]
    both["abs_difference"] = both["difference"].abs()
    gap_games = []
    if not other.empty:
        wide = other.groupby("game_id")["off_poss"].agg(["min", "max", "count"])
        wide = wide.loc[wide["count"].eq(2)]
        gap_games = sorted(wide.index[(wide["max"] - wide["min"]) > 2].tolist())
    failing = both.loc[both["abs_difference"] > 1, ["game_id", "team_id", "possessions", "off_poss", "difference"]]
    by_team = (
        both.groupby("team_id", as_index=False)
        .agg(
            team_games=("game_id", "size"),
            within_1_share=("abs_difference", lambda values: float((values <= 1).mean()) if len(values) else 0.0),
            mean_difference=("difference", "mean"),
        )
        .sort_values("team_id")
    )
    return {
        "team_games": int(len(both)),
        "unmatched_ours": int(merged["_merge"].eq("left_only").sum()),
        "unmatched_pbpstats": int(merged["_merge"].eq("right_only").sum()),
        "within_1_share": float((both["abs_difference"] <= 1).mean()) if len(both) else 0.0,
        "mean_difference": float(both["difference"].mean()) if len(both) else 0.0,
        "failing_team_games": failing.to_dict("records"),
        "failing_games": sorted(failing["game_id"].unique().tolist()),
        "pbpstats_team_gap_over_2": gap_games,
        "by_team": by_team.to_dict("records"),
    }


def _final_scores(events: pd.DataFrame) -> pd.DataFrame:
    ordered = events.sort_values(["gameId", "actionId"], kind="stable")
    last = ordered.groupby("gameId", as_index=False).tail(1)
    return pd.DataFrame(
        {
            "game_id": last["gameId"].map(_game_id),
            "home_team_id": last["home_team_id"].astype("int64"),
            "away_team_id": last["away_team_id"].astype("int64"),
            "score_h": last["score_h"].fillna(0).astype("int64"),
            "score_v": last["score_v"].fillna(0).astype("int64"),
        }
    )


def _minutes_from_events(possession_events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in possession_events.itertuples(index=False):
        dur = float(record.dur)
        for column in LINEUP_IDS:
            player_id = getattr(record, column)
            if pd.isna(player_id):
                continue
            rows.append(
                {
                    "game_id": record.game_id,
                    "player_id": int(player_id),
                    "seconds": dur,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["game_id", "player_id", "minutes"])
    frame = pd.DataFrame(rows)
    out = frame.groupby(["game_id", "player_id"], as_index=False)["seconds"].sum()
    out["minutes"] = out["seconds"] / 60.0
    return out.drop(columns=["seconds"])


def build_qa_report(
    events: pd.DataFrame,
    possessions: pd.DataFrame,
    possession_events: pd.DataFrame,
    possession_players: pd.DataFrame,
    pbpstats: pd.DataFrame,
    gamelogs: pd.DataFrame | None,
    season: str,
) -> dict:
    event_keys = events.loc[:, ["gameId", "actionId"]].copy()
    event_keys["game_id"] = event_keys["gameId"].map(_game_id)
    assigned = possession_events.groupby(["game_id", "actionId"]).size()
    missing_events = int(
        event_keys.merge(
            possession_events.loc[:, ["game_id", "actionId"]],
            on=["game_id", "actionId"],
            how="left",
            indicator=True,
        )["_merge"].eq("left_only").sum()
    )
    duplicate_events = int((assigned > 1).sum())
    scores = _final_scores(events)
    points = []
    failing_scores = []
    for row in scores.itertuples(index=False):
        game_events = possession_events.loc[possession_events["game_id"].eq(row.game_id)]
        home_pts = int(game_events.loc[game_events["team_id"].eq(row.home_team_id), "pts"].sum())
        away_pts = int(game_events.loc[game_events["team_id"].eq(row.away_team_id), "pts"].sum())
        scored = game_events.loc[game_events["pts"].ne(0)]
        unknown_pts = int(scored.loc[scored["team_id"].isna(), "pts"].sum())
        ok = home_pts == row.score_h and away_pts == row.score_v and unknown_pts == 0
        points.append(ok)
        if not ok:
            failing_scores.append(
                {
                    "game_id": row.game_id,
                    "home_points": home_pts,
                    "away_points": away_pts,
                    "unknown_points": unknown_pts,
                    "score_h": int(row.score_h),
                    "score_v": int(row.score_v),
                }
            )
    on_court = possession_players.loc[possession_players["role"].eq("on_court")]
    five = on_court.groupby("possession_id").size()
    failing_lineups = sorted(five.index[five.ne(10)].tolist())
    match = compare_team_possessions(possessions, pbpstats, "counts")
    match_3s = compare_team_possessions(possessions, pbpstats, "counts_3s")
    match_variant = compare_team_possessions(possessions, pbpstats, "counts_attempt_variant")
    late_heave_keys = _late_heave_team_games(possessions, possession_events)
    match["by_late_heave"] = _split_match_by_late_heave(possessions, pbpstats, "counts", late_heave_keys)
    match_variant["by_late_heave"] = _split_match_by_late_heave(
        possessions, pbpstats, "counts_attempt_variant", late_heave_keys
    )
    our_gap_games = []
    counted = possessions.loc[possessions["counts"].eq(True) & possessions["offense_team_id"].notna()]
    team_counts = counted.groupby(["game_id", "offense_team_id"]).size().unstack(fill_value=0)
    if team_counts.shape[1] == 2:
        gap = (team_counts.iloc[:, 0] - team_counts.iloc[:, 1]).abs()
        our_gap_games = sorted(gap.index[gap > 2].tolist())
    minute_failures = []
    missing_event_games = []
    if gamelogs is not None and not gamelogs.empty:
        logs = gamelogs.loc[:, ["game_id", "player_id", "min"]].copy()
        logs["game_id"] = logs["game_id"].map(_game_id)
        logs["player_id"] = logs["player_id"].astype("int64")
        played = _minutes_from_events(possession_events)
        event_games = set(possession_events["game_id"])
        joined = logs.merge(played, on=["game_id", "player_id"], how="left")
        joined["minutes"] = joined["minutes"].fillna(0.0)
        bad = joined.loc[joined["game_id"].isin(event_games) & (joined["minutes"] - joined["min"]).abs().gt(0.5)]
        minute_failures = sorted(bad["game_id"].unique().tolist())
        missing_event_games = sorted(set(logs["game_id"]) - event_games)
    by_end = (
        possessions.groupby("end_type", as_index=False)
        .size()
        .rename(columns={"size": "possessions"})
        .to_dict("records")
    )
    return {
        "season": season,
        "games": int(possessions["game_id"].nunique()) if not possessions.empty else 0,
        "possessions": int(len(possessions)),
        "events": int(len(possession_events)),
        "pbpstats_file": str(PBPSTATS_TEAM_GAMES),
        "pbpstats_match": match,
        "pbpstats_match_3s": match_3s,
        "pbpstats_match_attempt_variant": match_variant,
        "our_team_gap_over_2": our_gap_games,
        "points_match_share": float(sum(points) / len(points)) if points else 0.0,
        "failing_score_games": failing_scores,
        "events_missing_possession": missing_events,
        "events_in_multiple_possessions": duplicate_events,
        "failing_lineup_possessions": failing_lineups[:50],
        "lineup_missing_possessions": int(possessions["lineup_missing"].sum()) if not possessions.empty else 0,
        "lineup_inconsistent_possessions": int(possessions["lineup_inconsistent"].sum()) if not possessions.empty else 0,
        "minute_failing_games": minute_failures,
        "gamelog_games_missing_events": missing_event_games,
        "by_end_type": by_end,
        "offense_unknown": int(possessions["offense_unknown"].sum()) if not possessions.empty else 0,
        "initiator_unknown": int(possessions["initiator_unknown"].sum()) if not possessions.empty else 0,
    }


def load_season_events(season: str, root: Path | None = None) -> pd.DataFrame:
    path = built_season_file(season, "events.parquet") if root is None else Path(root) / "data" / "PlayByPlay" / "built" / f"s{season[-2:]}" / "events.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"built events are missing: {path}")
    return pd.read_parquet(path)


def load_pbpstats_team_games(season: str, path: Path | None = None) -> pd.DataFrame:
    source = PBPSTATS_TEAM_GAMES if path is None else Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"pbpstats team possessions are missing: {source}")
    frame = pd.read_parquet(source)
    _require_columns(frame, ("season", "game_id", "team_id", "off_poss"), "pbpstats team games")
    season_rows = frame.loc[frame["season"].astype(str).eq(season)].copy()
    if season_rows.empty:
        raise ValueError(f"pbpstats team games have no rows for {season}")
    return season_rows


def load_gamelogs(season: str, root: Path | None = None) -> pd.DataFrame:
    base = ROOT if root is None else Path(root)
    path = base / "data" / "silver" / "nba" / season / "regular_season" / "player_gamelogs.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"silver gamelogs are missing: {path}")
    return pd.read_parquet(path)


def write_season(season: str, root: Path | None = None) -> Path:
    events = load_season_events(season, root)
    possessions, possession_events, possession_players = build_possession_tables(events)
    pbpstats = load_pbpstats_team_games(season)
    gamelogs = load_gamelogs(season, root)
    report = build_qa_report(
        events,
        possessions,
        possession_events,
        possession_players,
        pbpstats,
        gamelogs,
        season,
    )
    destination = possessions_dir(season, root)
    destination.mkdir(parents=True, exist_ok=True)
    possessions.to_parquet(destination / "possessions.parquet", index=False)
    possession_events.to_parquet(destination / "possession_events.parquet", index=False)
    possession_players.to_parquet(destination / "possession_players.parquet", index=False)
    (destination / "qa_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build historical possession tables for one season")
    parser.add_argument("--season", default="2026-27")
    args = parser.parse_args(argv)
    destination = write_season(args.season)
    report = json.loads((destination / "qa_report.json").read_text())
    match = report["pbpstats_match"]
    print(f"wrote {destination}")
    print(
        "pbpstats within 1: "
        f"{match['within_1_share']:.4f} "
        f"mean difference {match['mean_difference']:.3f} "
        f"team-games {match['team_games']}"
    )
    variant = report["pbpstats_match_attempt_variant"]
    print(
        "attempt variant within 1: "
        f"{variant['within_1_share']:.4f} "
        f"mean difference {variant['mean_difference']:.3f}"
    )
    for label, block in (("counts", match["by_late_heave"]), ("attempt variant", variant["by_late_heave"])):
        for side in ("with_late_heave", "without_late_heave"):
            row = block[side]
            print(
                f"{label} {side}: within 1 {row['within_1_share']:.4f} "
                f"mean {row['mean_difference']:.3f} team-games {row['team_games']}"
            )
    print("failing games", match["failing_games"])
    print("pbpstats team gap over 2", match["pbpstats_team_gap_over_2"])
    print("score failures", [row["game_id"] for row in report["failing_score_games"]])
    print("minute failures", report["minute_failing_games"])
    print("gamelog games missing events", report["gamelog_games_missing_events"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
