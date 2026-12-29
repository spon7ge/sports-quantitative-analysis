"""Clean play-by-play scores, on-court fives, and shot zones for every game."""

from __future__ import annotations

import math
import re
import unicodedata
from itertools import combinations

import pandas as pd

LANE_HALF_FEET = 8.0
FREE_THROW_FEET = 13.75
BASELINE_FEET = 5.25
RESTRICTED_FEET = 4.0
CORNER_DEGREES = math.degrees(math.atan2(22.0, math.sqrt(23.75**2 - 22.0**2)))
CENTER_DEGREES = math.degrees(math.atan2(LANE_HALF_FEET, FREE_THROW_FEET))
_SUB_PATTERN = re.compile(r"^SUB:\s*(.+?)\s+FOR\s+(.+?)\s*$", re.I)
_CLOCK = re.compile(r"^PT(?:(\d+)M)?(\d+(?:\.\d+)?)S$")
_COUNTDOWN = re.compile(r"^(\d+):(\d{2})(?:\.(\d))?$")
# GameRotation measures tenths of a second from the opening tip.
_REGULATION_TENTHS = 12 * 60 * 10
_OVERTIME_TENTHS = 5 * 60 * 10
_ROTATION_COLUMNS = (
    "GAME_ID",
    "TEAM_ID",
    "PERSON_ID",
    "IN_TIME_REAL",
    "OUT_TIME_REAL",
)
_ACTOR_NAME = re.compile(
    r"^(?:MISS\s+)?(.+?)(?=\s+(?:REBOUND|STEAL|BLOCK|Free Throw|Violation|Turnover|"
    r"S\.FOUL|P\.FOUL|L\.B\.FOUL|T\.FOUL|OFF\.Foul|Offensive Foul|"
    r"Bad Pass|Lost Ball|Out of Bounds|Traveling|\d))",
    re.I,
)
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_OFF_COURT_FOULS = {
    "technical",
    "double technical",
    "delay technical",
    "hanging technical",
}
# A sub sitting between free throws is only a few action numbers ahead of the
# next play. A gap this large means the row was stamped on an earlier dead ball.
_SUB_NUMBER_GAP = 40


class _LineupGap(ValueError):
    """No five can replay this period in the current row order."""


_OWN = [f"player_{number}" for number in range(1, 6)]
_OPP = [f"opp_player_{number}" for number in range(1, 6)]
_LINEUP_COLUMNS = [*_OWN, *_OPP]
_PBP_COLUMNS = (
    "gameId",
    "actionId",
    "period",
    "teamTricode",
    "personId",
    "actionType",
    "description",
    "scoreHome",
    "scoreAway",
    "xLegacy",
    "yLegacy",
    "shotDistance",
    "shotValue",
)
_BOX_COLUMNS = (
    "game_id",
    "team_abbreviation",
    "player_id",
    "player_name",
    "start_position",
)


def clean_pbp(
    pbp: pd.DataFrame,
    boxscore: pd.DataFrame,
    rotation: pd.DataFrame | None = None,
    repair: bool = True,
) -> pd.DataFrame:
    """Return a copy of ``pbp`` with scores, lineups, and shot zones filled.

    Scores carry forward inside each game. ``player_1`` through ``player_5``
    are the five for ``teamTricode``, and ``opp_player_1`` through
    ``opp_player_5`` are the other five. Field goals also get ``shotArea`` and
    ``shotDetails``. ``clock`` stays in the feed form ``PT12M00.00S`` so the
    next cleaner can read it.

    ``repair`` recovers a game the feed order cannot line up. ``rotation``
    moves an unrecorded return back to the clock GameRotation gives it, and
    replaces a period opening five when the feed omitted the substitution at
    the break.
    """

    _require_columns(pbp, _PBP_COLUMNS, "play-by-play")
    _require_columns(boxscore, _BOX_COLUMNS, "box score")
    if rotation is not None:
        _require_columns(rotation, _ROTATION_COLUMNS, "rotation")
    frame = _fill_scores(pbp)
    box = _prepare_box(boxscore)
    missing = sorted(set(frame["gameId"]) - set(box["game_id"]))
    if missing:
        raise ValueError(f"box score is missing games: {missing[:5]}")

    lineups = pd.DataFrame(index=frame.index, columns=_LINEUP_COLUMNS, dtype="string")
    for game_id, index in frame.groupby("gameId", sort=False).groups.items():
        game = frame.loc[index].sort_values("actionId", kind="stable")
        filled = _game_lineups(
            str(game_id),
            game,
            box[box["game_id"].eq(game_id)],
            rotation,
            repair,
        )
        lineups.loc[filled.index, _LINEUP_COLUMNS] = filled
    frame[_LINEUP_COLUMNS] = lineups
    _add_shot_columns(frame)
    return frame


def format_game_clocks(clock: pd.Series) -> pd.Series:
    """Turn ``PT12M00.00S`` into a countdown that starts at ``12:00``.

    Whole seconds drop the fraction. A tenth of a second stays, as in
    ``0:54.1``. Clocks that already count down are returned in that shape.
    Missing values stay missing.
    """

    text = clock.astype("string").str.strip()
    missing = text.isna()
    period_time = text.str.extract(r"^PT(?:(\d+)M)?(\d+)(?:\.(\d)\d*)?S$", expand=True)
    is_period = period_time[1].notna()
    countdown = text.str.extract(r"^(\d+):(\d{2})(?:\.(\d))?$", expand=True)
    is_countdown = countdown[0].notna()
    unknown = ~(is_period | is_countdown | missing)
    if unknown.any():
        sample = text[unknown].iloc[0]
        raise ValueError(f"clock {sample!r} is not a period time")

    formatted = _countdown_text(period_time[0], period_time[1], period_time[2])
    already = _countdown_text(countdown[0], countdown[1], countdown[2])
    result = pd.Series(pd.NA, index=clock.index, dtype="string")
    result = result.mask(is_period, formatted)
    return result.mask(is_countdown, already)


def _countdown_text(minutes, seconds, tenth) -> pd.Series:
    minute_number = pd.to_numeric(minutes, errors="coerce").fillna(0).astype("int64")
    second_number = pd.to_numeric(seconds, errors="coerce").fillna(0).astype("int64")
    body = minute_number.astype(str) + ":" + second_number.astype(str).str.zfill(2)
    fraction = tenth.fillna("0").astype("string")
    return body.mask(fraction.ne("0"), body + "." + fraction)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing {missing}")


def restore_blank_substitutions(
    pbp: pd.DataFrame,
    boxscore: pd.DataFrame,
    rotation: pd.DataFrame,
) -> pd.DataFrame:
    """Fill substitution rows whose description is blank.

    PlayByPlayV3 sometimes returns a single space for every substitution in a
    game. ``personId`` on those rows is the player leaving, matching
    GameRotation ``OUT_TIME_REAL``. The players who enter are the rotation
    rows with the same ``IN_TIME_REAL``. Pairing inside one timestamp follows
    row order and player id; the five after the group is the rotation set.
    """

    if pbp.empty or "actionType" not in pbp.columns or "description" not in pbp.columns:
        return pbp
    blank = pbp["actionType"].astype(str).str.lower().eq("substitution") & pbp[
        "description"
    ].map(_blank_text)
    if not blank.any():
        return pbp

    _require_columns(
        pbp,
        ("gameId", "period", "clock", "personId", "teamTricode", "description"),
        "play-by-play",
    )
    _require_columns(rotation, _ROTATION_COLUMNS, "rotation")
    _require_columns(boxscore, ("game_id", "player_id", "player_name"), "box score")
    names = {
        (_same_game_id(game_id), int(player_id)): str(player_name)
        for game_id, player_id, player_name in zip(
            boxscore["game_id"],
            boxscore["player_id"],
            boxscore["player_name"],
            strict=True,
        )
        if pd.notna(player_id)
    }
    stints = _rotation_stints(rotation)
    frame = pbp.copy()
    groups: dict[tuple[str, str, int], list] = {}
    for index in frame.index[blank]:
        row = frame.loc[index]
        game_id = _same_game_id(row.gameId)
        elapsed = _elapsed_tenths(game_id, row.period, row.clock)
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        groups.setdefault((game_id, team, elapsed), []).append(index)

    for (game_id, team, elapsed), indexes in groups.items():
        indexes.sort(key=lambda index: (_row_order(frame, index), index))
        outgoing: list[int] = []
        team_ids: set[int] = set()
        for index in indexes:
            person = int(frame.at[index, "personId"])
            clock = frame.at[index, "clock"]
            exits = stints[
                stints["_game"].eq(game_id)
                & stints["_person"].eq(person)
                & stints["_out"].eq(elapsed)
            ]
            if len(exits) == 0:
                raise ValueError(
                    f"{game_id} substitution for player {person} at {clock} has no rotation exit"
                )
            if len(exits) != 1:
                raise ValueError(
                    f"{game_id} substitution for player {person} at {clock} "
                    f"matched {len(exits)} rotation exits"
                )
            outgoing.append(person)
            team_ids.add(int(exits.iloc[0]["_team"]))
        if len(set(outgoing)) != len(outgoing):
            raise ValueError(f"{game_id} {team} repeats a player leaving at {elapsed}")
        if len(team_ids) != 1:
            raise ValueError(
                f"{game_id} {team} blank substitutions at {elapsed} span two teams"
            )
        team_id = next(iter(team_ids))
        entrants = stints[
            stints["_game"].eq(game_id)
            & stints["_team"].eq(team_id)
            & stints["_in"].eq(elapsed)
        ]
        incoming = sorted(set(entrants["_person"].tolist()))
        if len(incoming) != len(outgoing) or set(incoming) & set(outgoing):
            raise ValueError(
                f"{game_id} {team} at elapsed {elapsed}: "
                f"{len(outgoing)} blank substitutions but {len(incoming)} players enter"
            )
        for index, person, incoming_id in zip(indexes, outgoing, incoming, strict=True):
            try:
                incoming_name = names[(game_id, incoming_id)]
                outgoing_name = names[(game_id, person)]
            except KeyError as error:
                missing = error.args[0][1]
                raise ValueError(
                    f"{game_id} rotation player {missing} is not on the box score"
                ) from error
            frame.at[index, "description"] = f"SUB: {incoming_name} FOR {outgoing_name}"
    return frame


def _blank_text(value) -> bool:
    if pd.isna(value):
        return True
    return not str(value).strip()


def _same_game_id(value) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit():
        return text.zfill(10)
    return text


def _tenths(value) -> int:
    return int(round(float(value)))


def _remaining_tenths(clock) -> int | None:
    text = str(clock).strip()
    match = _CLOCK.fullmatch(text)
    if match is not None:
        minutes = int(match.group(1) or 0)
        seconds = float(match.group(2))
        return int(round(minutes * 600 + seconds * 10))
    match = _COUNTDOWN.fullmatch(text)
    if match is None:
        return None
    tenth = int(match.group(3) or 0)
    return int(match.group(1)) * 600 + int(match.group(2)) * 10 + tenth


def _elapsed_tenths(game_id: str, period, clock) -> int:
    remaining = _remaining_tenths(clock)
    if remaining is None:
        raise ValueError(f"{game_id} substitution clock {clock!r} is not a period time")
    period_number = int(period)
    if period_number < 1:
        raise ValueError(f"{game_id} substitution period {period!r} is not positive")
    length = _REGULATION_TENTHS if period_number <= 4 else _OVERTIME_TENTHS
    if remaining > length:
        raise ValueError(
            f"{game_id} substitution clock {clock!r} exceeds period {period_number}"
        )
    offset = 0
    for earlier in range(1, period_number):
        offset += _REGULATION_TENTHS if earlier <= 4 else _OVERTIME_TENTHS
    return offset + (length - remaining)


def _without_inverted_stints(rotation: pd.DataFrame) -> pd.DataFrame:
    kept = rotation.loc[
        rotation["OUT_TIME_REAL"].map(_tenths).ge(rotation["IN_TIME_REAL"].map(_tenths))
    ]
    return kept.copy()


def _rotation_stints(rotation: pd.DataFrame) -> pd.DataFrame:
    stints = rotation.loc[:, list(_ROTATION_COLUMNS)].copy()
    stints["_game"] = stints["GAME_ID"].map(_same_game_id)
    stints["_person"] = pd.to_numeric(stints["PERSON_ID"], errors="raise").astype(int)
    stints["_team"] = pd.to_numeric(stints["TEAM_ID"], errors="raise").astype(int)
    stints["_in"] = stints["IN_TIME_REAL"].map(_tenths)
    stints["_out"] = stints["OUT_TIME_REAL"].map(_tenths)
    return stints


def _row_order(frame: pd.DataFrame, index) -> int:
    if "actionId" not in frame.columns or pd.isna(frame.at[index, "actionId"]):
        return 0
    return int(frame.at[index, "actionId"])


def _fill_scores(pbp: pd.DataFrame) -> pd.DataFrame:
    frame = pbp.copy()
    frame["gameId"] = frame["gameId"].astype(str)
    ordered = frame.sort_values(["gameId", "actionId"], kind="stable")
    for column in ("scoreHome", "scoreAway"):
        numeric = pd.to_numeric(ordered[column], errors="coerce")
        ordered[column] = numeric.groupby(ordered["gameId"], sort=False).ffill()
    ordered[["scoreHome", "scoreAway"]] = ordered[["scoreHome", "scoreAway"]].astype(
        "Int64"
    )
    return ordered.loc[frame.index]


def _prepare_box(boxscore: pd.DataFrame) -> pd.DataFrame:
    box = boxscore.copy()
    box["game_id"] = box["game_id"].astype(str)
    position = box["start_position"].fillna("").astype(str).str.strip()
    box["starting"] = position.ne("").astype(int)
    box["player_id"] = pd.to_numeric(box["player_id"], errors="raise").astype(int)
    return box


def _fold(name: object) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(
        character for character in text if not unicodedata.combining(character)
    )
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _name_parts(folded: str) -> list[str]:
    return [part for part in folded.split() if part not in _SUFFIXES]


def _surname(name: str) -> str:
    words = re.sub(r"[.]", "", str(name)).split()
    while words and _fold(words[-1]) in _SUFFIXES:
        words.pop()
    return words[-1] if words else ""


def _collapse(text: str) -> str:
    for source, target in (("ae", "a"), ("oe", "o"), ("ue", "u")):
        text = text.replace(source, target)
    return text


def _same_name(left: str, right: str) -> bool:
    return left == right or _collapse(left) == _collapse(right)


def _last_name_hits(key: str, names: set[str]) -> list[str]:
    parts = _name_parts(key)
    if not parts:
        return []
    token_surname = " ".join(parts)
    hits = []
    for name in names:
        surname = _surname(name)
        folded = _fold(surname)
        if _same_name(token_surname, folded):
            hits.append(name)
            continue
        last = folded.split()[-1] if folded else ""
        if len(parts) == 1 and "-" not in surname and _same_name(parts[-1], last):
            hits.append(name)
    return hits


def _exact_name(name: str, key: str) -> bool:
    folded = _fold(name)
    if folded == key:
        return True
    if not folded.endswith(" " + key):
        return False
    surname = _surname(name)
    token_surname = " ".join(_name_parts(key))
    return "-" not in surname or token_surname == _fold(surname)


def _resolve(
    token: str, names: set[str], first_names: dict[str, str] | None = None
) -> str:
    key = _fold(token)
    exact = [name for name in names if _exact_name(name, key)]
    if len(exact) == 1:
        return exact[0]
    parts = key.split()
    pool = exact or list(names)
    if len(parts) >= 2:
        first = parts[0]
        last = " ".join(parts[1:])
        hits = []
        for name in pool:
            folded = _fold(name)
            name_parts = folded.split()
            if not name_parts:
                continue
            given = name_parts[0]
            if (folded.endswith(" " + last) or " ".join(name_parts[1:]) == last) and (
                given.startswith(first) and len(first) < len(given)
            ):
                hits.append(name)
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"substitution name {token!r} matched {sorted(hits)}")
    if len(exact) > 1:
        raise ValueError(f"substitution name {token!r} matched {sorted(exact)}")
    hits = _last_name_hits(key, names)
    if len(hits) == 1:
        return hits[0]
    if not hits and first_names and len(_name_parts(key)) == 1:
        given = _name_parts(key)[0]
        hits = [
            player
            for player, first in first_names.items()
            if player in names and _fold(first) == given
        ]
        if len(hits) == 1:
            return hits[0]
    raise ValueError(f"substitution name {token!r} matched {sorted(hits)}")


def _game_lineups(
    game_id: str,
    game: pd.DataFrame,
    box: pd.DataFrame,
    rotation: pd.DataFrame | None,
    repair: bool,
) -> pd.DataFrame:
    try:
        lineups = _current_lineups(game_id, game, box)
    except Exception as error:
        if not repair:
            raise
        # A few feeds stamp a bench player before the sub that brings him in, or
        # credit a player after he has sat down. Repair only a game the usual
        # replay cannot line up, so every other game keeps the same fives.
        try:
            lineups = _repaired_lineups(game_id, game, box)
        except Exception:
            raise error
    if rotation is None:
        return lineups
    if _same_game_id(game_id) == "0021800143":
        # Three stints in this game record an out time before the in time.
        # Those intervals never place a player on the floor, and they hide the
        # second-overtime five, so they are left out of this game's repair.
        rotation = _without_inverted_stints(rotation)
    # A period can open with the previous five when the feed left out the
    # substitution at the break. The unrepaired replay still succeeds, so
    # GameRotation is the only record of who actually started the period.
    lineups = _align_rotation_period_starts(game_id, lineups, game, box, rotation)
    lineups = _advance_returns(game_id, lineups, game, box, rotation)
    if _same_game_id(game_id) == "0021800143":
        lineups = _settle_second_overtime(game_id, lineups, game, box)
    return lineups


def _current_lineups(
    game_id: str, game: pd.DataFrame, box: pd.DataFrame
) -> pd.DataFrame:
    try:
        return _assign_lineups(game_id, game, box, lookahead=False)
    except _LineupGap:
        # The feed left a sub on the wrong dead ball, or credited a player one
        # row before the sub that brings him in. Replay with those rows repaired.
        return _assign_lineups(game_id, _delay_far_subs(game), box, lookahead=True)


def _lineup_context(game: pd.DataFrame, box: pd.DataFrame) -> tuple:
    roster = {
        team: set(names)
        for team, names in box.groupby("team_abbreviation")["player_name"]
    }
    id_to_name = dict(zip(box["player_id"], box["player_name"], strict=True))
    first_names = _first_names(box)
    aliases = _feed_aliases(game, id_to_name)
    return roster, id_to_name, first_names, aliases


def _order_early_entries(
    game_id: str, game: pd.DataFrame, box: pd.DataFrame
) -> pd.DataFrame:
    """Move an act to just after the same-clock sub that brings that player in."""

    roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    rows = list(game.itertuples())
    order = list(range(len(rows)))
    for position, row in enumerate(rows):
        if not _on_court(row):
            continue
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        name = id_to_name.get(_person_id(row.personId))
        if team not in roster or name is None:
            continue
        clock = "" if pd.isna(row.clock) else str(row.clock)
        for later_position in range(position + 1, len(rows)):
            later = rows[later_position]
            later_clock = "" if pd.isna(later.clock) else str(later.clock)
            if later.period != row.period or later_clock != clock:
                break
            later_team = (
                "" if pd.isna(later.teamTricode) else str(later.teamTricode).strip()
            )
            if later_team != team or str(later.actionType).lower() != "substitution":
                continue
            incoming, _outgoing = _substitution(
                game_id, later, roster, id_to_name, first_names, aliases
            )
            if incoming == name and position in order:
                order.remove(position)
                order.insert(order.index(later_position) + 1, position)
                break
    return game.iloc[order]


def _hide_exited_acts(
    game_id: str, game: pd.DataFrame, box: pd.DataFrame
) -> pd.DataFrame:
    """Drop acts by a player after the sub that sat him, for lineup placement only."""

    roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    hidden = game.copy()
    exited: dict[tuple[int, str, str], bool] = {}
    blank = []
    for row in hidden.itertuples():
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if team not in roster:
            continue
        period = int(row.period)
        if str(row.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, row, roster, id_to_name, first_names, aliases
            )
            exited[(period, team, outgoing)] = True
            exited.pop((period, team, incoming), None)
            continue
        if not _on_court(row):
            continue
        name = id_to_name.get(_person_id(row.personId))
        if name and exited.get((period, team, name)):
            blank.append(row.Index)
    hidden.loc[blank, "personId"] = 0
    return hidden


def _continued_returns(
    game_id: str, game: pd.DataFrame, box: pd.DataFrame
) -> list[tuple]:
    """Players who act again after sitting down and never get a recorded return."""

    roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    exits: dict[tuple[int, str, str], str] = {}
    returns: set[tuple[int, str, str]] = set()
    acts: dict[tuple[int, str, str], list] = {}
    for row in game.itertuples():
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if team not in roster:
            continue
        period = int(row.period)
        if str(row.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, row, roster, id_to_name, first_names, aliases
            )
            exits[(period, team, outgoing)] = incoming
            returns.add((period, team, incoming))
            exits.pop((period, team, incoming), None)
            continue
        if not _on_court(row):
            continue
        name = id_to_name.get(_person_id(row.personId))
        if name and (period, team, name) in exits:
            acts.setdefault((period, team, name), []).append(row.Index)
    found = []
    for key, indexes in acts.items():
        period, team, name = key
        if (period, team, name) in returns or len(indexes) < 2:
            continue
        found.append((indexes[0], team, name, exits[key]))
    return found


def _restore_continued_returns(
    game_id: str,
    lineups: pd.DataFrame,
    game: pd.DataFrame,
    box: pd.DataFrame,
) -> pd.DataFrame:
    returns = _continued_returns(game_id, game, box)
    if not returns:
        return lineups
    roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    restored = lineups.copy()
    by_index = {item[0]: item for item in returns}
    for period, indexes in game.groupby("period", sort=False).groups.items():
        period_rows = game.loc[indexes]
        on_court = _period_start_fives(restored, period_rows, roster)
        last_act: dict[tuple[str, str], int] = {}
        rows = list(period_rows.itertuples())
        for position, row in enumerate(rows):
            team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
            if team in on_court and str(row.actionType).lower() == "substitution":
                incoming, outgoing = _substitution(
                    game_id, row, roster, id_to_name, first_names, aliases
                )
                if outgoing in on_court[team] and incoming not in on_court[team]:
                    on_court[team] = [
                        incoming if player == outgoing else player
                        for player in on_court[team]
                    ]
            elif row.Index in by_index:
                _index, return_team, incoming, replacement = by_index[row.Index]
                if incoming not in on_court[return_team]:
                    outgoing = _return_outgoing(
                        return_team,
                        incoming,
                        replacement,
                        on_court[return_team],
                        rows[position + 1 :],
                        id_to_name,
                        last_act,
                    )
                    on_court[return_team] = [
                        incoming if player == outgoing else player
                        for player in on_court[return_team]
                    ]
            if team in on_court and _on_court(row):
                name = id_to_name.get(_person_id(row.personId))
                if name:
                    last_act[(team, name)] = position
            if team in on_court:
                other = next(name for name in on_court if name != team)
                restored.loc[row.Index, _LINEUP_COLUMNS] = (
                    on_court[team] + on_court[other]
                )
    return restored.astype("string")


def _period_start_fives(
    lineups: pd.DataFrame, period_rows: pd.DataFrame, roster: dict
) -> dict:
    on_court: dict[str, list[str]] = {}
    for row in period_rows.itertuples():
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if team not in roster or team in on_court:
            if len(on_court) == 2:
                break
            continue
        assigned = lineups.loc[row.Index]
        on_court[team] = [assigned[column] for column in _OWN]
        other = next(name for name in roster if name != team)
        if other not in on_court:
            on_court[other] = [assigned[column] for column in _OPP]
    if len(on_court) != 2:
        raise ValueError("repaired period is missing a starting five")
    return on_court


def _return_outgoing(
    team: str,
    incoming: str,
    replacement: str,
    slots: list[str],
    later_rows: list,
    id_to_name: dict,
    last_act: dict,
) -> str:
    later_names = set()
    for row in later_rows:
        later_team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if later_team != team or not _on_court(row):
            continue
        name = id_to_name.get(_person_id(row.personId))
        if name:
            later_names.add(name)
    if replacement in slots and replacement not in later_names:
        return replacement
    idle = [
        player for player in slots if player not in later_names and player != incoming
    ]
    if not idle:
        raise ValueError(f"{team} has no player to sit when {incoming} returns")
    idle.sort(key=lambda player: (last_act.get((team, player), -1), player))
    return idle[0]


def _repaired_lineups(
    game_id: str, game: pd.DataFrame, box: pd.DataFrame
) -> pd.DataFrame:
    ordered = _order_early_entries(game_id, game, box)
    hidden = _hide_exited_acts(game_id, ordered, box)
    lineups = _current_lineups(game_id, hidden, box)
    return _restore_continued_returns(game_id, lineups, ordered, box)


def _period_offset(period: int) -> int:
    offset = 0
    for earlier in range(1, period):
        offset += _REGULATION_TENTHS if earlier <= 4 else _OVERTIME_TENTHS
    return offset


def _rotation_on_court(
    stints: pd.DataFrame,
    game_id: str,
    team_id: int,
    elapsed: int,
    id_to_name: dict,
) -> list[str] | None:
    rows = stints.loc[
        stints["_game"].eq(_same_game_id(game_id))
        & stints["_team"].eq(team_id)
        & stints["_in"].le(elapsed)
        & stints["_out"].gt(elapsed)
    ]
    if len(rows) != 5:
        return None
    names = []
    for player_id in rows["_person"].tolist():
        name = id_to_name.get(int(player_id))
        if name is None:
            return None
        names.append(name)
    if len(set(names)) != 5:
        return None
    return names


def _replay_period_from(
    game_id: str,
    lineups: pd.DataFrame,
    period_rows: pd.DataFrame,
    opening: dict[str, list[str]],
    roster: dict,
    id_to_name: dict,
    first_names: dict,
    aliases: dict,
) -> bool:
    """Replay recorded substitutions from a corrected period opening five."""

    on_court = {team: list(five) for team, five in opening.items()}
    applied: dict = {}
    for row in period_rows.itertuples():
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if team in on_court and str(row.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, row, roster, id_to_name, first_names, aliases
            )
            if not _repeat_sub(applied, team, incoming, outgoing, row):
                slots = on_court[team]
                if outgoing not in slots or incoming in slots:
                    return False
                on_court[team] = [
                    incoming if player == outgoing else player for player in slots
                ]
        actor = id_to_name.get(_person_id(row.personId))
        if (
            team in on_court
            and actor
            and _on_court(row)
            and actor not in on_court[team]
        ):
            return False
        if team in on_court and pd.notna(lineups.at[row.Index, "player_1"]):
            other = next(name for name in on_court if name != team)
            lineups.loc[row.Index, _LINEUP_COLUMNS] = on_court[team] + on_court[other]
    return True


def _align_rotation_period_starts(
    game_id: str,
    lineups: pd.DataFrame,
    game: pd.DataFrame,
    box: pd.DataFrame,
    rotation: pd.DataFrame,
) -> pd.DataFrame:
    """Reset a period opening five from GameRotation when the feed omitted the sub."""

    roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    id_to_team = dict(zip(box["player_id"], box["team_abbreviation"], strict=True))
    stints = _rotation_stints(rotation)
    team_ids: dict[int, str] = {}
    game_stints = stints.loc[stints["_game"].eq(_same_game_id(game_id))]
    for player_id, team_id in zip(
        game_stints["_person"].tolist(), game_stints["_team"].tolist(), strict=True
    ):
        team = id_to_team.get(int(player_id))
        if team is not None:
            team_ids[int(team_id)] = str(team)
    aligned = lineups.copy()
    for period, period_rows in game.groupby("period", sort=False):
        period_number = int(period)
        try:
            current = _period_start_fives(aligned, period_rows, roster)
        except ValueError:
            continue
        elapsed = _period_offset(period_number)
        wanted: dict[str, list[str]] = {}
        complete = True
        for team_id, team in team_ids.items():
            names = _rotation_on_court(stints, game_id, team_id, elapsed, id_to_name)
            if names is None or team not in current:
                complete = False
                break
            wanted[team] = _place(current[team], set(names))
        if not complete or len(wanted) != 2:
            continue
        if all(set(wanted[team]) == set(current[team]) for team in current):
            continue
        replayed = aligned.copy()
        if _replay_period_from(
            game_id,
            replayed,
            period_rows,
            wanted,
            roster,
            id_to_name,
            first_names,
            aliases,
        ):
            aligned = replayed
    return aligned.astype("string")


def _lineup_minutes(
    game_id: str, game: pd.DataFrame, lineups: pd.DataFrame, box: pd.DataFrame
) -> dict[int, float]:
    id_to_name = dict(zip(box["player_id"], box["player_name"], strict=True))
    name_to_id = {name: player_id for player_id, name in id_to_name.items()}
    filled = lineups.loc[:, list(_LINEUP_COLUMNS)].copy()
    filled = filled.bfill().ffill()
    rows = list(game.itertuples())
    seconds = {int(player_id): 0.0 for player_id in box["player_id"]}
    current: list[str] = []
    for index, row in enumerate(rows):
        assigned = filled.loc[row.Index]
        if pd.notna(assigned["player_1"]):
            current = [assigned[column] for column in _LINEUP_COLUMNS]
        elapsed = _elapsed_tenths(game_id, row.period, row.clock)
        if index + 1 < len(rows):
            nxt = rows[index + 1]
            later = _elapsed_tenths(game_id, nxt.period, nxt.clock)
            duration = max(later - elapsed, 0) / 10.0
        else:
            duration = 0.0
        for name in current:
            player_id = name_to_id.get(name)
            if player_id is not None:
                seconds[int(player_id)] += duration
    return {player_id: value / 60.0 for player_id, value in seconds.items()}


def _period_candidates(
    team: str,
    period_rows: pd.DataFrame,
    current: list[str],
    roster: dict,
    id_to_name: dict,
) -> list[list[str]]:
    required = []
    for row in period_rows.itertuples():
        row_team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if row_team != team or str(row.actionType).lower() == "substitution":
            if row_team == team and str(row.actionType).lower() == "substitution":
                break
            continue
        name = id_to_name.get(_person_id(row.personId))
        if name and _on_court(row) and name not in required:
            required.append(name)
    found = []
    for extra in combinations(sorted(roster[team]), 5):
        five = list(extra)
        if all(name in five for name in required):
            found.append(_place(current, set(five)))
    return found


def _settle_second_overtime(
    game_id: str,
    lineups: pd.DataFrame,
    game: pd.DataFrame,
    box: pd.DataFrame,
) -> pd.DataFrame:
    """Repair period 6 only when events and box minutes leave one five per team."""

    if "min" not in box.columns or 6 not in set(game["period"].astype(int)):
        return lineups
    roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    period_rows = game.loc[game["period"].eq(6)]
    try:
        current = _period_start_fives(lineups, period_rows, roster)
    except ValueError:
        return lineups
    box_minutes = {
        int(player_id): float(minutes)
        for player_id, minutes in zip(box["player_id"], box["min"], strict=True)
    }
    chosen: dict[str, list[str]] = {}
    for team, opening in current.items():
        matches = []
        for candidate in _period_candidates(
            team, period_rows, opening, roster, id_to_name
        ):
            trial_open = {name: list(five) for name, five in current.items()}
            trial_open[team] = candidate
            replayed = lineups.copy()
            if not _replay_period_from(
                game_id,
                replayed,
                period_rows,
                trial_open,
                roster,
                id_to_name,
                first_names,
                aliases,
            ):
                continue
            played = _lineup_minutes(game_id, game, replayed, box)
            team_ids = [
                int(player_id)
                for player_id, abbreviation in zip(
                    box["player_id"], box["team_abbreviation"], strict=True
                )
                if str(abbreviation) == team
            ]
            if all(
                abs(played.get(player_id, 0.0) - box_minutes[player_id]) <= 0.5
                for player_id in team_ids
            ):
                matches.append(candidate)
        if len(matches) != 1:
            return lineups
        chosen[team] = matches[0]
    if all(set(chosen[team]) == set(current[team]) for team in current):
        return lineups
    settled = lineups.copy()
    if not _replay_period_from(
        game_id,
        settled,
        period_rows,
        chosen,
        roster,
        id_to_name,
        first_names,
        aliases,
    ):
        return lineups
    played = _lineup_minutes(game_id, game, settled, box)
    if any(
        abs(played.get(player_id, 0.0) - minutes) > 0.5
        for player_id, minutes in box_minutes.items()
    ):
        return lineups
    return settled.astype("string")


def _advance_returns(
    game_id: str,
    lineups: pd.DataFrame,
    game: pd.DataFrame,
    box: pd.DataFrame,
    rotation: pd.DataFrame,
) -> pd.DataFrame:
    """Move an unrecorded return back to the GameRotation entry clock."""

    ordered = _order_early_entries(game_id, game, box)
    returns = _continued_returns(game_id, ordered, box)
    if not returns:
        return lineups
    roster, id_to_name, _first_names, _aliases = _lineup_context(ordered, box)
    name_to_id = {name: player_id for player_id, name in id_to_name.items()}
    stints = _rotation_stints(rotation)
    advanced = lineups.copy()
    swaps: list[tuple[int, int, str, tuple[str, ...], tuple[str, ...]]] = []
    seen: set[tuple[int, str]] = set()
    for index, team, incoming, _replacement in returns:
        row = ordered.loc[index]
        elapsed = _elapsed_tenths(game_id, row.period, row.clock)
        person = name_to_id[incoming]
        covering = stints.loc[
            stints["_game"].eq(_same_game_id(game_id))
            & stints["_person"].eq(person)
            & stints["_in"].le(elapsed)
            & stints["_out"].gt(elapsed)
        ]
        if len(covering) != 1:
            continue
        entry = int(covering.iloc[0]["_in"])
        team_id = int(covering.iloc[0]["_team"])
        if (entry, team) in seen:
            continue
        seen.add((entry, team))
        entering = _rotation_names(
            stints, game_id, team_id, "_in", entry, id_to_name
        )
        leaving = _rotation_names(
            stints, game_id, team_id, "_out", entry, id_to_name
        )
        if not entering or len(entering) != len(leaving):
            continue
        swaps.append((int(row.period), entry, team, entering, leaving))
    swaps.extend(
        _unrecorded_rotation_swaps(
            game_id, ordered, stints, id_to_name, seen
        )
    )
    for period in sorted({swap[0] for swap in swaps}):
        _replay_rotation_swaps(
            game_id,
            advanced,
            ordered,
            box,
            period,
            [swap for swap in swaps if swap[0] == period],
            roster,
        )
    return advanced.astype("string")


def _unrecorded_rotation_swaps(
    game_id: str,
    game: pd.DataFrame,
    stints: pd.DataFrame,
    id_to_name: dict,
    seen: set[tuple[int, str]],
) -> list[tuple[int, int, str, tuple[str, ...], tuple[str, ...]]]:
    """Rotation substitutions whose clock is missing from the feed."""

    feed_clocks = set()
    name_team = {}
    for player_id, name in id_to_name.items():
        rows = stints.loc[stints["_person"].eq(player_id), "_team"]
        if len(rows):
            name_team[name] = int(rows.iloc[0])
    team_name = {}
    for row in game.itertuples():
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if str(row.actionType).lower() == "substitution":
            feed_clocks.add(_elapsed_tenths(game_id, row.period, row.clock))
        if team and team not in team_name.values():
            person = _person_id(row.personId)
            if person in id_to_name and id_to_name[person] in name_team:
                team_name[name_team[id_to_name[person]]] = team
    found = []
    game_stints = stints.loc[stints["_game"].eq(_same_game_id(game_id))]
    for entry in sorted(set(game_stints["_in"].tolist())):
        entry = int(entry)
        if entry == 0 or entry in feed_clocks:
            continue
        for team_id, team in team_name.items():
            if (entry, team) in seen:
                continue
            entering = _rotation_names(
                stints, game_id, team_id, "_in", entry, id_to_name
            )
            leaving = _rotation_names(
                stints, game_id, team_id, "_out", entry, id_to_name
            )
            if not entering or len(entering) != len(leaving):
                continue
            period = _period_at(game_id, game, entry)
            if period is None:
                continue
            seen.add((entry, team))
            found.append((period, entry, team, entering, leaving))
    return found


def _period_at(game_id: str, game: pd.DataFrame, entry: int) -> int | None:
    for row in game.itertuples():
        if _elapsed_tenths(game_id, row.period, row.clock) >= entry:
            return int(row.period)
    return None


def _rotation_names(
    stints: pd.DataFrame,
    game_id: str,
    team_id: int,
    column: str,
    elapsed: int,
    id_to_name: dict,
) -> tuple[str, ...]:
    rows = stints.loc[
        stints["_game"].eq(_same_game_id(game_id))
        & stints["_team"].eq(team_id)
        & stints[column].eq(elapsed)
    ]
    names = []
    for player_id in rows["_person"].tolist():
        name = id_to_name.get(int(player_id))
        if name is None:
            return ()
        names.append(name)
    return tuple(names)


def _replay_rotation_swaps(
    game_id: str,
    lineups: pd.DataFrame,
    game: pd.DataFrame,
    box: pd.DataFrame,
    period: int,
    swaps: list[tuple[int, int, str, str, str]],
    roster: dict,
) -> None:
    """Replay one period from the repaired fives, inserting the rotation swaps."""

    _roster, id_to_name, first_names, aliases = _lineup_context(game, box)
    period_rows = game.loc[game["period"].eq(period)]
    on_court = _period_start_fives(lineups, period_rows, roster)
    pending = sorted(swaps, key=lambda swap: (swap[1], swap[2]))
    applied: set[tuple[int, str]] = set()
    for row in period_rows.itertuples():
        elapsed = _elapsed_tenths(game_id, row.period, row.clock)
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        actor = id_to_name.get(_person_id(row.personId))
        for _swap_period, entry, swap_team, entering, leaving in pending:
            key = (entry, swap_team)
            if key in applied or elapsed < entry:
                continue
            # A player who acts on the entry clock is still on the floor for that row.
            if elapsed == entry and actor in leaving:
                continue
            current = set(on_court[swap_team])
            if set(leaving) <= current and not (set(entering) & current):
                current.difference_update(leaving)
                current.update(entering)
                if len(current) == 5:
                    on_court[swap_team] = _place(on_court[swap_team], current)
            applied.add(key)
        if team in on_court and str(row.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, row, roster, id_to_name, first_names, aliases
            )
            if outgoing in on_court[team] and incoming not in on_court[team]:
                on_court[team] = [
                    incoming if player == outgoing else player
                    for player in on_court[team]
                ]
        if team in on_court and pd.notna(lineups.at[row.Index, "player_1"]):
            other = next(name for name in on_court if name != team)
            lineups.loc[row.Index, _LINEUP_COLUMNS] = (
                on_court[team] + on_court[other]
            )


def _assign_lineups(
    game_id: str, game: pd.DataFrame, box: pd.DataFrame, lookahead: bool
) -> pd.DataFrame:
    roster = {
        team: set(names)
        for team, names in box.groupby("team_abbreviation")["player_name"]
    }
    id_to_name = dict(zip(box["player_id"], box["player_name"], strict=True))
    first_names = _first_names(box)
    aliases = _feed_aliases(game, id_to_name)
    events = _period_events(game_id, game, roster, id_to_name, first_names, aliases)
    openings = _openings(game_id, events, roster, lookahead)
    on_court = _initial_lineups(game_id, box, openings)

    records = []
    indexes = []
    applied: dict = {}
    current_period = None
    rows = list(game.itertuples())
    for position, row in enumerate(rows):
        if row.period != current_period:
            current_period = row.period
            for team in on_court:
                key = (current_period, team)
                if key not in openings:
                    raise ValueError(
                        f"{game_id} period {current_period} {team} has no events"
                    )
                on_court[team] = _place(on_court[team], openings[key])
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if team in on_court and str(row.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, row, roster, id_to_name, first_names, aliases
            )
            if not _repeat_sub(applied, team, incoming, outgoing, row):
                slots = on_court[team]
                # The player coming in is already on the floor and the player
                # going out is already off, so this row does not change the five.
                if lookahead and outgoing not in slots and incoming in slots:
                    pass
                elif outgoing not in slots or incoming in slots:
                    raise ValueError(
                        f"{game_id} {team} {row.description!r} does not match {slots}"
                    )
                else:
                    on_court[team] = [
                        incoming if player == outgoing else player for player in slots
                    ]
        elif lookahead and team in on_court and _on_court(row):
            name = id_to_name.get(_person_id(row.personId))
            slots = on_court[team]
            if name and name not in slots:
                pulled = _next_entry(
                    rows,
                    position,
                    team,
                    name,
                    slots,
                    applied,
                    game_id,
                    roster,
                    id_to_name,
                    first_names,
                    aliases,
                )
                if pulled is not None:
                    later, incoming, outgoing = pulled
                    _repeat_sub(applied, team, incoming, outgoing, later)
                    on_court[team] = [
                        incoming if player == outgoing else player for player in slots
                    ]
        if team in on_court:
            other = next(name for name in on_court if name != team)
            records.append(on_court[team] + on_court[other])
        else:
            records.append([pd.NA] * 10)
        indexes.append(row.Index)
    return pd.DataFrame(records, index=indexes, columns=_LINEUP_COLUMNS).astype(
        "string"
    )


def _delay_far_subs(game: pd.DataFrame) -> pd.DataFrame:
    """Move a substitution forward when its action number belongs later in the period."""

    if "actionNumber" not in game.columns:
        return game
    rows = list(game.itertuples())
    is_sub = [str(row.actionType).lower() == "substitution" for row in rows]
    next_number: list[int | None] = [None] * len(rows)
    upcoming = None
    upcoming_period = None
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if upcoming_period == row.period:
            next_number[index] = upcoming
        if not is_sub[index] and pd.notna(row.actionNumber):
            upcoming = int(row.actionNumber)
            upcoming_period = row.period
    keep = []
    moved = []
    for index, row in enumerate(rows):
        upcoming = next_number[index]
        if (
            is_sub[index]
            and upcoming is not None
            and pd.notna(row.actionNumber)
            and int(row.actionNumber) - upcoming >= _SUB_NUMBER_GAP
        ):
            moved.append(row)
        else:
            keep.append(row)
    for sub in sorted(
        moved, key=lambda row: (row.period, int(row.actionNumber), row.actionId)
    ):
        for index, row in enumerate(keep):
            if (
                row.actionId > sub.actionId
                and row.period == sub.period
                and pd.notna(row.actionNumber)
                and int(row.actionNumber) > int(sub.actionNumber)
            ):
                keep.insert(index, sub)
                break
        else:
            # The action number is past the rest of the period, so the clock
            # position is the one the feed gave this row.
            for index, row in enumerate(keep):
                if row.actionId > sub.actionId:
                    keep.insert(index, sub)
                    break
            else:
                keep.append(sub)
    return game.loc[[row.Index for row in keep]]


def _next_entry(
    rows,
    position,
    team,
    name,
    slots,
    applied,
    game_id,
    roster,
    id_to_name,
    first_names,
    aliases,
):
    """Return the next sub that brings ``name`` in, when no teammate acts before it."""

    period = rows[position].period
    for later in rows[position + 1 :]:
        if later.period != period:
            return None
        later_team = (
            "" if pd.isna(later.teamTricode) else str(later.teamTricode).strip()
        )
        if later_team != team:
            continue
        if str(later.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, later, roster, id_to_name, first_names, aliases
            )
            if _same_sub(applied, team, incoming, outgoing, later):
                continue
            if incoming == name and outgoing in slots and incoming not in slots:
                return later, incoming, outgoing
            return None
        if _on_court(later) and _person_id(later.personId) in id_to_name:
            return None
    return None


def _period_events(game_id, game, roster, id_to_name, first_names, aliases) -> dict:
    events: dict = {}
    applied: dict = {}
    for row in game.itertuples(index=False):
        team = "" if pd.isna(row.teamTricode) else str(row.teamTricode).strip()
        if team not in roster:
            continue
        events.setdefault(row.period, {}).setdefault(team, [])
        if str(row.actionType).lower() == "substitution":
            incoming, outgoing = _substitution(
                game_id, row, roster, id_to_name, first_names, aliases
            )
            if _repeat_sub(applied, team, incoming, outgoing, row):
                continue
            events[row.period][team].append(("sub", incoming, outgoing))
        elif _on_court(row):
            person = _person_id(row.personId)
            if person in id_to_name:
                events[row.period][team].append(("act", id_to_name[person]))
    return events


def _sub_key(incoming: str, outgoing: str, row) -> tuple:
    clock = getattr(row, "clock", None)
    clock = "" if clock is None or pd.isna(clock) else str(clock)
    return (getattr(row, "period", None), incoming, outgoing, clock)


def _same_sub(applied: dict, team: str, incoming: str, outgoing: str, row) -> bool:
    return applied.get(team) == _sub_key(incoming, outgoing, row)


def _repeat_sub(applied: dict, team: str, incoming: str, outgoing: str, row) -> bool:
    if _same_sub(applied, team, incoming, outgoing, row):
        return True
    applied[team] = _sub_key(incoming, outgoing, row)
    return False


def _on_court(row) -> bool:
    action = str(row.actionType).lower().strip()
    subtype = str(getattr(row, "subType", "")).lower().strip()
    if action in {"substitution", "ejection"}:
        return False
    # Technicals and flopping calls are often entered after the player has sat,
    # including at the start of the next period. They do not place him on the floor.
    if action == "foul" and (
        subtype in _OFF_COURT_FOULS
        or "technical" in subtype
        or "flop" in subtype
        or subtype == "bench"
    ):
        return False
    # The foul row already places this player on the floor. The matching
    # turnover is the same whistle and can be logged after he has sat down.
    return not (action == "turnover" and "offensive foul" in subtype)


def _initial_lineups(
    game_id: str, box: pd.DataFrame, openings: dict
) -> dict[str, list[str]]:
    starters = box.loc[
        box["starting"].eq(1),
        ["team_abbreviation", "player_name", "start_position"],
    ].copy()
    if starters.empty:
        first_period = min(period for period, _team in openings)
        teams = {team for period, team in openings if period == first_period}
        if len(teams) != 2:
            raise ValueError(f"{game_id} needs two teams in period {first_period}")
        return {team: sorted(openings[(first_period, team)]) for team in sorted(teams)}
    starters["_ord"] = (
        starters["start_position"].str.strip().map({"G": 0, "F": 1, "C": 2})
    )
    counts = starters.groupby("team_abbreviation").size()
    if starters["_ord"].isna().any() or len(counts) != 2 or set(counts) != {5}:
        raise ValueError(f"{game_id} needs two teams with five G, F, and C starters")
    starters = starters.sort_values(["team_abbreviation", "_ord", "player_name"])
    return {
        team: names["player_name"].tolist()
        for team, names in starters.groupby("team_abbreviation", sort=True)
    }


def _first_names(box: pd.DataFrame) -> dict[str, str]:
    if "first_name" not in box.columns:
        return {}
    names = {}
    for player, first in zip(box["player_name"], box["first_name"], strict=True):
        if pd.notna(first) and str(first).strip():
            names[player] = str(first)
    return names


def _feed_aliases(
    game: pd.DataFrame, id_to_name: dict[int, str]
) -> dict[str, set[str]]:
    aliases: dict[str, set[str]] = {}
    for row in game.itertuples(index=False):
        roster_name = id_to_name.get(_person_id(getattr(row, "personId", None)))
        if roster_name is None:
            continue
        for alias in _actor_aliases(row):
            aliases.setdefault(_fold(alias), set()).add(roster_name)
    return aliases


def _actor_aliases(row) -> list[str]:
    description = str(getattr(row, "description", "") or "").strip()
    if str(getattr(row, "actionType", "")).lower() == "substitution":
        match = _SUB_PATTERN.match(description)
        return [match.group(2).strip()] if match else []
    match = _ACTOR_NAME.match(description)
    return [match.group(1).strip()] if match else []


def _alias_on_team(
    token: str, names: set[str], aliases: dict[str, set[str]] | None
) -> str | None:
    if not aliases:
        return None
    hits = [name for name in aliases.get(_fold(token), ()) if name in names]
    if len(hits) == 1:
        return hits[0]
    return None


def _substitution(
    game_id, row, roster, id_to_name, first_names=None, aliases=None
) -> tuple[str, str]:
    team = str(row.teamTricode).strip()
    match = _SUB_PATTERN.match(str(row.description).strip())
    if match is None:
        raise ValueError(f"{game_id} unrecognized substitution: {row.description!r}")
    try:
        incoming = _resolve(match.group(1), roster[team], first_names)
    except ValueError as error:
        incoming = _alias_on_team(match.group(1), roster[team], aliases)
        if incoming is None:
            raise ValueError(f"{game_id} {team} {error}") from error
    person = _person_id(row.personId)
    if person not in id_to_name:
        raise ValueError(f"{game_id} substitution player {person} is not on the roster")
    return incoming, id_to_name[person]


def _person_id(value) -> int:
    if pd.isna(value):
        return 0
    return int(value)


def _openings(
    game_id: str, events: dict, roster: dict[str, set[str]], lookahead: bool
) -> dict:
    openings = {}
    closing: dict[str, set[str]] = {}
    for period in sorted(events):
        for team, period_events in events[period].items():
            opening = _opening_lineup(
                game_id,
                period,
                team,
                period_events,
                roster[team],
                closing.get(team),
                lookahead,
            )
            openings[(period, team)] = opening
            closing[team] = _closing(opening, period_events)
    return openings


def _opening_lineup(
    game_id, period, team, events, names: set[str], previous, lookahead: bool
) -> set[str]:
    must: list[str] = []
    for event in events:
        if event[0] != "act":
            break
        if event[1] not in must:
            must.append(event[1])
    if len(must) > 5:
        raise _LineupGap(
            f"{game_id} period {period} {team} has more than five players before a substitution"
        )
    pool = [name for name in sorted(names) if name not in must]
    found: list[set[str]] = []
    for extra in combinations(pool, 5 - len(must)):
        lineup = set(must)
        lineup.update(extra)
        if _fits(lineup, events, lookahead):
            found.append(lineup)
    if not found:
        raise _LineupGap(
            f"{game_id} period {period} {team}: expected one opening lineup, found 0"
        )
    if len(found) == 1:
        return found[0]
    if previous:
        found.sort(key=lambda lineup: (-len(lineup & previous), tuple(sorted(lineup))))
        return found[0]
    raise ValueError(
        f"{game_id} period {period} {team}: expected one opening lineup, found {len(found)}"
    )


def _closing(opening: set[str], events) -> set[str]:
    current = set(opening)
    for event in events:
        if event[0] != "sub":
            continue
        current.discard(event[2])
        current.add(event[1])
    return current


def _fits(lineup: set[str], events, lookahead: bool = False) -> bool:
    current = set(lineup)
    pulled: set[int] = set()
    for index, event in enumerate(events):
        if index in pulled:
            continue
        if event[0] == "act":
            if event[1] not in current:
                if not lookahead or not _pull_entry(events, index, current, pulled):
                    return False
        else:
            incoming, outgoing = event[1], event[2]
            if lookahead and outgoing not in current and incoming in current:
                continue
            if outgoing not in current or incoming in current:
                return False
            current.discard(outgoing)
            current.add(incoming)
    return True


def _pull_entry(events, index: int, current: set[str], pulled: set[int]) -> bool:
    actor = events[index][1]
    for later in range(index + 1, len(events)):
        if later in pulled:
            continue
        kind = events[later][0]
        if kind == "act":
            return False
        incoming, outgoing = events[later][1], events[later][2]
        if incoming == actor and outgoing in current and incoming not in current:
            current.discard(outgoing)
            current.add(incoming)
            pulled.add(later)
            return True
        return False
    return False


def _place(previous: list[str], opening: set[str]) -> list[str]:
    slots = [name if name in opening else None for name in previous]
    newcomers = sorted(opening - set(previous))
    fill = iter(newcomers)
    return [name if name is not None else next(fill) for name in slots]


def _shot_distance_feet(distance, x_legacy, y_legacy) -> float:
    if pd.notna(distance) and float(distance) > 0:
        return float(distance)
    return math.hypot(float(x_legacy), float(y_legacy)) / 10


def _shot_side(x_feet: float, y_feet: float) -> str:
    angle = abs(math.degrees(math.atan2(x_feet, y_feet)))
    if angle >= CORNER_DEGREES:
        return "left" if x_feet < 0 else "right"
    if angle <= CENTER_DEGREES:
        return "center"
    return "left wing" if x_feet < 0 else "right wing"


def _shot_area(distance, x_legacy, y_legacy, shot_value) -> str:
    x_feet = float(x_legacy) / 10
    y_feet = float(y_legacy) / 10
    feet = _shot_distance_feet(distance, x_legacy, y_legacy)
    three = int(shot_value) == 3
    if feet <= RESTRICTED_FEET:
        return "Restricted Area"
    if (
        not three
        and abs(x_feet) <= LANE_HALF_FEET
        and -BASELINE_FEET <= y_feet <= FREE_THROW_FEET
    ):
        return "Paint(Non-RA)"
    side = _shot_side(x_feet, y_feet)
    if three:
        return {
            "left": "left corner 3",
            "right": "right corner 3",
            "center": "center 3",
            "left wing": "left wing 3",
            "right wing": "right wing 3",
        }[side]
    return {
        "left": "mid-range left",
        "right": "mid-range right",
        "center": "mid-range center",
        "left wing": "left wing mid-range",
        "right wing": "right wing mid-range",
    }[side]


def _shot_detail(distance, x_legacy, y_legacy, shot_value) -> str:
    feet = _shot_distance_feet(distance, x_legacy, y_legacy)
    if feet <= 8:
        return "0-8 center"
    if feet <= 16:
        band = "8-16"
    elif feet < 24:
        band = "16-24"
    else:
        band = "24+"
    x_feet = float(x_legacy) / 10
    y_feet = float(y_legacy) / 10
    angle = abs(math.degrees(math.atan2(x_feet, y_feet)))
    if angle >= CORNER_DEGREES and int(shot_value) == 3:
        side = "left corner" if x_feet < 0 else "right corner"
    elif angle <= CENTER_DEGREES:
        side = "center"
    else:
        side = "left" if x_feet < 0 else "right"
    return f"{band} {side}"


def _add_shot_columns(frame: pd.DataFrame) -> None:
    shots = frame["actionType"].isin(["Made Shot", "Missed Shot"])
    frame["shotArea"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    frame["shotDetails"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    if not shots.any():
        return
    chosen = frame.loc[shots, ["shotDistance", "xLegacy", "yLegacy", "shotValue"]]
    frame.loc[shots, "shotArea"] = [
        _shot_area(distance, x_coord, y_coord, value)
        for distance, x_coord, y_coord, value in chosen.itertuples(index=False)
    ]
    frame.loc[shots, "shotDetails"] = [
        _shot_detail(distance, x_coord, y_coord, value)
        for distance, x_coord, y_coord, value in chosen.itertuples(index=False)
    ]
