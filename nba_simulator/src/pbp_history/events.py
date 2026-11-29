"""Canonical events: one row per feed action, in play order, with sides resolved.

Semantics established against the 2024-25 to 2026-27 cleaned feeds:

- ``actionId`` runs 1..N inside every game and the period clock never runs
  backward in that order. ``actionNumber`` is the order rows were logged and
  goes backward thousands of times a season, so it is kept only as a reference.
- ``teamTricode`` is blank on team rows (team rebounds, timeouts, heaves).
  Those rows carry the side in ``location`` (``h`` or ``v``) and a team id in
  ``personId``; ``teamId`` is 0 on them.
- Steals and blocks are their own rows with a blank ``actionType``.
- ``scoreHome``/``scoreAway`` were forward-filled by the cleaning step. A small
  number of feed rows carry a score from another point in the game, so the
  score here is rebuilt from the scoring events and the feed score is kept for
  comparison only.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pbp_history.constants import (
    ACTION_TYPES,
    OVERTIME_PERIOD_SECONDS,
    REGULATION_PERIOD_SECONDS,
    REGULATION_PERIODS,
    TEAM_ID_MAX,
    TEAM_ID_MIN,
)

_CLOCK = re.compile(r"^PT(\d+)M(\d+(?:\.\d+)?)S$")
_FT_COUNT = re.compile(r"(\d+) of (\d+)")

PBP_COLUMNS = (
    "gameId",
    "actionId",
    "actionNumber",
    "period",
    "clock",
    "teamTricode",
    "personId",
    "actionType",
    "subType",
    "description",
    "location",
    "scoreHome",
    "scoreAway",
    "shotValue",
    "shotResult",
)
BOX_COLUMNS = (
    "game_id",
    "game_date",
    "team_id",
    "team_abbreviation",
    "matchup",
    "team_pts",
    "team_poss",
)


def clock_seconds(clock: str) -> float:
    """Seconds left in the period from an ISO clock such as ``PT11M47.00S``."""

    match = _CLOCK.match(str(clock).strip())
    if match is None:
        raise ValueError(f"unreadable period clock {clock!r}")
    return int(match.group(1)) * 60 + float(match.group(2))


def period_length(period: int) -> float:
    return (
        REGULATION_PERIOD_SECONDS
        if period <= REGULATION_PERIODS
        else OVERTIME_PERIOD_SECONDS
    )


def elapsed_seconds(period: int, remaining: float) -> float:
    """Game seconds played when ``remaining`` is left in ``period``."""

    if period < 1:
        raise ValueError(f"period must be positive, got {period}")
    regulation = min(period - 1, REGULATION_PERIODS) * REGULATION_PERIOD_SECONDS
    overtime = max(period - 1 - REGULATION_PERIODS, 0) * OVERTIME_PERIOD_SECONDS
    return regulation + overtime + period_length(period) - remaining


def season_of_game(game_id: str) -> str:
    start = 2000 + int(str(game_id)[3:5])
    return f"{start}-{(start + 1) % 100:02d}"


def require_columns(frame: pd.DataFrame, columns, label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing {missing}")


def build_games(pbp: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """One row per play-by-play game: sides from the feed, totals from the box.

    Home is the tricode whose rows the feed marks ``h``. The box matchup
    (``vs.`` for the home side) is kept as a cross-check, not the source,
    because a few box games have no ``vs.`` row.
    """

    require_columns(pbp, PBP_COLUMNS, "play-by-play")
    require_columns(box, BOX_COLUMNS, "box score")
    rows = pbp.loc[pbp["teamTricode"].astype(str).str.strip().ne("")].copy()
    rows["game_id"] = rows["gameId"].astype(str)
    rows["tricode"] = rows["teamTricode"].astype(str).str.strip()
    rows["is_home"] = rows["location"].eq("h")
    rows["is_away"] = rows["location"].eq("v")
    teams = (
        rows.groupby(["game_id", "tricode"])
        .agg(home_rows=("is_home", "sum"), away_rows=("is_away", "sum"))
        .reset_index()
    )
    team_ids = _team_ids_by_tricode(pbp, box)

    box = box.copy()
    box["game_id"] = box["game_id"].astype(str)
    box_teams = box.groupby(["game_id", "team_id"], as_index=False).agg(
        tricode=("team_abbreviation", "first"),
        matchup=("matchup", "first"),
        pts=("team_pts", "first"),
        poss=("team_poss", "first"),
        game_date=("game_date", "first"),
    )

    records = []
    for game_id in sorted(pbp["gameId"].astype(str).unique()):
        in_box = box_teams.loc[box_teams["game_id"].eq(game_id)].set_index("tricode")
        home_tri, away_tri, source = _home_away(
            teams.loc[teams["game_id"].eq(game_id)], in_box
        )
        record = {
            "game_id": game_id,
            "season": season_of_game(game_id),
            "home_tricode": home_tri,
            "away_tricode": away_tri,
            "home_team_id": team_ids.get(home_tri),
            "away_team_id": team_ids.get(away_tri),
            "home_source": source,
        }
        record["has_box"] = len(in_box) == 2
        record["game_date"] = (
            pd.to_datetime(in_box["game_date"].iloc[0]).normalize()
            if len(in_box)
            else pd.NaT
        )
        for side, tri in (("home", home_tri), ("away", away_tri)):
            present = tri is not None and tri in in_box.index
            record[f"{side}_pts_box"] = in_box.at[tri, "pts"] if present else np.nan
            record[f"{side}_poss_box"] = in_box.at[tri, "poss"] if present else np.nan
        box_home = in_box.index[
            in_box["matchup"].astype(str).str.contains(" vs. ")
        ].tolist()
        record["box_home_agrees"] = bool(box_home == [home_tri]) if box_home else pd.NA
        records.append(record)
    games = pd.DataFrame.from_records(records)
    for column in ("home_team_id", "away_team_id"):
        games[column] = games[column].astype("Int64")
    return games


def _home_away(
    feed_teams: pd.DataFrame, in_box: pd.DataFrame
) -> tuple[str | None, str | None, str]:
    """Home from the feed's ``h``/``v`` marks.

    The box fills in a side the feed never names.
    """

    share = dict(
        zip(
            feed_teams["tricode"],
            feed_teams["home_rows"] - feed_teams["away_rows"],
            strict=True,
        )
    )
    home = [tri for tri, value in share.items() if value > 0]
    away = [tri for tri, value in share.items() if value < 0]
    home_tri = home[0] if len(home) == 1 else None
    away_tri = away[0] if len(away) == 1 else None
    if home_tri and away_tri:
        return home_tri, away_tri, "feed"
    box_tris = list(in_box.index)
    if len(box_tris) != 2:
        return home_tri, away_tri, "unresolved"
    if home_tri in box_tris:
        return (
            home_tri,
            next(tri for tri in box_tris if tri != home_tri),
            "feed_and_box",
        )
    if away_tri in box_tris:
        return (
            next(tri for tri in box_tris if tri != away_tri),
            away_tri,
            "feed_and_box",
        )
    box_home = in_box.index[
        in_box["matchup"].astype(str).str.contains(" vs. ")
    ].tolist()
    if len(box_home) == 1:
        return box_home[0], next(tri for tri in box_tris if tri != box_home[0]), "box"
    return None, None, "unresolved"


def _team_ids_by_tricode(pbp: pd.DataFrame, box: pd.DataFrame) -> dict[str, int]:
    ids = {
        str(tri): int(team)
        for tri, team in box.drop_duplicates("team_abbreviation")[
            ["team_abbreviation", "team_id"]
        ].itertuples(index=False)
    }
    if "teamId" in pbp.columns:
        feed = pbp.loc[pbp["teamId"].gt(0), ["teamTricode", "teamId"]].drop_duplicates()
        for tri, team in feed.itertuples(index=False):
            ids.setdefault(str(tri).strip(), int(team))
    return ids


def build_events(pbp: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Canonical event rows ordered by ``(game_id, event_seq)``."""

    require_columns(pbp, PBP_COLUMNS, "play-by-play")
    frame = pbp.copy()
    frame["game_id"] = frame["gameId"].astype(str)
    frame = frame.sort_values(["game_id", "actionId"], kind="stable").reset_index(
        drop=True
    )
    if frame.duplicated(["game_id", "actionId"]).any():
        raise ValueError("actionId repeats inside a game; play order is undefined")

    out = pd.DataFrame(
        {
            "game_id": frame["game_id"],
            "event_seq": frame["actionId"].astype("int64"),
            "action_number": frame["actionNumber"].astype("int64"),
            "period": frame["period"].astype("int64"),
            "clock": frame["clock"].astype(str),
        }
    )
    out["period_remaining_s"] = _clock_column(out["clock"])
    out["elapsed_s"] = [
        elapsed_seconds(period, remaining)
        for period, remaining in zip(
            out["period"], out["period_remaining_s"], strict=True
        )
    ]

    _add_sides(out, frame, games)
    _add_actor(out, frame)
    _add_event_kind(out, frame)
    _add_shots_and_free_throws(out, frame)
    out["score_home_feed"] = frame["scoreHome"].astype("Int64")
    out["score_away_feed"] = frame["scoreAway"].astype("Int64")
    return out


def _clock_column(clock: pd.Series) -> pd.Series:
    parts = clock.str.extract(r"^PT(\d+)M(\d+(?:\.\d+)?)S$")
    if parts.isna().any().any():
        bad = clock[parts.isna().any(axis=1)].iloc[0]
        raise ValueError(f"unreadable period clock {bad!r}")
    return parts[0].astype(float) * 60 + parts[1].astype(float)


def _add_sides(out: pd.DataFrame, frame: pd.DataFrame, games: pd.DataFrame) -> None:
    lookup = games.set_index("game_id")
    home_tri = out["game_id"].map(lookup["home_tricode"])
    away_tri = out["game_id"].map(lookup["away_tricode"])
    tricode = frame["teamTricode"].astype(str).str.strip()
    from_tricode = np.select(
        [tricode.ne("") & tricode.eq(home_tri), tricode.ne("") & tricode.eq(away_tri)],
        ["home", "away"],
        default="",
    )
    location = frame["location"].astype(str).str.strip()
    from_location = np.select(
        [location.eq("h"), location.eq("v")], ["home", "away"], default=""
    )
    side = np.where(from_tricode != "", from_tricode, from_location)
    out["side"] = pd.Series(side, index=out.index).replace("", None)
    out["side_source"] = np.select(
        [from_tricode != "", from_location != ""],
        ["tricode", "location"],
        default="none",
    )
    out["side_conflict"] = (
        (from_tricode != "") & (from_location != "") & (from_tricode != from_location)
    )
    out["team_id"] = np.where(
        out["side"].eq("home"),
        out["game_id"].map(lookup["home_team_id"]),
        np.where(
            out["side"].eq("away"), out["game_id"].map(lookup["away_team_id"]), pd.NA
        ),
    )
    out["team_id"] = out["team_id"].astype("Int64")
    out["team_tricode"] = np.where(
        out["side"].eq("home"),
        home_tri,
        np.where(out["side"].eq("away"), away_tri, None),
    )


def _add_actor(out: pd.DataFrame, frame: pd.DataFrame) -> None:
    person = pd.to_numeric(frame["personId"], errors="coerce").fillna(0).astype("int64")
    is_team = person.between(TEAM_ID_MIN, TEAM_ID_MAX)
    out["is_team_actor"] = is_team.to_numpy()
    out["person_id"] = person.where(~is_team & person.gt(0)).astype("Int64")
    name = (
        frame["playerName"]
        if "playerName" in frame.columns
        else pd.Series("", index=frame.index)
    )
    out["player_name"] = name.astype(str).where(out["person_id"].notna(), None)


def _add_event_kind(out: pd.DataFrame, frame: pd.DataFrame) -> None:
    # The 2021-22 feed leaves actionType and subType null on steal and block
    # rows; later seasons leave them empty.
    action = frame["actionType"].fillna("").astype(str).str.strip()
    sub = frame["subType"].fillna("").astype(str).str.strip()
    description = frame["description"].fillna("").astype(str)
    kind = action.map(ACTION_TYPES)
    kind = kind.mask(action.eq("period") & sub.eq("start"), "period_start")
    kind = kind.mask(action.eq("period") & sub.eq("end"), "period_end")
    blank = action.eq("")
    kind = kind.mask(blank & description.str.contains(r"STEAL \(", regex=True), "steal")
    kind = kind.mask(blank & description.str.contains(r"BLOCK \(", regex=True), "block")
    out["event_type"] = kind.fillna("unknown")
    out["action_type"] = action
    out["sub_type"] = sub
    out["description"] = description


def _add_shots_and_free_throws(out: pd.DataFrame, frame: pd.DataFrame) -> None:
    kind = out["event_type"]
    is_shot = kind.isin(["made_shot", "missed_shot", "heave"])
    out["shot_value"] = frame["shotValue"].astype("Int64").where(is_shot)
    out["shot_made"] = (
        frame["shotResult"].astype(str).eq("Made").where(is_shot).astype("boolean")
    )
    for source, target in (
        ("shotDistance", "shot_distance"),
        ("xLegacy", "x_legacy"),
        ("yLegacy", "y_legacy"),
        ("shotArea", "shot_area"),
        ("shotDetails", "shot_details"),
    ):
        if source in frame.columns:
            out[target] = frame[source].where(is_shot)

    is_ft = kind.eq("free_throw")
    sub = out["sub_type"].str.lower()
    counts = out["sub_type"].str.extract(_FT_COUNT)
    out["ft_number"] = (
        pd.to_numeric(counts[0], errors="coerce").where(is_ft).astype("Int64")
    )
    out["ft_total"] = (
        pd.to_numeric(counts[1], errors="coerce").where(is_ft).astype("Int64")
    )
    lone = is_ft & out["ft_number"].isna()
    out.loc[lone, ["ft_number", "ft_total"]] = 1
    out["ft_kind"] = pd.Series(
        np.select(
            [
                sub.str.contains("technical"),
                sub.str.contains("flagrant"),
                sub.str.contains("clear path"),
            ],
            ["technical", "flagrant", "clear_path"],
            default="regular",
        ),
        index=out.index,
    ).where(is_ft)
    # The feed marks a miss with an upper-case "MISS " prefix. A case-blind
    # check reads every free throw by Yves Missi as a miss.
    out["ft_made"] = (
        (~out["description"].str.startswith("MISS ")).where(is_ft).astype("boolean")
    )

    shot_points = out["shot_value"].fillna(0).where(out["shot_made"].fillna(False), 0)
    ft_points = out["ft_made"].fillna(False).astype(int)
    out["points"] = (shot_points + ft_points).astype("int64")
