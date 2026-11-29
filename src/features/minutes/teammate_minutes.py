"""Teammate with/without minutes and play-by-play rotation features.

Every feature on a row uses only games with a strictly earlier ``game_date``
in the same team-season. Two games on the same date do not see each other:
tip order is not in the box score, so same-day rows stay out of the window.

``x_out_today`` is the historical stand-in for a pregame availability report.
A teammate is out when their box minutes are under ``OUT_MINUTES`` or they
have no row while their roster spell still covers the game. The flag is not
the target player's minutes.

Garbage time here is fourth quarter only: absolute margin at least 20 with
under five minutes left, or at least 25 with under eight minutes left. That
is narrower than ``pbp_role``, which also treats a 15-point game inside the
last five minutes as garbage. A slice is classified by the margin at its
start. Overtime is never garbage and never close.

Spread sign matches ``team_spread_canonical``: negative means the team is
favored. Close is an absolute spread of 3 or less, moderate is up to but
not including 10, and 10 or more is a blowout favorite or underdog.

Co-play, importance, and the with/without split are prior team-season
totals. The same three thresholds apply to every player: top 3 teammates,
8 games with the teammate out before a pairwise delta is published, and
shrinkage ``n / (n + 10)``. Teammates who fail the sample gate keep their
identity, importance, and out flag; the delta and the quarter split stay
missing. No external market feed is read. Spreads are used only when the
caller supplies them.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

OUT_MINUTES = 10.0
MIN_GAMES_WITHOUT = 8
TOP_TEAMMATES = 3
SHRINKAGE_K = 10.0
STINT_TOLERANCE_MIN = 0.5
SPREAD_CLOSE = 3.0
SPREAD_BLOWOUT = 10.0
GARBAGE_MARGIN = 20.0
GARBAGE_LATE_REMAINING_SEC = 300.0
GARBAGE_WIDE_MARGIN = 25.0
GARBAGE_WIDE_REMAINING_SEC = 480.0
CLOSE_MARGIN = 5.0
CLOSE_ELAPSED_SEC = 420.0
REGULATION_SEC = 720
OVERTIME_SEC = 300

_CLOCK_PT = re.compile(r"^PT(?:(\d+)M)?(\d+(?:\.\d+)?)S$")
_CLOCK_COLON = re.compile(r"^(\d+):(\d+(?:\.\d+)?)$")
_OFF_FLOOR_FOUL = ("technical", "delay", "flop", "bench")

_BOX_ALIASES = {
    "game_id": ("game_id", "gameId", "GAME_ID"),
    "game_date": ("game_date", "date", "GAME_DATE"),
    "team": ("team", "team_abbreviation", "teamTricode"),
    "player_id": ("player_id", "personId", "PLAYER_ID"),
    "minutes": ("minutes", "min", "MIN"),
    "season": ("season", "season_year"),
    "spread": ("spread", "player_team_spread", "team_spread"),
}
_PBP_ALIASES = {
    "game_id": ("game_id", "gameId", "GAME_ID"),
    "period": ("period", "PERIOD"),
    "clock": ("clock", "CLOCK"),
    "event_type": ("event_type", "actionType", "action_type"),
    "team": ("team", "teamTricode", "team_abbreviation"),
    "player_id": ("player_id", "personId"),
    "player_in": ("player_in", "player_in_id"),
    "player_out": ("player_out", "player_out_id"),
    "score_home": ("score_home", "scoreHome"),
    "score_away": ("score_away", "scoreAway"),
    "order": ("order", "actionId", "action_id"),
    "foul_type": ("foul_type", "subType", "subtype"),
    "elapsed_sec": ("elapsed_sec", "elapsed"),
}

_QUARTERS = (1, 2, 3, 4)
_SPREAD_BUCKETS = (
    "close",
    "moderate",
    "blowout_fav",
    "blowout_dog",
)
_UNIVARIATE = (
    *(f"q{quarter}_min_avg" for quarter in _QUARTERS),
    "first_stint_q1_avg",
    "first_stint_q3_avg",
    "first_subout_h1_avg",
    "first_subout_h2_avg",
    "foul2_min_lost_avg",
    "foul4_min_lost_avg",
    "foul3_by_half_share",
    "garbage_min_avg",
    "blowout_min_lost_avg",
    "close_finish_play_rate",
    *(f"min_avg_spread_{bucket}" for bucket in _SPREAD_BUCKETS),
    "missing_minutes",
    "missing_coplay_weight",
)


def _slot_feature_names(slot: int) -> tuple[str, ...]:
    base = (
        f"coplay_min_{slot}",
        f"coplay_share_{slot}",
        f"minutes_share_{slot}",
        f"importance_{slot}",
        f"min_with_{slot}",
        f"min_without_{slot}",
        f"min_delta_{slot}",
        f"n_without_{slot}",
        f"min_delta_shrunk_{slot}",
        f"x_out_{slot}",
    )
    quarters = tuple(
        column
        for quarter in _QUARTERS
        for column in (f"q{quarter}_with_{slot}", f"q{quarter}_without_{slot}")
    )
    return base + quarters


# Numeric columns for the NGBoost minutes model. Teammate ids stay off this
# list: the booster cannot split on a player id, and the id is only there so
# a row can be read back to a person.
TEAMMATE_MINUTES_FEATURES = (
    tuple(
        column
        for slot in range(1, TOP_TEAMMATES + 1)
        for column in _slot_feature_names(slot)
    )
    + _UNIVARIATE
)
TEAMMATE_ID_COLUMNS = tuple(f"teammate_{slot}" for slot in range(1, TOP_TEAMMATES + 1))
_LINEUP_EVENT_COLUMNS = (
    "gameId",
    "actionId",
    "period",
    "clock",
    "location",
    "scoreHome",
    "scoreAway",
    "teamTricode",
    "actionType",
    "personId",
    "subType",
    *(f"player_{index}" for index in range(1, 6)),
)


@dataclass(frozen=True)
class Spell:
    """Inclusive start, exclusive end, on ``(game_date, game_id)``."""

    player_id: str
    season: str
    team: str
    start: tuple
    end: tuple | None


@dataclass(frozen=True)
class StintValidation:
    n_games: int
    n_failed_games: int
    fail_rate: float
    worst: pd.DataFrame


def shrink_delta(
    delta: float,
    n_without: float,
    k: float = SHRINKAGE_K,
) -> float:
    """Pull a with/without gap toward zero. The sample gate lives elsewhere."""
    if not math.isfinite(delta) or not math.isfinite(n_without):
        return math.nan
    return float(delta) * float(n_without) / (float(n_without) + k)


def is_garbage(period: int, elapsed_sec: float, margin_abs: float) -> bool:
    """True when this instant is garbage time for either team."""
    if int(period) != 4:
        return False
    remaining = REGULATION_SEC - float(elapsed_sec)
    gap = abs(float(margin_abs))
    if gap >= GARBAGE_MARGIN and remaining < GARBAGE_LATE_REMAINING_SEC:
        return True
    return gap >= GARBAGE_WIDE_MARGIN and remaining < GARBAGE_WIDE_REMAINING_SEC


def spread_bucket(spread: float) -> str | None:
    """Bucket a team spread. Negative spreads are favorites."""
    if spread is None or not math.isfinite(float(spread)):
        return None
    value = float(spread)
    if value <= -SPREAD_BLOWOUT:
        return "blowout_fav"
    if value >= SPREAD_BLOWOUT:
        return "blowout_dog"
    if abs(value) <= SPREAD_CLOSE:
        return "close"
    return "moderate"


def build_stints(box: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """Lineup intervals with start and end score margin, one team at a time.

    Quarter 1 opens with the five starters. Later quarters open from the
    first substitution and the first on-court event, then from whoever
    finished the previous quarter. A player who never touches the ball and
    is never substituted still keeps the seat they already held. Rows split
    when the score changes so garbage time can use the margin that was
    actually on the board.
    """
    players = normalize_box(box)
    events = normalize_pbp(pbp)
    frames = []
    game_ids = list(
        dict.fromkeys([*players["game_id"].tolist(), *events["game_id"].tolist()])
    )
    for game_id in game_ids:
        if game_id == "":
            continue
        game_box = players[players["game_id"].eq(game_id)]
        game_events = events[events["game_id"].eq(game_id)]
        if game_box.empty:
            continue
        frames.append(_game_stints(game_box, game_events))
    if not frames:
        return _empty_stints()
    return pd.concat(frames, ignore_index=True)


def validate_stints(
    stints: pd.DataFrame,
    box: pd.DataFrame,
    tolerance: float = STINT_TOLERANCE_MIN,
) -> StintValidation:
    """Compare summed stint minutes to the box. A game fails if any player does."""
    players = normalize_box(box)
    credited = _stint_minutes(stints)
    compared = players.loc[:, ["game_id", "player_id", "team", "minutes"]].merge(
        credited,
        on=["game_id", "player_id"],
        how="outer",
    )
    compared["minutes"] = compared["minutes"].fillna(0.0)
    compared["stint_min"] = compared["stint_min"].fillna(0.0)
    compared["abs_error"] = (compared["minutes"] - compared["stint_min"]).abs()
    failed = compared[compared["abs_error"] > tolerance]
    n_games = int(players["game_id"].nunique())
    n_failed = int(failed["game_id"].nunique())
    rate = n_failed / n_games if n_games else math.nan
    worst = compared.sort_values(
        ["abs_error", "game_id", "player_id"],
        ascending=[False, True, True],
        kind="mergesort",
    ).head(10)
    worst = worst.rename(columns={"minutes": "box_min"}).loc[
        :,
        ["game_id", "player_id", "team", "box_min", "stint_min", "abs_error"],
    ]
    return StintValidation(n_games, n_failed, rate, worst.reset_index(drop=True))


def format_stint_validation(report: StintValidation) -> str:
    """Percent of games outside the tolerance, then the worst player-games."""
    percent = 100.0 * report.fail_rate if math.isfinite(report.fail_rate) else math.nan
    lines = [
        (
            f"Games failing stint check (>{STINT_TOLERANCE_MIN:g} min): "
            f"{report.n_failed_games}/{report.n_games} ({percent:.1f}%)"
        ),
        "Worst 10 player-games:",
        report.worst.to_string(index=False),
    ]
    return "\n".join(lines)


def features_from_stints(
    box: pd.DataFrame,
    stints: pd.DataFrame,
    pbp: pd.DataFrame | None = None,
    *,
    lines: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Prior-only teammate and rotation features, one row per player-game."""
    players = _apply_lines(normalize_box(box), lines)
    prepared = _prepare_stints(stints)
    events = normalize_pbp(pbp) if pbp is not None else normalize_pbp(pd.DataFrame())
    realized = _attach_realized(players, events)
    spells = roster_spells(players)
    return _prior_features(realized, prepared, spells)


def stints_from_lineups(events: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Stints from cleaned play-by-play, where each row already has the five.

    The five on a row is the five after that event. Time since the previous
    event belongs to the previous five. The first non-sub five in a period
    is on the floor from the start of the period, which is how a player who
    never appears in the feed still gets his minutes.
    """
    if events is None or events.empty:
        return _empty_stints()
    prepared = _prepare_lineup_events(events)
    names = _lineup_names(box)
    frames = []
    for game_id, game in prepared.groupby("game_id", sort=False):
        lookup = names.get(str(game_id), {})
        frames.append(_lineup_game(str(game_id), game, lookup))
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return _empty_stints()
    return _collapse(pd.concat(frames, ignore_index=True))


def add_teammate_minutes_features(
    frame: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Join the NGBoost teammate columns onto a player-game frame.

    ``events`` are cleaned play-by-play rows. The returned frame keeps every
    original column. ``teammate_1`` through ``teammate_3`` are ids for
    inspection. ``TEAMMATE_MINUTES_FEATURES`` is the numeric model list.
    """
    stints = stints_from_lineups(events, frame)
    featured = features_from_stints(frame, stints, events)
    keep = ["game_id", "player_id", *TEAMMATE_ID_COLUMNS, *TEAMMATE_MINUTES_FEATURES]
    slim = featured.loc[:, keep].rename(
        columns={"game_id": "_gid", "player_id": "_pid"}
    )
    left = frame.copy()
    left["_gid"] = left["game_id"].map(_game_id)
    left["_pid"] = left["player_id"].map(_player_id)
    merged = left.merge(slim, on=["_gid", "_pid"], how="left", validate="one_to_one")
    return merged.drop(columns=["_gid", "_pid"])


def load_lineup_events(root: Path) -> pd.DataFrame:
    """Cleaned play-by-play used to build teammate stints.

    Same season files as the role features. There is no cleaned feed before
    2021-22.
    """
    from .pbp_role import _CLEANED

    folder = Path(root) / "data" / "PlayByPlay" / "cleaned"
    frames = []
    found = []
    skipped = []
    for season, name in _CLEANED.items():
        path = folder / name
        if not path.exists():
            skipped.append(season)
            continue
        frames.append(pd.read_parquet(path, columns=list(_LINEUP_EVENT_COLUMNS)))
        found.append(season)
    if not frames:
        raise FileNotFoundError(f"no cleaned play-by-play in {folder}")
    print(f"Lineup seasons read: {', '.join(found)}")
    if skipped:
        print(f"Lineup seasons missing: {', '.join(skipped)}")
    print("No cleaned play-by-play before 2021-22.")
    return pd.concat(frames, ignore_index=True)


def _lineup_names(box: pd.DataFrame) -> dict[str, dict[str, str]]:
    if "player_name" not in box.columns:
        raise ValueError("box is missing player_name, so lineup names cannot be joined")
    names = box.loc[:, ["game_id", "player_id", "player_name"]].copy()
    names["game_id"] = names["game_id"].map(_game_id)
    names["player_id"] = names["player_id"].map(_player_id)
    names["player_name"] = names["player_name"].astype("string").str.strip()
    names = names.dropna(subset=["player_name"])
    names = names[names["player_name"].ne("") & names["player_id"].ne("")]
    names = names.drop_duplicates(["game_id", "player_name", "player_id"])
    if names.duplicated(["game_id", "player_name"]).any():
        raise ValueError("duplicate player_name in a game")
    lookup: dict[str, dict[str, str]] = defaultdict(dict)
    for row in names.itertuples(index=False):
        lookup[row.game_id][row.player_name] = row.player_id
    return lookup


def _prepare_lineup_events(events: pd.DataFrame) -> pd.DataFrame:
    from .pbp_role import elapsed_cs

    required = (
        "gameId",
        "period",
        "clock",
        "teamTricode",
        *(f"player_{i}" for i in range(1, 6)),
    )
    missing = [column for column in required if column not in events.columns]
    if missing:
        raise ValueError("play-by-play is missing " + ", ".join(missing))
    frame = events.copy()
    frame["game_id"] = frame["gameId"].map(_game_id)
    frame["team"] = frame["teamTricode"].map(
        lambda value: "" if pd.isna(value) else str(value).strip()
    )
    frame["period"] = pd.to_numeric(frame["period"], errors="coerce")
    frame["elapsed_sec"] = elapsed_cs(frame["clock"], frame["period"]) / 100.0
    frame["order"] = pd.to_numeric(
        frame.get("actionId", pd.Series(np.arange(len(frame)))), errors="coerce"
    )
    frame["order"] = frame["order"].fillna(
        pd.Series(np.arange(len(frame)), index=frame.index)
    )
    frame["location"] = _blank_text(
        frame.get("location", pd.Series("", index=frame.index))
    )
    frame["action"] = _blank_text(
        frame.get("actionType", pd.Series("", index=frame.index))
    )
    for column in ("scoreHome", "scoreAway"):
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["period", "elapsed_sec"])
    frame["period"] = frame["period"].astype(int)
    frame = frame.sort_values(
        ["game_id", "period", "elapsed_sec", "order"], kind="mergesort"
    )
    for column in ("scoreHome", "scoreAway"):
        frame[column] = frame.groupby("game_id", sort=False)[column].ffill()
    return frame


def _lineup_game(
    game_id: str, game: pd.DataFrame, lookup: dict[str, str]
) -> pd.DataFrame:
    rows = []
    margin = 0.0
    for period, block in game.groupby("period", sort=True):
        length = float(_period_length(int(period)))
        parsed = [
            _lineup_row(row, lookup, game_id, margin)
            for row in block.itertuples(index=False)
        ]
        margin = _walk_period(rows, game_id, int(period), length, parsed, margin)
    if not rows:
        return _empty_stints()
    return pd.DataFrame(rows)


def _lineup_row(row, lookup: dict[str, str], game_id: str, carried: float) -> dict:
    five = []
    complete = True
    for index in range(1, 6):
        value = getattr(row, f"player_{index}")
        if (
            value is None
            or pd.isna(value)
            or str(value).strip() in {"", "<NA>", "nan", "None"}
        ):
            complete = False
            break
        name = str(value).strip()
        player_id = lookup.get(name)
        if player_id is None:
            raise ValueError(f"{game_id} lineup name {name!r} has no box row")
        five.append(player_id)
    home = float(row.scoreHome) if pd.notna(row.scoreHome) else math.nan
    away = float(row.scoreAway) if pd.notna(row.scoreAway) else math.nan
    # A missing side cannot be signed. 2021-22 period rows and some fouls
    # have a score and a null location; treating that null as false used to
    # raise, and treating it as home would flip the away margin.
    side = _text(row.location)
    event_margin = carried
    if math.isfinite(home) and math.isfinite(away) and side in {"h", "v"}:
        signed = home - away
        if side == "v":
            signed = -signed
        event_margin = signed
    team = row.team
    return {
        "elapsed": min(
            max(float(row.elapsed_sec), 0.0), float(_period_length(int(row.period)))
        ),
        "five": five if complete else None,
        "team": "" if team is None or pd.isna(team) else str(team),
        "action": _text(row.action),
        "margin": event_margin,
    }


def _blank_text(values: pd.Series) -> pd.Series:
    return values.astype("string").str.lower().str.strip().fillna("")


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().lower()


def _walk_period(rows, game_id, period, length, parsed, margin) -> float:
    # Cleaned rows are one team per event. A period can contain both teams.
    by_team: dict[str, list[dict]] = defaultdict(list)
    for row in parsed:
        if row["team"]:
            by_team[row["team"]].append(row)
    for team, team_rows in by_team.items():
        team_opening = next(
            (
                row["five"]
                for row in team_rows
                if row["five"] is not None and row["action"] != "substitution"
            ),
            None,
        )
        if team_opening is None:
            team_opening = next(
                (row["five"] for row in team_rows if row["five"] is not None), None
            )
        on = team_opening
        cursor = 0.0
        team_margin = margin
        for row in team_rows:
            elapsed = row["elapsed"]
            if elapsed > cursor and on is not None:
                rows.append(
                    _lineup_record(
                        game_id,
                        team,
                        period,
                        cursor,
                        elapsed,
                        on,
                        team_margin,
                        row["margin"],
                    )
                )
                cursor = elapsed
            if row["five"] is not None:
                on = row["five"]
            team_margin = row["margin"]
        if cursor < length and on is not None:
            rows.append(
                _lineup_record(
                    game_id, team, period, cursor, length, on, team_margin, team_margin
                )
            )
        margin = team_margin
    return margin


def _lineup_record(
    game_id, team, period, start, end, five, margin_start, margin_end
) -> dict:
    length = float(_period_length(period))
    padded = list(five[:5]) + [None] * (5 - len(five[:5]))
    row = {
        "game_id": game_id,
        "team": team,
        "period": int(period),
        "start_elapsed_sec": float(start),
        "end_elapsed_sec": float(end),
        "start_remaining_sec": length - float(start),
        "end_remaining_sec": length - float(end),
        "start_game_sec": _game_clock(period, start),
        "end_game_sec": _game_clock(period, end),
        "duration_min": (float(end) - float(start)) / 60.0,
        "margin_start": margin_start,
        "margin_end": margin_end,
    }
    for index, player in enumerate(padded, start=1):
        row[f"player_{index}"] = player
    return row


def build_player_game_features(
    box: pd.DataFrame,
    pbp: pd.DataFrame,
    *,
    lines: pd.DataFrame | None = None,
    team: str | None = None,
    season: str | None = None,
) -> tuple[pd.DataFrame, StintValidation]:
    """Stints, validation, and the feature table. Optional team-season filter.

    The filter limits the returned rows. Roster spells still use the full box
    so a player who has already changed teams is not marked out.
    """
    stints = build_stints(box, pbp)
    features = features_from_stints(box, stints, pbp, lines=lines)
    if team is not None:
        features = features[features["team"].eq(str(team).strip())]
    if season is not None:
        features = features[features["season"].eq(str(season).strip())]
    report = validate_stints(stints, box)
    return features.reset_index(drop=True), report


def run_team_season(
    box: pd.DataFrame,
    pbp: pd.DataFrame,
    team: str,
    season: str,
    *,
    lines: pd.DataFrame | None = None,
    n_players: int = 5,
) -> pd.DataFrame:
    """Build one team-season and print the stint check plus five-player snapshot."""
    features, report = build_player_game_features(
        box,
        pbp,
        lines=lines,
        team=team,
        season=season,
    )
    print(format_stint_validation(report))
    print(
        top_teammates_report(features, box, team, n_players=n_players).to_string(
            index=False
        )
    )
    return features


def top_teammates_report(
    features: pd.DataFrame,
    box: pd.DataFrame,
    team: str,
    n_players: int = 5,
) -> pd.DataFrame:
    """Top teammates on the latest game for the highest-minute players."""
    players = normalize_box(box)
    roster = players[players["team"].eq(str(team).strip())]
    leaders = (
        roster.groupby("player_id", sort=False)["minutes"].sum().nlargest(n_players)
    )
    rows = []
    for player_id in leaders.index:
        own = features[
            features["player_id"].eq(player_id) & features["team"].eq(str(team).strip())
        ]
        if own.empty:
            continue
        last = own.sort_values(["game_date", "game_id"], kind="mergesort").iloc[-1]
        for rank in range(1, TOP_TEAMMATES + 1):
            rows.append(
                {
                    "player_id": player_id,
                    "game_id": last["game_id"],
                    "game_date": last["game_date"],
                    "rank": rank,
                    "teammate_id": last[f"teammate_{rank}"],
                    "importance": last[f"importance_{rank}"],
                    "n_without": last[f"n_without_{rank}"],
                    "min_delta_shrunk": last[f"min_delta_shrunk_{rank}"],
                    "x_out": last[f"x_out_{rank}"],
                }
            )
    return pd.DataFrame(rows)


def roster_spells(box: pd.DataFrame) -> list[Spell]:
    """Team spells. The next team's first game closes the previous spell."""
    spells: list[Spell] = []
    ordered = box.sort_values(
        ["player_id", "season", "game_date", "game_id"],
        kind="mergesort",
    )
    for (player_id, season), group in ordered.groupby(
        ["player_id", "season"],
        sort=False,
    ):
        current_team = None
        start = None
        rows = list(group.itertuples(index=False))
        for position, row in enumerate(rows):
            key = (_as_timestamp(row.game_date), str(row.game_id))
            if current_team is None:
                current_team = row.team
                start = key
                continue
            if row.team == current_team:
                continue
            spells.append(Spell(str(player_id), str(season), current_team, start, key))
            current_team = row.team
            start = key
        if current_team is not None and start is not None:
            spells.append(Spell(str(player_id), str(season), current_team, start, None))
    return spells


def normalize_box(box: pd.DataFrame) -> pd.DataFrame:
    """Canonical player-game columns. Missing minutes become 0 (did not play)."""
    if box is None or box.empty:
        raise ValueError("box has no rows")
    frame = pd.DataFrame(
        {name: _column(box, aliases, name) for name, aliases in _BOX_ALIASES.items()}
    )
    missing = [
        name
        for name in ("game_id", "game_date", "team", "player_id", "minutes")
        if frame[name].isna().all()
    ]
    if missing:
        raise ValueError("box is missing " + ", ".join(missing))
    frame["game_id"] = frame["game_id"].map(_game_id)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    frame["team"] = frame["team"].map(
        lambda value: "" if pd.isna(value) else str(value).strip()
    )
    frame["player_id"] = frame["player_id"].map(_player_id)
    frame["minutes"] = pd.to_numeric(frame["minutes"], errors="coerce").fillna(0.0)
    frame["starter"] = _starter_flag(box)
    frame["is_home"] = _home_flag(box)
    frame["season"] = [
        str(value).strip()
        if pd.notna(value) and str(value).strip() not in {"", "nan", "<NA>"}
        else _season_from_date(date)
        for value, date in zip(frame["season"], frame["game_date"], strict=True)
    ]
    frame["spread"] = pd.to_numeric(frame["spread"], errors="coerce")
    if frame["player_id"].eq("").any() or frame["game_id"].eq("").any():
        raise ValueError("box has a blank game_id or player_id")
    if frame.duplicated(["game_id", "player_id"]).any():
        raise ValueError("duplicate player-game in box")
    return frame.reset_index(drop=True)


def normalize_pbp(pbp: pd.DataFrame | None) -> pd.DataFrame:
    """Canonical events. An empty frame is a game with no feed, not an error."""
    if pbp is None or pbp.empty:
        return pd.DataFrame(columns=list(_PBP_ALIASES))
    frame = pd.DataFrame(
        {name: _column(pbp, aliases, name) for name, aliases in _PBP_ALIASES.items()}
    )
    if frame["game_id"].isna().all() or frame["period"].isna().all():
        raise ValueError("play-by-play is missing game_id or period")
    frame["game_id"] = frame["game_id"].map(_game_id)
    frame["period"] = pd.to_numeric(frame["period"], errors="coerce")
    frame["team"] = frame["team"].map(
        lambda value: "" if pd.isna(value) else str(value).strip()
    )
    frame["player_id"] = frame["player_id"].map(_player_id)
    frame["player_in"] = frame["player_in"].map(_player_id)
    frame["player_out"] = frame["player_out"].map(_player_id)
    frame["order"] = pd.to_numeric(frame["order"], errors="coerce")
    frame["order"] = frame["order"].fillna(
        pd.Series(np.arange(len(frame)), index=frame.index)
    )
    frame["score_home"] = pd.to_numeric(frame["score_home"], errors="coerce")
    frame["score_away"] = pd.to_numeric(frame["score_away"], errors="coerce")
    frame["event_type"] = [
        _event_kind(kind, foul)
        for kind, foul in zip(frame["event_type"], frame["foul_type"], strict=True)
    ]
    elapsed = []
    for row in frame.itertuples(index=False):
        if pd.notna(row.elapsed_sec):
            elapsed.append(float(row.elapsed_sec))
            continue
        if pd.isna(row.period) or pd.isna(row.clock):
            elapsed.append(math.nan)
            continue
        elapsed.append(_elapsed_seconds(row.clock, int(row.period)))
    frame["elapsed_sec"] = elapsed
    frame = frame.dropna(subset=["period", "elapsed_sec"])
    frame["period"] = frame["period"].astype(int)
    return frame.sort_values(
        ["game_id", "period", "elapsed_sec", "order"],
        kind="mergesort",
    ).reset_index(drop=True)


def _prior_features(
    realized: pd.DataFrame,
    stints: pd.DataFrame,
    spells: list[Spell],
) -> pd.DataFrame:
    spell_index: dict[tuple[str, str], list[Spell]] = defaultdict(list)
    for spell in spells:
        spell_index[(spell.team, spell.season)].append(spell)
    pieces = []
    ordered = realized.sort_values(
        ["team", "season", "game_date", "game_id", "player_id"],
        kind="mergesort",
    )
    for (team, season), group in ordered.groupby(["team", "season"], sort=False):
        history: list[dict] = []
        day: list[tuple[str, pd.DataFrame]] = []
        current_date = None
        for (game_date, game_id), game in group.groupby(
            ["game_date", "game_id"],
            sort=False,
        ):
            # Batch the date before any of its games enter history.
            if current_date is not None and game_date != current_date and day:
                pieces.extend(
                    _score_day(day, history, spell_index[(team, season)], team, season)
                )
                history.extend(
                    _snapshot(
                        game_rows, stints, spell_index[(team, season)], team, season
                    )
                    for _, game_rows in day
                )
                day = []
            current_date = game_date
            day.append((str(game_id), game))
        if day:
            pieces.extend(
                _score_day(day, history, spell_index[(team, season)], team, season)
            )
    if not pieces:
        return pd.DataFrame(
            columns=[
                "game_id",
                "player_id",
                "game_date",
                "team",
                "season",
                *_UNIVARIATE,
            ]
        )
    return pd.DataFrame(pieces)


def _score_day(day, history, spells, team, season) -> list[dict]:
    rows = []
    for _, game in day:
        today = {
            _player_id(row.player_id): float(row.minutes)
            for row in game.itertuples(index=False)
        }
        game_key = (
            _as_timestamp(game.iloc[0]["game_date"]),
            str(game.iloc[0]["game_id"]),
        )
        for row in game.itertuples(index=False):
            rows.append(
                _score_player(row, history, today, spells, team, season, game_key)
            )
    return rows


def _score_player(row, history, today, spells, team, season, game_key) -> dict:
    player = _player_id(row.player_id)
    totals, pair_totals, team_minutes = _history_totals(history)
    ranked = _rank(player, totals, pair_totals, team_minutes)
    record = {
        "game_id": str(row.game_id),
        "player_id": player,
        "game_date": _as_timestamp(row.game_date),
        "team": team,
        "season": season,
    }
    record.update(_univariate(player, history))
    missing_minutes = 0.0
    missing_weight = 0.0
    any_prior = player in totals["box"]
    for slot in range(1, TOP_TEAMMATES + 1):
        if slot > len(ranked):
            record.update(_empty_slot(slot))
            continue
        mate = ranked[slot - 1]
        split = _split(player, mate["teammate"], history, spells, team, season)
        out_today = _out_today(mate["teammate"], today, spells, team, season, game_key)
        record[f"teammate_{slot}"] = mate["teammate"]
        record[f"coplay_min_{slot}"] = mate["coplay_min"]
        record[f"coplay_share_{slot}"] = mate["coplay_share"]
        record[f"minutes_share_{slot}"] = mate["minutes_share"]
        record[f"importance_{slot}"] = mate["importance"]
        record[f"n_without_{slot}"] = split["n_without"]
        record[f"x_out_{slot}"] = float(out_today)
        published = (
            split["n_without"] >= MIN_GAMES_WITHOUT and split["delta"] is not None
        )
        record[f"min_with_{slot}"] = split["min_with"] if published else math.nan
        record[f"min_without_{slot}"] = split["min_without"] if published else math.nan
        record[f"min_delta_{slot}"] = split["delta"] if published else math.nan
        record[f"min_delta_shrunk_{slot}"] = (
            shrink_delta(split["delta"], split["n_without"]) if published else math.nan
        )
        for quarter in _QUARTERS:
            record[f"q{quarter}_with_{slot}"] = (
                split["q_with"][quarter - 1] if published else math.nan
            )
            record[f"q{quarter}_without_{slot}"] = (
                split["q_without"][quarter - 1] if published else math.nan
            )
        if out_today:
            missing_weight += mate["coplay_share"]
            if math.isfinite(mate["played_mean"]):
                missing_minutes += mate["played_mean"]
    if any_prior:
        record["missing_minutes"] = missing_minutes
        record["missing_coplay_weight"] = missing_weight
    else:
        record["missing_minutes"] = math.nan
        record["missing_coplay_weight"] = math.nan
    return record


def _history_totals(history: list[dict]):
    totals: dict[str, float] = defaultdict(float)
    played_sum: dict[str, float] = defaultdict(float)
    played_n: dict[str, int] = defaultdict(int)
    pairs: dict[tuple[str, str], float] = defaultdict(float)
    team_minutes = 0.0
    for game in history:
        for player, minutes in game["box"].items():
            totals[player] += minutes
            team_minutes += minutes
            if minutes >= OUT_MINUTES:
                played_sum[player] += minutes
                played_n[player] += 1
        for pair, minutes in game["pairs"].items():
            pairs[pair] += minutes
            pairs[(pair[1], pair[0])] += minutes
    played_mean = {
        player: played_sum[player] / played_n[player]
        for player in played_n
        if played_n[player]
    }
    return {"box": totals, "played_mean": played_mean}, pairs, team_minutes


def _rank(player: str, totals: dict, pairs: dict, team_minutes: float) -> list[dict]:
    own = totals["box"].get(player, 0.0)
    if own <= 0 or team_minutes <= 0:
        return []
    ranked = []
    for (left, right), coplay in pairs.items():
        if left != player or right == player or coplay <= 0:
            continue
        mate_minutes = totals["box"].get(right, 0.0)
        coplay_share = coplay / own
        minutes_share = mate_minutes / team_minutes
        ranked.append(
            {
                "teammate": right,
                "coplay_min": coplay,
                "coplay_share": coplay_share,
                "minutes_share": minutes_share,
                "importance": coplay_share * minutes_share,
                "played_mean": totals["played_mean"].get(right, math.nan),
            }
        )
    ranked.sort(key=lambda item: (-item["importance"], item["teammate"]))
    return ranked[:TOP_TEAMMATES]


def _split(player, teammate, history, spells, team, season) -> dict:
    with_minutes = []
    without_minutes = []
    quarters_with = [[] for _ in _QUARTERS]
    quarters_without = [[] for _ in _QUARTERS]
    for game in history:
        if player not in game["box"]:
            continue
        if not _covers(spells, teammate, team, season, game["key"]):
            continue
        played = game["box"].get(teammate)
        out = _is_out(played)
        quarters = game["quarters"].get(player, (0.0, 0.0, 0.0, 0.0))
        target = without_minutes if out else with_minutes
        quarter_target = quarters_without if out else quarters_with
        target.append(game["box"][player])
        for index, value in enumerate(quarters):
            quarter_target[index].append(value)
    n_without = len(without_minutes)
    min_with = _mean(with_minutes)
    min_without = _mean(without_minutes)
    delta = None
    if math.isfinite(min_with) and math.isfinite(min_without):
        delta = min_without - min_with
    return {
        "n_without": n_without,
        "min_with": min_with,
        "min_without": min_without,
        "delta": delta,
        "q_with": [_mean(values) for values in quarters_with],
        "q_without": [_mean(values) for values in quarters_without],
    }


def _univariate(player: str, history: list[dict]) -> dict:
    quarters = [[] for _ in _QUARTERS]
    first_q1 = []
    first_q3 = []
    sub_h1 = []
    sub_h2 = []
    foul2 = []
    foul4 = []
    foul3 = []
    garbage = []
    lost = []
    close = []
    buckets = {name: [] for name in _SPREAD_BUCKETS}
    seen = False
    for game in history:
        if player not in game["box"]:
            continue
        seen = True
        values = game["quarters"].get(player, (0.0, 0.0, 0.0, 0.0))
        for index, value in enumerate(values):
            quarters[index].append(value)
        _append_finite(first_q1, game["first_q1"].get(player))
        _append_finite(first_q3, game["first_q3"].get(player))
        _append_finite(sub_h1, game["sub_h1"].get(player))
        _append_finite(sub_h2, game["sub_h2"].get(player))
        _append_finite(foul2, game["foul2"].get(player))
        _append_finite(foul4, game["foul4"].get(player))
        foul3.append(float(game["foul3"].get(player, 0.0)))
        garbage.append(float(game["garbage"].get(player, 0.0)))
        if game["garbage_window"] > 0:
            lost.append(
                game["garbage_window"] - float(game["garbage"].get(player, 0.0))
            )
        if game["is_close"] and player in game["close"]:
            close.append(float(game["close"][player]))
        bucket = game["bucket"]
        if bucket in buckets:
            buckets[bucket].append(game["box"][player])
    if not seen:
        return {
            name: math.nan
            for name in _UNIVARIATE
            if name not in {"missing_minutes", "missing_coplay_weight"}
        }
    record = {
        f"q{quarter}_min_avg": _mean(quarters[quarter - 1]) for quarter in _QUARTERS
    }
    record["first_stint_q1_avg"] = _mean(first_q1)
    record["first_stint_q3_avg"] = _mean(first_q3)
    record["first_subout_h1_avg"] = _mean(sub_h1)
    record["first_subout_h2_avg"] = _mean(sub_h2)
    record["foul2_min_lost_avg"] = _mean(foul2)
    record["foul4_min_lost_avg"] = _mean(foul4)
    record["foul3_by_half_share"] = _mean(foul3)
    record["garbage_min_avg"] = _mean(garbage)
    record["blowout_min_lost_avg"] = _mean(lost)
    record["close_finish_play_rate"] = _mean(close)
    for name in _SPREAD_BUCKETS:
        record[f"min_avg_spread_{name}"] = _mean(buckets[name])
    return record


def _snapshot(game, stints, spells, team, season) -> dict:
    game_id = str(game.iloc[0]["game_id"])
    key = (_as_timestamp(game.iloc[0]["game_date"]), game_id)
    box = {
        _player_id(row.player_id): float(row.minutes)
        for row in game.itertuples(index=False)
    }
    foul_map = {
        _player_id(player_id): tuple(fouls)
        for player_id, fouls in zip(game["player_id"], game["foul_list"], strict=True)
    }
    game_stints = (
        stints[stints["game_id"].eq(game_id) & stints["team"].eq(team)]
        if not stints.empty
        else stints
    )
    pairs: dict[tuple[str, str], float] = defaultdict(float)
    quarters = {player: [0.0, 0.0, 0.0, 0.0] for player in box}
    garbage = {player: 0.0 for player in box}
    close_seconds = {player: 0.0 for player in box}
    window_parts: list[tuple[float, float]] = []
    close_parts: list[tuple[float, float]] = []
    if not game_stints.empty:
        for row in game_stints.itertuples(index=False):
            players = _row_players(row)
            duration = _duration_min(row)
            if duration <= 0:
                continue
            for left, right in combinations(sorted(set(players)), 2):
                pairs[(left, right)] += duration
            period = int(row.period)
            start = float(row.start_elapsed_sec)
            end = float(row.end_elapsed_sec)
            margin = (
                abs(float(row.margin_start)) if pd.notna(row.margin_start) else math.nan
            )
            garbage_span = _overlap_span(start, end, _garbage_cut(margin))
            close_span = _overlap_span(start, end, _close_cut(period, margin))
            if garbage_span is not None:
                window_parts.append(garbage_span)
            if close_span is not None:
                close_parts.append(close_span)
            for player in players:
                if period in _QUARTERS and player in quarters:
                    quarters[player][period - 1] += duration
                if player in garbage and garbage_span is not None:
                    garbage[player] += (garbage_span[1] - garbage_span[0]) / 60.0
                if player in close_seconds and close_span is not None:
                    close_seconds[player] += close_span[1] - close_span[0]
    members = {
        spell.player_id
        for spell in spells
        if _covers_spell(spell, key) and spell.team == team and spell.season == season
    }
    return {
        "key": key,
        "box": box,
        "pairs": dict(pairs),
        "quarters": {player: tuple(values) for player, values in quarters.items()},
        "first_q1": {player: _first_stint(game_stints, player, 1) for player in box},
        "first_q3": {player: _first_stint(game_stints, player, 3) for player in box},
        "sub_h1": {player: _first_subout(game_stints, player, 1) for player in box},
        "sub_h2": {player: _first_subout(game_stints, player, 2) for player in box},
        "foul2": {
            player: _lost_after(game_stints, player, foul_map.get(player, ()), 2)
            for player in box
        },
        "foul4": {
            player: _lost_after(game_stints, player, foul_map.get(player, ()), 4)
            for player in box
        },
        "foul3": {
            player: 1.0
            if sum(period <= 2 for period, _elapsed in foul_map.get(player, ())) >= 3
            else 0.0
            for player in box
        },
        "garbage": garbage,
        "garbage_window": _merged_minutes(window_parts),
        "is_close": bool(close_parts),
        "close": {
            player: 1.0 if seconds > 0 else 0.0
            for player, seconds in close_seconds.items()
        },
        "bucket": spread_bucket(float(game.iloc[0]["spread"]))
        if pd.notna(game.iloc[0]["spread"])
        else None,
        "members": members,
    }


def _attach_realized(players: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Copy the box and hang per-game foul lists off it for the history pass."""
    fouls: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in events.itertuples(index=False):
        if row.event_type != "foul" or row.player_id == "":
            continue
        fouls[(str(row.game_id), row.player_id)].append(
            (int(row.period), float(row.elapsed_sec))
        )
    for key in fouls:
        fouls[key].sort()
    realized = players.copy()
    realized["foul_list"] = [
        tuple(fouls.get((game_id, player_id), ()))
        for game_id, player_id in zip(
            realized["game_id"], realized["player_id"], strict=True
        )
    ]
    return realized


def _lost_after(
    stints: pd.DataFrame, player: str, fouls: tuple, foul_number: int
) -> float:
    """Minutes off the floor after the Nth foul, through the end of that half."""
    if len(fouls) < foul_number:
        return math.nan
    period, elapsed = fouls[foul_number - 1]
    if foul_number == 2 and period > 2:
        return math.nan
    if foul_number == 4 and period not in (3, 4):
        return math.nan
    end_period = 2 if foul_number == 2 else 4
    return _off_minutes(
        stints,
        player,
        int(period),
        float(elapsed),
        end_period,
        float(_period_length(end_period)),
    )


def _off_minutes(
    stints, player, start_period, start_elapsed, end_period, end_elapsed
) -> float:
    off = 0.0
    for period in range(start_period, end_period + 1):
        window_start = start_elapsed if period == start_period else 0.0
        window_end = (
            end_elapsed if period == end_period else float(_period_length(period))
        )
        if window_end <= window_start:
            continue
        on_seconds = 0.0
        for start, end in _on_intervals(stints, player, period):
            lo = max(start, window_start)
            hi = min(end, window_end)
            if hi > lo:
                on_seconds += hi - lo
        off += (window_end - window_start) - on_seconds
    return off / 60.0


def _out_today(teammate, today, spells, team, season, game_key) -> bool:
    if not _covers(spells, teammate, team, season, game_key):
        return False
    return _is_out(today.get(teammate))


def _covers(spells, player, team, season, key) -> bool:
    return any(
        spell.player_id == player
        and spell.team == team
        and spell.season == season
        and _covers_spell(spell, key)
        for spell in spells
    )


def _covers_spell(spell: Spell, key: tuple) -> bool:
    if key < spell.start:
        return False
    return spell.end is None or key < spell.end


def _is_out(minutes) -> bool:
    if minutes is None or (isinstance(minutes, float) and math.isnan(minutes)):
        return True
    return float(minutes) < OUT_MINUTES


def _game_stints(game_box: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    game_id = str(game_box.iloc[0]["game_id"])
    teams = list(dict.fromkeys(game_box["team"].tolist()))
    starters = {
        team: game_box.loc[
            game_box["team"].eq(team) & game_box["starter"], "player_id"
        ].tolist()
        for team in teams
    }
    played = {
        team: game_box.loc[game_box["team"].eq(team)]
        .sort_values("minutes", ascending=False, kind="mergesort")["player_id"]
        .tolist()
        for team in teams
    }
    home_teams = game_box.loc[game_box["is_home"], "team"].drop_duplicates().tolist()
    home = home_teams[0] if len(home_teams) == 1 else None
    max_period = int(events["period"].max()) if not events.empty else 1
    lineups = {team: [] for team in teams}
    previous = {team: [] for team in teams}
    margin = 0.0
    slices = []
    for period in range(1, max_period + 1):
        period_events = (
            events[events["period"].eq(period)] if not events.empty else events
        )
        subs, acts = _period_evidence(period_events, teams)
        for team in teams:
            lineups[team] = _opening(
                period,
                subs[team],
                acts[team],
                starters[team],
                previous[team],
                played[team],
            )
        cursor = 0.0
        length = float(_period_length(period))
        grouped = _group_times(period_events, length)
        for elapsed, group in grouped:
            new_margin = _margin_after(group, margin)
            if elapsed > cursor:
                slices.extend(
                    _slice(
                        game_id,
                        period,
                        cursor,
                        elapsed,
                        lineups,
                        margin,
                        new_margin,
                        home,
                    )
                )
                cursor = elapsed
            margin = new_margin
            _apply_subs(lineups, group)
        if cursor < length:
            slices.extend(
                _slice(game_id, period, cursor, length, lineups, margin, margin, home)
            )
        for team in teams:
            previous[team] = list(lineups[team])
    if not slices:
        return _empty_stints()
    return _collapse(pd.DataFrame(slices))


def _opening(period, subs, acts, starters, previous, played) -> list[str]:
    if period == 1 and len(starters) == 5:
        return list(starters)
    first_in: dict[str, tuple] = {}
    for elapsed, order, incoming, _outgoing in subs:
        first_in.setdefault(incoming, (elapsed, order))
    eliminated: set[str] = set()
    confirmed: list[str] = []

    def add(player: str) -> None:
        if player and player not in confirmed:
            confirmed.append(player)

    for elapsed, order, incoming, outgoing in subs:
        earlier = any(
            player == incoming and (act_elapsed, act_order) < (elapsed, order)
            for act_elapsed, act_order, player in acts
        ) or any(
            out == incoming and (sub_elapsed, sub_order) < (elapsed, order)
            for sub_elapsed, sub_order, _inn, out in subs
        )
        if not earlier:
            eliminated.add(incoming)
        out_in = first_in.get(outgoing)
        if out_in is None or (elapsed, order) < out_in:
            add(outgoing)
    for elapsed, order, player in acts:
        arrived = first_in.get(player)
        if arrived is None or (elapsed, order) < arrived:
            add(player)
            eliminated.discard(player)
    five: list[str] = []
    pools = [confirmed]
    if previous:
        pools.append(previous)
    if period == 1:
        pools.append(starters)
    pools.append(played)
    for pool in pools:
        for player in pool:
            if not player or player in eliminated or player in five:
                continue
            five.append(player)
            if len(five) == 5:
                return five
    return five


def _period_evidence(events: pd.DataFrame, teams: list[str]):
    subs = {team: [] for team in teams}
    acts = {team: [] for team in teams}
    if events.empty:
        return subs, acts
    for row in events.itertuples(index=False):
        team = row.team
        if team not in subs:
            continue
        if row.event_type == "sub" and row.player_in and row.player_out:
            subs[team].append(
                (
                    float(row.elapsed_sec),
                    float(row.order),
                    row.player_in,
                    row.player_out,
                )
            )
        elif row.event_type in {"foul", "other"} and row.player_id:
            acts[team].append((float(row.elapsed_sec), float(row.order), row.player_id))
    return subs, acts


def _group_times(events: pd.DataFrame, length: float):
    if events.empty:
        return []
    usable = events[events["elapsed_sec"].le(length)]
    groups = []
    for elapsed, group in usable.groupby("elapsed_sec", sort=True):
        groups.append((float(elapsed), group.sort_values("order", kind="mergesort")))
    return groups


def _margin_after(group: pd.DataFrame, margin: float) -> float:
    scored = group.dropna(subset=["score_home", "score_away"])
    if scored.empty:
        return margin
    last = scored.iloc[-1]
    return float(last["score_home"]) - float(last["score_away"])


def _apply_subs(lineups: dict[str, list[str]], group: pd.DataFrame) -> None:
    for row in group.itertuples(index=False):
        if row.event_type != "sub" or row.team not in lineups:
            continue
        five = lineups[row.team]
        # A sub that does not match the five is left in place. The stint
        # check then reports the minute gap instead of dropping the game.
        if row.player_out not in five or row.player_in in five or row.player_in == "":
            continue
        lineups[row.team] = [
            row.player_in if player == row.player_out else player for player in five
        ]


def _slice(
    game_id, period, start, end, lineups, margin_start, margin_end, home
) -> list[dict]:
    if end <= start:
        return []
    rows = []
    length = _period_length(period)
    for team, five in lineups.items():
        unique = [player for player in five if player]
        if len(unique) != len(set(unique)) or not unique:
            continue
        padded = list(unique[:5]) + [None] * (5 - len(unique[:5]))
        start_margin, end_margin = _team_margins(margin_start, margin_end, team, home)
        row = {
            "game_id": game_id,
            "team": team,
            "period": int(period),
            "start_elapsed_sec": float(start),
            "end_elapsed_sec": float(end),
            "start_remaining_sec": length - float(start),
            "end_remaining_sec": length - float(end),
            "start_game_sec": _game_clock(period, start),
            "end_game_sec": _game_clock(period, end),
            "duration_min": (float(end) - float(start)) / 60.0,
            "margin_start": start_margin,
            "margin_end": end_margin,
        }
        for index, player in enumerate(padded, start=1):
            row[f"player_{index}"] = player
        rows.append(row)
    return rows


def _collapse(slices: pd.DataFrame) -> pd.DataFrame:
    """Join adjacent slices that keep the same five and the same start margin."""
    if slices.empty:
        return slices
    kept = []
    current = None
    ordered = slices.sort_values(
        ["team", "period", "start_elapsed_sec"],
        kind="mergesort",
    )
    for row in ordered.to_dict(orient="records"):
        five = tuple(row[f"player_{index}"] for index in range(1, 6))
        if (
            current is not None
            and current["team"] == row["team"]
            and current["period"] == row["period"]
            and current["_five"] == five
            and abs(current["end_elapsed_sec"] - row["start_elapsed_sec"]) < 1e-6
            and current["margin_start"] == row["margin_start"]
        ):
            current["end_elapsed_sec"] = row["end_elapsed_sec"]
            current["end_remaining_sec"] = row["end_remaining_sec"]
            current["end_game_sec"] = row["end_game_sec"]
            current["margin_end"] = row["margin_end"]
            current["duration_min"] = (
                current["end_elapsed_sec"] - current["start_elapsed_sec"]
            ) / 60.0
            continue
        if current is not None:
            current.pop("_five", None)
            kept.append(current)
        row["_five"] = five
        current = row
    if current is not None:
        current.pop("_five", None)
        kept.append(current)
    return pd.DataFrame(kept)


def _prepare_stints(stints: pd.DataFrame) -> pd.DataFrame:
    if stints is None or stints.empty:
        return _empty_stints()
    frame = stints.copy()
    frame["game_id"] = frame["game_id"].map(_game_id)
    frame["team"] = frame["team"].map(lambda value: str(value).strip())
    for index in range(1, 6):
        column = f"player_{index}"
        if column not in frame:
            frame[column] = None
        frame[column] = frame[column].map(
            lambda value: None if _player_id(value) == "" else _player_id(value)
        )
    frame["period"] = pd.to_numeric(frame["period"], errors="coerce").astype(int)
    frame["start_elapsed_sec"] = pd.to_numeric(
        frame["start_elapsed_sec"], errors="coerce"
    )
    frame["end_elapsed_sec"] = pd.to_numeric(frame["end_elapsed_sec"], errors="coerce")
    frame["margin_start"] = pd.to_numeric(frame["margin_start"], errors="coerce")
    frame["margin_end"] = pd.to_numeric(frame["margin_end"], errors="coerce")
    frame["duration_min"] = [
        _duration_min(row) for row in frame.itertuples(index=False)
    ]
    return frame


def _stint_minutes(stints: pd.DataFrame) -> pd.DataFrame:
    prepared = (
        _prepare_stints(stints)
        if not isinstance(stints, pd.DataFrame)
        or "duration_min" not in getattr(stints, "columns", [])
        else stints
    )
    if prepared is None or prepared.empty:
        return pd.DataFrame(columns=["game_id", "player_id", "stint_min"])
    rows = []
    source = prepared if "player_1" in prepared.columns else _prepare_stints(prepared)
    for row in source.itertuples(index=False):
        duration = _duration_min(row)
        for player in _row_players(row):
            rows.append(
                {
                    "game_id": _game_id(row.game_id),
                    "player_id": player,
                    "stint_min": duration,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["game_id", "player_id", "stint_min"])
    return (
        pd.DataFrame(rows)
        .groupby(["game_id", "player_id"], as_index=False)["stint_min"]
        .sum()
    )


def _first_stint(stints: pd.DataFrame, player: str, period: int) -> float:
    intervals = _on_intervals(stints, player, period)
    if not intervals:
        return math.nan
    start, end = intervals[0]
    return (end - start) / 60.0


def _first_subout(stints: pd.DataFrame, player: str, half: int) -> float:
    periods = (1, 2) if half == 1 else (3, 4)
    origin = 1 if half == 1 else 3
    if stints.empty:
        return math.nan
    rows = stints[stints["period"].isin(periods)].sort_values(
        ["period", "start_elapsed_sec"],
        kind="mergesort",
    )
    was_on = False
    for row in rows.itertuples(index=False):
        on = player in _row_players(row)
        if was_on and not on:
            elapsed = (int(row.period) - origin) * REGULATION_SEC + float(
                row.start_elapsed_sec
            )
            return elapsed / 60.0
        was_on = on
    return math.nan


def _on_intervals(stints: pd.DataFrame, player: str, period: int) -> list[list[float]]:
    if stints.empty:
        return []
    rows = stints[stints["period"].eq(period)].sort_values(
        "start_elapsed_sec", kind="mergesort"
    )
    intervals: list[list[float]] = []
    for row in rows.itertuples(index=False):
        if player not in _row_players(row):
            continue
        start = float(row.start_elapsed_sec)
        end = float(row.end_elapsed_sec)
        if intervals and abs(intervals[-1][1] - start) < 1e-6:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    return intervals


def _garbage_cut(margin_abs: float) -> tuple[float, float] | None:
    if not math.isfinite(margin_abs):
        return None
    if margin_abs >= GARBAGE_WIDE_MARGIN:
        return (REGULATION_SEC - GARBAGE_WIDE_REMAINING_SEC, float(REGULATION_SEC))
    if margin_abs >= GARBAGE_MARGIN:
        return (REGULATION_SEC - GARBAGE_LATE_REMAINING_SEC, float(REGULATION_SEC))
    return None


def _close_cut(period: int, margin_abs: float) -> tuple[float, float] | None:
    if period != 4 or not math.isfinite(margin_abs) or margin_abs > CLOSE_MARGIN:
        return None
    return (CLOSE_ELAPSED_SEC, float(REGULATION_SEC))


def _overlap_span(start: float, end: float, cut: tuple[float, float] | None):
    if cut is None:
        return None
    lo = max(start, cut[0])
    hi = min(end, cut[1])
    if hi <= lo:
        return None
    return (lo, hi)


def _merged_minutes(parts: list[tuple[float, float]]) -> float:
    if not parts:
        return 0.0
    ordered = sorted(parts)
    total = 0.0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
            continue
        total += current_end - current_start
        current_start, current_end = start, end
    total += current_end - current_start
    return total / 60.0


def _empty_slot(slot: int) -> dict:
    record = {
        f"teammate_{slot}": np.nan,
        f"coplay_min_{slot}": math.nan,
        f"coplay_share_{slot}": math.nan,
        f"minutes_share_{slot}": math.nan,
        f"importance_{slot}": math.nan,
        f"min_with_{slot}": math.nan,
        f"min_without_{slot}": math.nan,
        f"min_delta_{slot}": math.nan,
        f"n_without_{slot}": math.nan,
        f"min_delta_shrunk_{slot}": math.nan,
        f"x_out_{slot}": math.nan,
    }
    for quarter in _QUARTERS:
        record[f"q{quarter}_with_{slot}"] = math.nan
        record[f"q{quarter}_without_{slot}"] = math.nan
    return record


def _apply_lines(box: pd.DataFrame, lines: pd.DataFrame | None) -> pd.DataFrame:
    if lines is None or lines.empty:
        return box
    extra = lines.copy()
    game_col = _first_present(extra, ("game_id", "gameId"))
    team_col = _first_present(extra, ("team", "team_abbreviation"))
    spread_col = _first_present(extra, ("spread", "player_team_spread", "team_spread"))
    if game_col is None or team_col is None or spread_col is None:
        raise ValueError("lines need game_id, team, and spread")
    slim = pd.DataFrame(
        {
            "game_id": extra[game_col].map(_game_id),
            "team": extra[team_col].map(lambda value: str(value).strip()),
            "spread": pd.to_numeric(extra[spread_col], errors="coerce"),
        }
    )
    base = box.drop(columns=["spread"])
    return base.merge(slim, on=["game_id", "team"], how="left")


def _column(frame: pd.DataFrame, aliases: tuple[str, ...], name: str) -> pd.Series:
    for alias in aliases:
        if alias in frame.columns:
            return frame[alias]
    return pd.Series(np.nan, index=frame.index)


def _starter_flag(frame: pd.DataFrame) -> pd.Series:
    for name in ("starter", "is_starter"):
        if name in frame.columns:
            return frame[name].fillna(False).astype(bool)
    if "starting" in frame.columns:
        numeric = pd.to_numeric(frame["starting"], errors="coerce")
        return numeric.fillna(0).astype(int).eq(1)
    if "start_position" in frame.columns:
        return frame["start_position"].fillna("").astype(str).str.strip().ne("")
    raise ValueError("box is missing a starter flag")


def _home_flag(frame: pd.DataFrame) -> pd.Series:
    if "is_home" in frame.columns:
        values = frame["is_home"]
        if values.dtype == object:
            return (
                values.astype(str).str.lower().isin(["1", "true", "h", "home", "yes"])
            )
        return values.fillna(False).astype(bool)
    if "location" in frame.columns:
        return frame["location"].astype(str).str.lower().isin(["h", "home"])
    return pd.Series(False, index=frame.index)


def _event_kind(kind, foul_type) -> str:
    text = "" if pd.isna(kind) else str(kind).strip().lower()
    if text in {"sub", "substitution"}:
        return "sub"
    if "foul" in text:
        foul = "" if pd.isna(foul_type) else str(foul_type).strip().lower()
        if any(token in foul for token in _OFF_FLOOR_FOUL):
            return "ignore"
        return "foul"
    return "other"


def _elapsed_seconds(clock, period: int) -> float:
    remaining = _remaining_seconds(clock)
    length = _period_length(period)
    elapsed = length - remaining
    if elapsed < -1e-6 or elapsed > length + 1e-6:
        raise ValueError(f"clock {clock!r} is outside period {period}")
    return min(max(elapsed, 0.0), float(length))


def _remaining_seconds(clock) -> float:
    if isinstance(clock, (int, float)) and not isinstance(clock, bool):
        if not math.isfinite(float(clock)):
            raise ValueError("clock is not finite")
        return float(clock)
    text = str(clock).strip()
    matched = _CLOCK_PT.fullmatch(text)
    if matched:
        return int(matched.group(1) or 0) * 60 + float(matched.group(2))
    matched = _CLOCK_COLON.fullmatch(text)
    if matched:
        return int(matched.group(1)) * 60 + float(matched.group(2))
    try:
        return float(text)
    except ValueError as error:
        raise ValueError(f"clock {clock!r} is not a period time") from error


def _period_length(period: int) -> int:
    return REGULATION_SEC if int(period) <= 4 else OVERTIME_SEC


def _game_clock(period: int, elapsed: float) -> float:
    if int(period) <= 4:
        return (int(period) - 1) * REGULATION_SEC + float(elapsed)
    return 4 * REGULATION_SEC + (int(period) - 5) * OVERTIME_SEC + float(elapsed)


def _team_margins(start: float, end: float, team: str, home: str | None):
    if home is None or not math.isfinite(start) or not math.isfinite(end):
        return (math.nan, math.nan)
    sign = 1.0 if team == home else -1.0
    return (sign * start, sign * end)


def _season_from_date(value) -> str:
    stamp = _as_timestamp(value)
    start = stamp.year if stamp.month >= 10 else stamp.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _player_id(value) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if text in {"", "nan", "<NA>", "None"}:
        return ""
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def _game_id(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _as_timestamp(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(None)
    return stamp


def _row_players(row) -> list[str]:
    players = []
    for index in range(1, 6):
        player = _player_id(getattr(row, f"player_{index}", None))
        if player:
            players.append(player)
    return players


def _duration_min(row) -> float:
    start = getattr(row, "start_elapsed_sec", math.nan)
    end = getattr(row, "end_elapsed_sec", math.nan)
    if pd.notna(start) and pd.notna(end):
        return (float(end) - float(start)) / 60.0
    duration = getattr(row, "duration_min", math.nan)
    return float(duration) if pd.notna(duration) else 0.0


def _mean(values: list[float]) -> float:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not finite:
        return math.nan
    return float(sum(finite) / len(finite))


def _append_finite(bucket: list[float], value) -> None:
    if value is None:
        return
    try:
        number = float(value)
    except (TypeError, ValueError):
        return
    if math.isfinite(number):
        bucket.append(number)


def _first_present(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in frame.columns:
            return name
    return None


def _empty_stints() -> pd.DataFrame:
    columns = [
        "game_id",
        "team",
        "period",
        "start_elapsed_sec",
        "end_elapsed_sec",
        "start_remaining_sec",
        "end_remaining_sec",
        "start_game_sec",
        "end_game_sec",
        "duration_min",
        "margin_start",
        "margin_end",
        *(f"player_{index}" for index in range(1, 6)),
    ]
    return pd.DataFrame(columns=columns)
