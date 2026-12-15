"""Prior-game role features from cleaned play-by-play lineups.

Role columns use exponential means over the player's previous 10 appearances
with a half-life of 5. Quarter minutes also use rolling sample standard
deviations over the previous 10 appearances. The predicted game is left out.

Garbage time matches the rotation model: fourth quarter only, a margin of
20, or a margin of 15 inside the last five minutes. Overtime is never
garbage. Closer rate is the player's share of the last five minutes of the
fourth quarter while the margin is 5 or less. A game with no such window
leaves the rate missing.

Cleaned play-by-play on disk covers 2021-22 through 2026-27.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

REGULATION_CS = 72_000
OVERTIME_CS = 30_000
LATE_CS = 42_000
GARBAGE_MARGIN = 20
GARBAGE_LATE_MARGIN = 15
CLUTCH_MARGIN = 5
EWM_WINDOW = 10
EWM_HALFLIFE = 5

RAW_COLUMNS = (
    "competitive_min",
    "garbage_min",
    "q1_min",
    "q2_min",
    "q3_min",
    "q4_min",
    "stint_len_mean",
    "stint_count",
    "closer_rate",
)
QUARTER_STD_FEATURES = tuple(
    f"q{quarter}_min_std_l10" for quarter in range(1, 5)
)
PBP_ROLE_FEATURES = (
    *(f"{column}_ewm_l10_hl5" for column in RAW_COLUMNS),
    *QUARTER_STD_FEATURES,
)
QUARTER_COLUMNS = {
    1: "q1_min",
    2: "q2_min",
    3: "q3_min",
    4: "q4_min",
}
_LINEUP = tuple(f"player_{index}" for index in range(1, 6))
_EVENT_COLUMNS = (
    "gameId",
    "actionId",
    "period",
    "clock",
    "location",
    "scoreHome",
    "scoreAway",
    *_LINEUP,
)
_CLEANED = {
    "2021-22": "s22_pbp_cleaned.parquet",
    "2022-23": "s23_pbp_cleaned.parquet",
    "2023-24": "s24_pbp_cleaned.parquet",
    "2024-25": "s25_pbp_cleaned.parquet",
    "2025-26": "s26_pbp_cleaned.parquet",
    "2026-27": "s27_pbp_cleaned.parquet",
}
_ALPHA = 1 - math.exp(-math.log(2) / EWM_HALFLIFE)


def elapsed_cs(clock: pd.Series, period: pd.Series) -> pd.Series:
    """Elapsed centiseconds from a countdown clock.

    ``12:00`` and the older ``PT<MM>M<SS.hh>S`` form both count down from the
    period start.
    """
    text = clock.astype("string").str.strip()
    period_time = text.str.extract(r"^PT(\d+)M(\d+)(?:\.(\d{1,2}))?S$")
    countdown = text.str.extract(r"^(\d+):(\d{1,2})(?:\.(\d))?$")
    minutes = pd.to_numeric(period_time[0], errors="coerce").fillna(
        pd.to_numeric(countdown[0], errors="coerce")
    )
    seconds = pd.to_numeric(period_time[1], errors="coerce").fillna(
        pd.to_numeric(countdown[1], errors="coerce")
    )
    period_hundredths = pd.to_numeric(period_time[2].str.ljust(2, "0"), errors="coerce")
    countdown_hundredths = pd.to_numeric(countdown[2], errors="coerce") * 10
    hundredths = period_hundredths.fillna(countdown_hundredths).fillna(0)
    remaining = minutes * 6_000 + seconds * 100 + hundredths
    length = np.where(
        pd.to_numeric(period, errors="coerce").to_numpy() <= 4,
        REGULATION_CS,
        OVERTIME_CS,
    )
    elapsed = length - remaining.to_numpy()
    valid = (elapsed >= 0) & (elapsed <= length)
    return pd.Series(elapsed, index=clock.index).where(valid)


def player_game_role(events: pd.DataFrame) -> pd.DataFrame:
    """On-court role minutes for each named player in each game."""
    missing = [column for column in _EVENT_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError("play-by-play is missing " + ", ".join(missing))
    if events.empty:
        return _empty_role()

    columns = list(_EVENT_COLUMNS)
    if "actionType" in events.columns:
        columns.append("actionType")
    prepared = events.loc[:, columns].copy()
    prepared["elapsed_cs"] = elapsed_cs(prepared["clock"], prepared["period"])
    prepared = prepared.dropna(subset=["elapsed_cs", "period"])
    if prepared.empty:
        return _empty_role()
    prepared["elapsed_cs"] = prepared["elapsed_cs"].round().astype(int)
    prepared["margin"] = pd.to_numeric(
        prepared["scoreHome"], errors="coerce"
    ) - pd.to_numeric(prepared["scoreAway"], errors="coerce")
    prepared["game_id"] = prepared["gameId"].map(_game_id)

    frames = [
        _one_game(game_id, game)
        for game_id, game in prepared.groupby("game_id", sort=False)
    ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return _empty_role()
    return pd.concat(frames, ignore_index=True)


def load_role_observations(root: Path) -> pd.DataFrame:
    """Role minutes from the cleaned play-by-play files under ``root``."""
    folder = Path(root) / "data" / "PlayByPlay" / "cleaned"
    frames = []
    found = []
    skipped = []
    for season, name in _CLEANED.items():
        path = folder / name
        if not path.exists():
            skipped.append(season)
            continue
        events = pd.read_parquet(
            path,
            columns=[*list(_EVENT_COLUMNS), "actionType"],
        )
        frames.append(player_game_role(events))
        found.append(season)
    if not frames:
        raise FileNotFoundError(f"no cleaned play-by-play in {folder}")
    print(f"PBP seasons read: {', '.join(found)}")
    if skipped:
        print(f"PBP seasons missing: {', '.join(skipped)}")
    print("No cleaned play-by-play before 2021-22.")
    return pd.concat(frames, ignore_index=True)


def attach_player_ids(
    role: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Keep lineup rows whose name matches one gamelog player in that game."""
    keys = players.loc[:, ["game_id", "player_id", "player_name"]].copy()
    keys["game_id"] = keys["game_id"].map(_game_id)
    keys["player_name"] = keys["player_name"].astype("string").str.strip()
    keys = keys.dropna(subset=["player_name", "player_id"])
    keys = keys.drop_duplicates(["game_id", "player_name", "player_id"])
    if keys.duplicated(["game_id", "player_name"]).any():
        raise ValueError("duplicate player_name in a game")
    named = role.copy()
    named["game_id"] = named["game_id"].map(_game_id)
    named["player_name"] = named["player_name"].astype("string").str.strip()
    merged = named.merge(
        keys,
        on=["game_id", "player_name"],
        how="left",
    )
    return merged.dropna(subset=["player_id"])


def add_pbp_role_features(
    frame: pd.DataFrame,
    observations: pd.DataFrame,
) -> pd.DataFrame:
    """Add prior-only rolling role features from the last 10 appearances.

    ``observations`` are completed games. The row being predicted does
    not enter its own feature.
    """
    required = {"player_id", "game_id", "game_date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"frame is missing {sorted(missing)}")
    result = frame.copy()
    result["game_id"] = result["game_id"].map(_game_id)
    observed = observations.copy()
    observed["game_id"] = observed["game_id"].map(_game_id)
    if observed.duplicated(["game_id", "player_id"]).any():
        raise ValueError("duplicate player-game in PBP role observations")
    keep = ["game_id", "player_id", *RAW_COLUMNS]
    merged = result.merge(
        observed.loc[:, keep],
        on=["game_id", "player_id"],
        how="left",
    )
    merged["_row"] = np.arange(len(merged))
    ordered = merged.sort_values(
        ["player_id", "game_date", "game_id"],
        kind="mergesort",
    )
    for column in RAW_COLUMNS:
        ordered[f"{column}_ewm_l10_hl5"] = _prior_window_ewm(ordered, column)
    for quarter, column in QUARTER_COLUMNS.items():
        ordered[f"q{quarter}_min_std_l10"] = _prior_window_std(ordered, column)
    ordered = ordered.set_index("_row").sort_index()
    for feature in PBP_ROLE_FEATURES:
        result[feature] = ordered[feature].to_numpy()
    return result


def _prior_window_ewm(frame: pd.DataFrame, column: str) -> pd.Series:
    shifted = frame.groupby("player_id", sort=False)[column].shift(1)
    return shifted.groupby(frame["player_id"], sort=False).transform(_window_ewm)


def _prior_window_std(frame: pd.DataFrame, column: str) -> pd.Series:
    shifted = frame.groupby("player_id", sort=False)[column].shift(1)
    return (
        shifted.groupby(frame["player_id"], sort=False)
        .rolling(EWM_WINDOW, min_periods=2)
        .std(ddof=1)
        .reset_index(level=0, drop=True)
        .sort_index()
    )


def _window_ewm(series: pd.Series) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    window = EWM_WINDOW
    for index in range(len(values)):
        start = 0 if index + 1 <= window else index + 1 - window
        state = None
        for value in values[start : index + 1]:
            if not math.isfinite(value):
                continue
            if state is None:
                state = value
            else:
                state = (1 - _ALPHA) * state + _ALPHA * value
        if state is not None:
            out[index] = state
    return out


def _one_game(game_id: str, game: pd.DataFrame) -> pd.DataFrame:
    ordered = game.sort_values(
        ["period", "elapsed_cs", "actionId"],
        kind="mergesort",
    )
    margin = 0
    segments: list[tuple] = []
    for period, block in ordered.groupby("period", sort=True):
        period = int(period)
        length = REGULATION_CS if period <= 4 else OVERTIME_CS
        home = None
        away = None
        cursor = 0
        first_home = None
        first_away = None
        for row in block.itertuples(index=False):
            elapsed = int(min(max(int(row.elapsed_cs), 0), length))
            if elapsed > cursor:
                segments.append((period, cursor, elapsed, home, away, margin))
                cursor = elapsed
            before_home, before_away = home, away
            home, away, margin = _apply(row, home, away, margin)
            action = getattr(row, "actionType", "")
            is_sub = str(action).lower() == "substitution"
            if (
                before_home is None
                and home is not None
                and not is_sub
                and first_home is None
            ):
                first_home = (elapsed, home)
            if (
                before_away is None
                and away is not None
                and not is_sub
                and first_away is None
            ):
                first_away = (elapsed, away)
        if cursor < length:
            segments.append((period, cursor, length, home, away, margin))
        segments = _backfill_opening(
            segments,
            period,
            first_home,
            first_away,
        )
    pieces = [piece for segment in segments for piece in _split_late(segment)]
    return _credit(game_id, pieces)


def _apply(row, home, away, margin):
    if pd.notna(row.margin):
        margin = int(row.margin)
    five = _five(row)
    location = "" if pd.isna(row.location) else str(row.location).strip()
    if five is not None and location == "h":
        home = five
    elif five is not None and location == "v":
        away = five
    return home, away, margin


def _five(row) -> tuple[str, ...] | None:
    names = []
    for column in _LINEUP:
        value = getattr(row, column)
        if pd.isna(value):
            return None
        text = str(value).strip()
        if text == "" or text == "<NA>":
            return None
        names.append(text)
    return tuple(names)


def _backfill_opening(segments, period, first_home, first_away):
    """The lineup on the first non-sub was already on the floor at 0:00."""
    patched = []
    for segment in segments:
        seg_period, start, end, home, away, margin = segment
        if seg_period == period:
            if home is None and first_home is not None and end <= first_home[0]:
                home = first_home[1]
            if away is None and first_away is not None and end <= first_away[0]:
                away = first_away[1]
        patched.append((seg_period, start, end, home, away, margin))
    return patched


def _split_late(segment: tuple) -> list[tuple]:
    period, start, end, home, away, margin = segment
    if period != 4 or end <= LATE_CS or start >= LATE_CS:
        return [segment]
    return [
        (period, start, LATE_CS, home, away, margin),
        (period, LATE_CS, end, home, away, margin),
    ]


def _credit(game_id: str, pieces: list[tuple]) -> pd.DataFrame:
    seconds: dict[str, dict[str, float]] = {}
    open_stint: dict[str, tuple[int, int, int]] = {}
    closed: dict[str, list[int]] = {}
    clutch_game = 0

    def bucket(name: str) -> dict[str, float]:
        found = seconds.get(name)
        if found is None:
            found = {column: 0.0 for column in RAW_COLUMNS}
            seconds[name] = found
        return found

    def close(name: str) -> None:
        current = open_stint.pop(name, None)
        if current is not None:
            closed.setdefault(name, []).append(current[2])

    for period, start, end, home, away, margin in pieces:
        duration = end - start
        if duration <= 0:
            continue
        garbage = _garbage(period, start, margin)
        clutch = _clutch(period, start, margin)
        if clutch:
            clutch_game += duration
        on_court = (*(home or ()), *(away or ()))
        present = set(on_court)
        for name in list(open_stint):
            if name not in present:
                close(name)
        for name in on_court:
            row = bucket(name)
            if garbage:
                row["garbage_min"] += duration
            else:
                row["competitive_min"] += duration
            quarter = QUARTER_COLUMNS.get(period)
            if quarter is not None:
                row[quarter] += duration
            if clutch:
                row["closer_rate"] += duration
            current = open_stint.get(name)
            if current is not None and current[0] == period and current[1] == start:
                open_stint[name] = (period, end, current[2] + duration)
            else:
                if current is not None:
                    close(name)
                open_stint[name] = (period, end, duration)
    for name in list(open_stint):
        close(name)

    rows = []
    for name, row in seconds.items():
        lengths = closed.get(name, [])
        record = {"game_id": game_id, "player_name": name}
        for column in RAW_COLUMNS:
            record[column] = row[column] / 6_000
        if lengths:
            record["stint_len_mean"] = float(np.mean(lengths) / 6_000)
            record["stint_count"] = float(len(lengths))
        else:
            record["stint_len_mean"] = np.nan
            record["stint_count"] = 0.0
        if clutch_game > 0:
            record["closer_rate"] = row["closer_rate"] / clutch_game
        else:
            record["closer_rate"] = np.nan
        rows.append(record)
    if not rows:
        return _empty_role()
    return pd.DataFrame(rows)


def _garbage(period: int, start: int, margin: int) -> bool:
    if period != 4:
        return False
    gap = abs(int(margin))
    if gap >= GARBAGE_MARGIN:
        return True
    return start >= LATE_CS and gap >= GARBAGE_LATE_MARGIN


def _clutch(period: int, start: int, margin: int) -> bool:
    return period == 4 and start >= LATE_CS and abs(int(margin)) <= CLUTCH_MARGIN


def _empty_role() -> pd.DataFrame:
    return pd.DataFrame(columns=["game_id", "player_name", *RAW_COLUMNS])


def _game_id(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()
