"""Load cleaned play-by-play and box-score player games for Layer 3.

Times are integer centiseconds so that period and team totals are exact. The
cleaned PBP clock is ``PT<MM>M<SS.hh>S`` and counts down inside each period;
chronological order is ``actionId`` (``actionNumber`` is assigned at entry and
runs backward on late-inserted events).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPO_ROOT, L3Config, period_length_cs

LINEUP_OWN: tuple[str, ...] = tuple(f"player_{number}" for number in range(1, 6))
LINEUP_OPP: tuple[str, ...] = tuple(f"opp_player_{number}" for number in range(1, 6))
PBP_COLUMNS: tuple[str, ...] = (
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
    *LINEUP_OWN,
    *LINEUP_OPP,
)
BOX_SOURCE_COLUMNS: tuple[str, ...] = (
    "season_year",
    "game_id",
    "game_date",
    "team_id",
    "team_abbreviation",
    "player_id",
    "player_name",
    "min_sec",
    "min",
    "start_position",
    "pf",
    "season_type",
)


def parse_clock_cs(clocks: pd.Series) -> pd.Series:
    """Remaining time in centiseconds, or NA for text that is not an ISO countdown."""
    text = clocks.astype("string").str.strip()
    parts = text.str.extract(r"^PT(\d+)M(\d+)(?:\.(\d{1,2}))?S$")
    minutes = pd.to_numeric(parts[0], errors="coerce")
    seconds = pd.to_numeric(parts[1], errors="coerce")
    hundredths = pd.to_numeric(parts[2].str.ljust(2, "0"), errors="coerce").fillna(0)
    total = minutes * 6000 + seconds * 100 + hundredths
    total = total.where(seconds.lt(60))
    return total.round().astype("Int64")


def elapsed_cs(clocks: pd.Series, periods: pd.Series) -> pd.Series:
    """Elapsed centiseconds within the period. NA when the clock is outside the period."""
    remaining = parse_clock_cs(clocks)
    lengths = pd.Series([period_length_cs(int(p)) for p in periods], index=clocks.index, dtype="Int64")
    elapsed = lengths - remaining
    valid = remaining.notna() & remaining.ge(0) & remaining.le(lengths)
    return elapsed.where(valid).astype("Int64")


def parse_box_seconds(values: pd.Series) -> pd.Series:
    """Official ``min_sec`` (``M:SS``) as float seconds; NaN when unparseable."""
    parts = values.astype("string").str.strip().str.extract(r"^(\d+):(\d{1,2})$")
    minutes = pd.to_numeric(parts[0], errors="coerce")
    seconds = pd.to_numeric(parts[1], errors="coerce")
    return (minutes * 60 + seconds).where(seconds.lt(60)).astype(float)


def official_seconds(min_sec: pd.Series, decimal_minutes: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """Box seconds from ``min_sec``, else from decimal ``min``.

    Some rows have a blank ``min_sec`` but a decimal ``min``; the decimal value
    carries sub-second precision, so it is used unrounded and its source is kept.
    """
    clock_seconds = parse_box_seconds(min_sec)
    decimal_seconds = pd.to_numeric(decimal_minutes, errors="coerce") * 60
    seconds = clock_seconds.where(clock_seconds.notna(), decimal_seconds)
    source = np.where(clock_seconds.notna(), "min_sec", np.where(decimal_seconds.notna(), "decimal_min", "missing"))
    return seconds, source


def load_pbp(config: L3Config, seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    frames = []
    for season in seasons or config.pbp_seasons:
        path = config.pbp_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing cleaned PBP for {season}: {path}")
        frame = pd.read_parquet(path, columns=list(PBP_COLUMNS))
        frame["season"] = season
        frames.append(frame)
    events = pd.concat(frames, ignore_index=True)
    events["gameId"] = events["gameId"].astype(str)
    return events


def load_box(config: L3Config, seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    """One row per player-game with official seconds and starter status."""
    frames = []
    for season in seasons or config.pbp_seasons:
        path = config.box_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing box score for {season}: {path}")
        frames.append(pd.read_parquet(path, columns=list(BOX_SOURCE_COLUMNS)))
    raw = pd.concat(frames, ignore_index=True)
    seconds, source = official_seconds(raw["min_sec"], raw["min"])
    box = pd.DataFrame(
        {
            "season": raw["season_year"].astype(str),
            "game_id": raw["game_id"].astype(str),
            "game_date": pd.to_datetime(raw["game_date"]).dt.normalize(),
            "team_id": pd.to_numeric(raw["team_id"], errors="raise").astype(int),
            "team_abbreviation": raw["team_abbreviation"].astype(str),
            "player_id": pd.to_numeric(raw["player_id"], errors="raise").astype(int),
            "player_name": raw["player_name"].astype(str),
            "seconds": seconds,
            "seconds_source": source,
            "decimal_minutes": pd.to_numeric(raw["min"], errors="coerce"),
            "starter": raw["start_position"].fillna("").astype(str).str.strip().ne(""),
            "personal_fouls": pd.to_numeric(raw["pf"], errors="coerce"),
            "season_type": raw["season_type"].astype(str),
        }
    )
    return box.sort_values(["game_date", "game_id", "team_id", "player_id"], kind="mergesort").reset_index(drop=True)


def file_sha16(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def data_version(config: L3Config) -> dict[str, dict[str, str]]:
    return {
        season: {
            "pbp": str(config.pbp_file(season).relative_to(REPO_ROOT)),
            "pbp_sha256_16": file_sha16(config.pbp_file(season)),
            "box": str(config.box_file(season).relative_to(REPO_ROOT)),
            "box_sha256_16": file_sha16(config.box_file(season)),
        }
        for season in config.pbp_seasons
    }


def data_version_tag(versions: dict[str, dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()[:12]


def audit_sources(events: pd.DataFrame, box: pd.DataFrame, config: L3Config) -> dict[str, object]:
    """Ordering, clock, snapshot, and coverage facts for the source audit."""
    ordered = events.sort_values(["gameId", "actionId"], kind="stable")
    elapsed = elapsed_cs(ordered["clock"], ordered["period"])
    step_id = elapsed.groupby([ordered["gameId"], ordered["period"]]).diff()
    by_number = events.sort_values(["gameId", "actionNumber"], kind="stable")
    elapsed_number = elapsed_cs(by_number["clock"], by_number["period"])
    step_number = elapsed_number.groupby([by_number["gameId"], by_number["period"]]).diff()
    team_rows = ordered["teamTricode"].fillna("").astype(str).str.strip().ne("")
    snapshot_missing = ordered.loc[team_rows, list(LINEUP_OWN + LINEUP_OPP)].isna().any(axis=1)
    remaining = parse_clock_cs(ordered["clock"])
    fractional = remaining.notna() & remaining.mod(100).ne(0)

    raw_types: dict[str, dict[str, int]] = {}
    for season in config.pbp_seasons:
        raw_path = config.raw_pbp_file(season)
        if raw_path.exists():
            raw_ids = pd.read_parquet(raw_path, columns=["gameId"])["gameId"].astype(str).drop_duplicates()
            raw_types[season] = {str(k): int(v) for k, v in raw_ids.str[:3].value_counts().items()}

    team_seconds = box.groupby(["game_id", "team_id"])["seconds"].sum()
    overtime_remainder = ((team_seconds - 14400) % 1500).round()
    box_residual = np.minimum(overtime_remainder, 1500 - overtime_remainder)
    pbp_games = set(events["gameId"])
    box_games = set(box["game_id"])
    starters = box.groupby(["game_id", "team_id"])["starter"].sum()
    fouls = box["personal_fouls"]
    return {
        "pbp_rows": int(len(events)),
        "pbp_games": int(events["gameId"].nunique()),
        "pbp_games_by_season": {str(k): int(v) for k, v in events.groupby("season")["gameId"].nunique().items()},
        "raw_game_types_by_season": raw_types,
        "duplicate_game_action_id": int(events.duplicated(["gameId", "actionId"]).sum()),
        "duplicate_game_action_number": int(events.duplicated(["gameId", "actionNumber"]).sum()),
        "clock_unparseable_or_out_of_bounds": int(elapsed.isna().sum()),
        "backward_clock_steps_actionid_order": int(step_id.lt(0).sum()),
        "backward_clock_steps_actionnumber_order": int(step_number.lt(0).sum()),
        "games_backward_actionnumber_order": int(by_number.loc[step_number.lt(0).fillna(False).to_numpy(dtype=bool), "gameId"].nunique()),
        "fractional_clock_share": float(fractional.mean()),
        "team_rows_missing_snapshot": int(snapshot_missing.sum()),
        "non_team_rows": int((~team_rows).sum()),
        "max_period_counts": {str(k): int(v) for k, v in events.groupby("gameId")["period"].max().value_counts().sort_index().items()},
        "box_rows": int(len(box)),
        "box_games": int(box["game_id"].nunique()),
        "box_unparseable_seconds": int(box["seconds"].isna().sum()),
        "box_seconds_source": {str(k): int(v) for k, v in box["seconds_source"].value_counts().items()},
        "box_duplicate_player_games": int(box.duplicated(["game_id", "player_id"]).sum()),
        "box_team_games_starters_not_five": int(starters.ne(5).sum()),
        "box_team_seconds_residual_counts": {
            "0": int(box_residual.eq(0).sum()),
            "1-2": int(box_residual.between(1, 2).sum()),
            "3-10": int(box_residual.between(3, 10).sum()),
            ">10": int(box_residual.gt(10).sum()),
        },
        "box_season_types": {str(k): int(v) for k, v in box["season_type"].value_counts().items()},
        "box_zero_second_rows": int(box["seconds"].eq(0).sum()),
        "personal_fouls_max": float(fouls.max()) if fouls.notna().any() else None,
        "personal_fouls_six_or_more_rows": int(fouls.ge(6).sum()),
        "games_pbp_without_box": len(pbp_games - box_games),
        "games_box_without_pbp": len(box_games - pbp_games),
        "lineup_feed": audit_lineup_feed(config),
    }


def audit_lineup_feed(config: L3Config) -> dict[str, object]:
    """The only timestamped starter/availability source in the repository."""
    directory = config.lineup_feed_dir
    from src.scrapers.snapshot_io import snapshot_paths

    files = snapshot_paths(directory, "rotowire_nba_*.json") if directory.exists() else []
    if not files:
        return {"present": False}
    fetched = []
    for path in (files[0], files[-1]):
        from src.scrapers.snapshot_io import read_snapshot

        payload = read_snapshot(path)
        fetched.append(payload.get("fetched_at"))
    return {
        "present": True,
        "snapshots": len(files),
        "first_fetched_at": fetched[0],
        "last_fetched_at": fetched[1],
        "fields": "team, status (projected/confirmed), five named starters, may_not_play with badge",
    }
