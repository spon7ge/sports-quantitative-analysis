import re
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def built_season_file(season, name):
    """data/PlayByPlay/built/s27/<name> for season '2026-27'."""
    return ROOT / "data" / "PlayByPlay" / "built" / f"s{season[-2:]}" / name
LINEUP_DIR = ROOT / "data" / "props" / "rotowire_nba_lineup"
SNAPSHOT_NAME = re.compile(r"rotowire_nba_\d{4}-\d{2}-\d{2}_\d{6}\.parquet$")

_SEASON = re.compile(r"\d{4}-\d{2}")
_ROSTER_COLUMNS = ("player_id", "team_id", "player_name")
_PLAYER_INDEX_COLUMNS = ("PERSON_ID", "TEAM_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME")


def current_nba_season(day=None):
    day = date.today() if day is None else day
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def require_season(season):
    if not isinstance(season, str) or _SEASON.fullmatch(season) is None:
        raise ValueError(f"season must look like '2025-26', got {season!r}")
    start = int(season[:4])
    if int(season[5:]) != (start + 1) % 100:
        raise ValueError(f"season {season!r} does not span consecutive years")


def player_index(season):
    from nba_api.stats.endpoints import playerindex

    index = playerindex.PlayerIndex(active_nullable="1", season=season)
    frames = index.get_data_frames()
    if not frames:
        raise ValueError(f"PlayerIndex returned no tables for {season}")
    return frames[0]


def normalize_active_roster(frame):
    out = _roster_columns(frame)
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce")
    out["team_id"] = pd.to_numeric(out["team_id"], errors="coerce")
    out["player_name"] = out["player_name"].astype(str).str.strip()
    keep = out["player_id"].notna() & out["team_id"].gt(0) & out["player_name"].ne("")
    out = out.loc[keep]
    if "roster_status" in out.columns:
        status = out["roster_status"].astype(str).str.strip().str.lower()
        out = out.loc[~status.isin(["inactive", "0", "0.0"])]
    out = out.loc[:, list(_ROSTER_COLUMNS)]
    out["player_id"] = out["player_id"].astype(int)
    out["team_id"] = out["team_id"].astype(int)
    return out.drop_duplicates(["team_id", "player_id"], keep="first").reset_index(drop=True)


def _roster_columns(frame):
    columns = set(frame.columns)
    if set(_ROSTER_COLUMNS) <= columns:
        out = frame.loc[:, list(_ROSTER_COLUMNS)].copy()
        if "roster_status" in columns:
            out["roster_status"] = frame["roster_status"].to_numpy()
        return out
    missing = [name for name in _PLAYER_INDEX_COLUMNS if name not in columns]
    if missing:
        raise ValueError(f"active roster is missing columns: {missing}")
    out = pd.DataFrame({
        "player_id": frame["PERSON_ID"].to_numpy(),
        "team_id": frame["TEAM_ID"].to_numpy(),
        "player_name": (
            frame["PLAYER_FIRST_NAME"].fillna("").astype(str).str.strip()
            + " "
            + frame["PLAYER_LAST_NAME"].fillna("").astype(str).str.strip()
        ).str.strip(),
    })
    if "ROSTER_STATUS" in columns:
        out["roster_status"] = frame["ROSTER_STATUS"].to_numpy()
    return out
