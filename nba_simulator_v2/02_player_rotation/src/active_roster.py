"""Season-active roster from nba_api PlayerIndex.

The frame is who can play for a team tonight. Rotowire Out and OFS are
removed later. This endpoint is the current season roster, not a historical
one, so backtests keep the box-score available set.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pandas as pd

_SEASON = re.compile(r"\d{4}-\d{2}")
_NORMAL = ("player_id", "team_id", "player_name")
_RAW = ("PERSON_ID", "TEAM_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME")


def fetch_active_roster(
    season: str,
    *,
    getter: Callable[[str], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One row per active player: player_id, team_id, player_name.

    ``getter`` replaces the PlayerIndex call in tests. The default calls
    ``PlayerIndex(active_nullable='1', season=season)`` once for the league.
    """

    _require_season(season)
    frame = _player_index(season) if getter is None else getter(season)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("active roster getter must return a DataFrame")
    roster = normalize_active_roster(frame)
    if roster.empty:
        raise ValueError(f"active roster for {season} is empty")
    return roster


def normalize_active_roster(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep active players with a real team. Inactive rows and team id 0 drop out."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("active roster must be a DataFrame")
    out = _columns(frame)
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce")
    out["team_id"] = pd.to_numeric(out["team_id"], errors="coerce")
    out["player_name"] = out["player_name"].astype(str).str.strip()
    keep = out["player_id"].notna() & out["team_id"].gt(0) & out["player_name"].ne("")
    out = out.loc[keep]
    if "roster_status" in out.columns:
        status = out["roster_status"].astype(str).str.strip().str.lower()
        out = out.loc[~status.isin(["inactive", "0", "0.0"])]
    out = out.loc[:, list(_NORMAL)]
    out["player_id"] = out["player_id"].astype(int)
    out["team_id"] = out["team_id"].astype(int)
    return (
        out.drop_duplicates(["team_id", "player_id"], keep="first")
        .reset_index(drop=True)
    )


def minute_role_ranks(player_ids, history: pd.DataFrame) -> dict[int, float]:
    """Smaller rank is the larger minute load. A player with no games sorts last."""

    means: dict[int, float] = {}
    has_history = (
        isinstance(history, pd.DataFrame)
        and not history.empty
        and "player_id" in history.columns
    )
    if has_history:
        played = history.copy()
        played["minutes"] = pd.to_numeric(played["minutes"], errors="coerce")
        played = played[played["minutes"].gt(0)]
        if not played.empty:
            grouped = played.groupby("player_id")["minutes"].mean()
            means = {int(player): float(value) for player, value in grouped.items()}
    return {int(player): -means.get(int(player), 0.0) for player in player_ids}


def _columns(frame: pd.DataFrame) -> pd.DataFrame:
    columns = set(frame.columns)
    if set(_NORMAL) <= columns:
        out = frame.loc[:, list(_NORMAL)].copy()
        if "roster_status" in columns:
            out["roster_status"] = frame["roster_status"].to_numpy()
        return out
    missing = [name for name in _RAW if name not in columns]
    if missing:
        raise ValueError(f"active roster is missing columns: {missing}")
    out = pd.DataFrame(
        {
            "player_id": frame["PERSON_ID"].to_numpy(),
            "team_id": frame["TEAM_ID"].to_numpy(),
            "player_name": (
                frame["PLAYER_FIRST_NAME"].fillna("").astype(str).str.strip()
                + " "
                + frame["PLAYER_LAST_NAME"].fillna("").astype(str).str.strip()
            ).str.strip(),
        }
    )
    if "ROSTER_STATUS" in columns:
        out["roster_status"] = frame["ROSTER_STATUS"].to_numpy()
    return out


def _player_index(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import playerindex

    index = playerindex.PlayerIndex(active_nullable="1", season=season)
    frames = index.get_data_frames()
    if not frames:
        raise ValueError(f"PlayerIndex returned no tables for {season}")
    return frames[0]


def _require_season(season: str) -> None:
    if not isinstance(season, str) or not _SEASON.fullmatch(season):
        raise ValueError(f"season must look like '2025-26', got {season!r}")
    start = int(season[:4])
    if int(season[5:]) != (start + 1) % 100:
        raise ValueError(f"season {season!r} does not span consecutive years")
