from pathlib import Path
import pandas as pd
from game_simulation_engine.data.loaders_helpers import (
    LINEUP_DIR,
    ROOT,
    SNAPSHOT_NAME,
    current_nba_season,
    normalize_active_roster,
    player_index,
    require_season)
from src.scrapers.snapshot_io import read_snapshot


def load_playerlogs():
    # * matches every season folder: 2019-20, 2020-21, and so on.
    folder = ROOT / "data" / "silver" / "nba"
    paths = sorted(folder.glob("*/regular_season/player_gamelogs.parquet"))

    frames = []
    for path in paths:
        frames.append(pd.read_parquet(path))

    return pd.concat(frames, ignore_index=True)

def load_pbp():
    # * matches every pbp file: 2019-20_pbp.parquet, 2020-21_pbp.parquet, and so on.
    folder = ROOT / "data" / "PlayByPlay" / "cleaned"
    paths = sorted(folder.glob("*.parquet"))

    frames = []
    for path in paths:
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)

def load_rotowire_starters(directory=None):
    """One row per player in the latest Rotowire starting five.

    The latest file is the snapshot whose name has the newest date and time.
    Players listed as out are left out. `directory` defaults to the lineup folder.
    """
    folder = Path(directory) if directory is not None else LINEUP_DIR
    paths = [
        path for path in folder.glob("rotowire_nba_*.parquet")
        if SNAPSHOT_NAME.match(path.name)
    ]
    if not paths:
        raise FileNotFoundError(f"no Rotowire lineup snapshots in {folder}")

    payload = read_snapshot(max(paths, key=lambda path: path.name))
    rows = []
    for game in payload.get("games") or []:
        for side in ("away", "home"):
            block = game.get(side) or {}
            for player in block.get("lineup") or []:
                name = player.get("name")
                if not name:
                    continue
                rows.append({
                    "team": block.get("team"),
                    "player_name": name,
                    "position": player.get("position"),
                    "status": block.get("status"),
                    "fetched_at": payload.get("fetched_at"),
                })
    return pd.DataFrame(rows, columns=["team", "player_name", "position", "status", "fetched_at"])

def load_teams_active_roster(season=None, getter=None):
    """One row per active player this season: player_id, team_id, player_name.

    Calls nba_api PlayerIndex once for the whole league. Inactive players and
    team id 0 are dropped. `getter` replaces that call. The season defaults to
    the one that contains today.
    """
    if season is None:
        season = current_nba_season()
    require_season(season)
    frame = player_index(season) if getter is None else getter(season)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("active roster getter must return a DataFrame")
    roster = normalize_active_roster(frame)
    if roster.empty:
        raise ValueError(f"active roster for {season} is empty")
    return roster
