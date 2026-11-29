"""Raw PBP and box-score loaders."""

from __future__ import annotations

import logging

import pandas as pd

from l1env.config import BOX_SEASONS, PBP_SEASONS, Paths

log = logging.getLogger(__name__)

PBP_COLUMNS = [
    "gameId", "actionNumber", "actionId", "clock", "period", "teamId", "teamTricode",
    "personId", "location", "actionType", "subType", "description", "shotValue",
    "isFieldGoal", "scoreHome", "scoreAway",
]

BOX_TEAM_COLUMNS = [
    "season_year", "game_id", "game_date", "team_id", "team_abbreviation", "matchup",
    "opp_team_id", "wl", "season_type", "team_fgm", "team_fga", "team_fg3_m", "team_fg3_a",
    "team_ftm", "team_fta", "team_oreb", "team_dreb", "team_reb", "team_ast", "team_tov",
    "team_pts", "team_off_rating", "team_def_rating", "team_poss", "team_pace",
    "team_efg_pct", "team_tm_tov_pct", "team_oreb_pct", "team_reb_pct", "team_ts_pct",
    "opp_pts", "opp_poss", "opp_fga", "opp_oreb", "opp_tov", "opp_fta", "opp_dreb",
    "game_total", "team_spread", "player_team_spread",
]


def load_pbp(seasons: list[str] | None = None, paths: Paths | None = None) -> pd.DataFrame:
    paths = paths or Paths()
    frames = []
    for season in seasons or list(PBP_SEASONS):
        f = paths.pbp_file(season)
        if not f.exists():
            raise FileNotFoundError(f"missing PBP file for {season}: {f}")
        frame = pd.read_parquet(f, columns=PBP_COLUMNS)
        frame["season"] = season
        frames.append(frame)
        log.info("loaded PBP %s: %d rows, %d games", season, len(frame), frame["gameId"].nunique())
    return pd.concat(frames, ignore_index=True)


def load_box(seasons: list[str] | None = None, paths: Paths | None = None) -> pd.DataFrame:
    """Player-game rows with the team-level columns Layer 1 needs."""
    paths = paths or Paths()
    frames = []
    for season in seasons or list(BOX_SEASONS):
        f = paths.box_file(season)
        if not f.exists():
            raise FileNotFoundError(f"missing box file for {season}: {f}")
        frame = pd.read_parquet(f, columns=["player_id", "min", *BOX_TEAM_COLUMNS])
        frames.append(frame)
        log.info("loaded box %s: %d player rows", season, len(frame))
    box = pd.concat(frames, ignore_index=True)
    box["game_id"] = box["game_id"].astype(str)
    box["game_date"] = pd.to_datetime(box["game_date"]).dt.normalize()
    return box
