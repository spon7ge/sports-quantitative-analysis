"""Load cleaned PBP and box scores, and build or reload the parsed records."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import STATS, L3Config
from src.parse import Records, build_records, player_lines

log = logging.getLogger(__name__)

PBP_COLUMNS = [
    "gameId", "actionNumber", "actionId", "clock", "period", "teamId", "teamTricode", "personId", "location",
    "actionType", "subType", "description", "shotValue", "isFieldGoal", "scoreHome", "scoreAway", "shotArea",
    *[f"player_{i}" for i in range(1, 6)], *[f"opp_player_{i}" for i in range(1, 6)],
]
BOX_STATS = {
    "pts": "pts", "fgm": "fgm", "fga": "fga", "fg3m": "fg3_m", "fg3a": "fg3_a", "ftm": "ftm", "fta": "fta",
    "oreb": "oreb", "dreb": "dreb", "reb": "reb", "ast": "ast", "tov": "tov", "stl": "stl", "blk": "blk",
}
_TABLES = ("possessions", "chances", "rebounds")


def load_pbp(cfg: L3Config, seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    frames = []
    for season in seasons or cfg.seasons:
        path = cfg.pbp_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing cleaned PBP for {season}: {path}")
        frames.append(pd.read_parquet(path, columns=PBP_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def load_box(cfg: L3Config, seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Player-game box rows with stat names matching ``STATS``."""
    frames = []
    for season in seasons or cfg.seasons:
        path = cfg.box_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing box scores for {season}: {path}")
        cols = ["game_id", "game_date", "player_id", "player_name", "team_id", "min", *BOX_STATS.values()]
        frame = pd.read_parquet(path, columns=cols).rename(columns={v: k for k, v in BOX_STATS.items()})
        frame["season"] = season
        frames.append(frame)
    box = pd.concat(frames, ignore_index=True)
    box["game_id"] = box["game_id"].astype(str)
    box["game_date"] = pd.to_datetime(box["game_date"]).dt.normalize()
    return box[["season", "game_id", "game_date", "player_id", "player_name", "team_id", "min", *STATS]]


def build_or_load_records(cfg: L3Config, rebuild: bool = False) -> Records:
    tables = cfg.artifacts / "tables"
    paths = {name: tables / f"{name}.parquet" for name in _TABLES}
    if not rebuild and all(p.exists() for p in paths.values()):
        return Records(**{name: pd.read_parquet(p) for name, p in paths.items()})

    box = load_box(cfg)
    pbp = load_pbp(cfg)
    pbp = pbp[pbp["gameId"].astype(str).isin(set(box["game_id"]))]
    roster = box[["game_id", "player_id", "player_name", "team_id"]]
    log.info("parsing %d games", pbp["gameId"].nunique())
    records = build_records(pbp, roster, cfg.bins)
    log.info("unresolved assist tokens: %d", records.chances.attrs.get("unresolved_assists", 0))

    meta = box.drop_duplicates("game_id").set_index("game_id")[["season", "game_date"]]
    tables.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in _TABLES:
        frame = getattr(records, name).join(meta, on="game_id")
        frame.to_parquet(paths[name], index=False)
        out[name] = frame
    return Records(**out)


def reconcile_with_box(records: Records, box: pd.DataFrame) -> pd.DataFrame:
    """Share of player-games whose parsed count equals the box score, per stat."""
    parsed = player_lines(records)
    played = box[box["game_id"].isin(set(records.chances["game_id"]))]
    merged = played.merge(parsed, on=["game_id", "player_id"], how="left", suffixes=("_box", "_pbp")).fillna(0)
    rows = []
    for stat in STATS:
        diff = merged[f"{stat}_pbp"] - merged[f"{stat}_box"]
        rows.append({
            "stat": stat, "exact_share": float(diff.eq(0).mean()), "mean_diff": float(diff.mean()),
            "box_total": float(merged[f"{stat}_box"].sum()), "pbp_total": float(merged[f"{stat}_pbp"].sum()),
        })
    return pd.DataFrame(rows)
