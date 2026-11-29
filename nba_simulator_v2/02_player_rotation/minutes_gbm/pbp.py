"""Per-game PBP inputs: score margins, usage events, and the reconstructed lineup segments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from minutes_gbm.blowout import LINEUP_COLUMNS
from minutes_gbm.config import pbp_file, tables_dir

FREE_THROW_USAGE = 0.44
USAGE_WEIGHTS = {"Made Shot": 1.0, "Missed Shot": 1.0, "Free Throw": FREE_THROW_USAGE, "Turnover": 1.0}


def elapsed_cs(clock: pd.Series, period: pd.Series) -> pd.Series:
    """Period-local elapsed centiseconds from the `PT<MM>M<SS.hh>S` countdown. NA when malformed."""
    parts = clock.astype("string").str.strip().str.extract(r"^PT(\d+)M(\d+)(?:\.(\d{1,2}))?S$")
    remaining = pd.to_numeric(parts[0], errors="coerce") * 6000 + pd.to_numeric(parts[1], errors="coerce") * 100
    remaining = remaining + pd.to_numeric(parts[2].str.ljust(2, "0"), errors="coerce").fillna(0)
    length = np.where(period.to_numpy() <= 4, 72000, 30000)
    elapsed = length - remaining
    return elapsed.where(remaining.between(0, length)).round().astype("Int64")


def load_events(seasons: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for season in seasons:
        path = pbp_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing cleaned PBP for {season}: {path}")
        frame = pd.read_parquet(path, columns=["gameId", "actionId", "period", "clock", "teamId", "personId", "actionType", "scoreHome", "scoreAway"])
        frames.append(frame)
    events = pd.concat(frames, ignore_index=True)
    events["game_id"] = events["gameId"].astype(str)
    events["elapsed_cs"] = elapsed_cs(events["clock"], events["period"])
    events = events[events["elapsed_cs"].notna()].sort_values(["game_id", "actionId"], kind="stable")
    return events.drop(columns=["gameId", "clock"])


def score_margins(events: pd.DataFrame) -> pd.DataFrame:
    """Home margin after each scoring change, per game."""
    scored = events[events["scoreHome"].notna() & events["scoreAway"].notna()]
    margin = (scored["scoreHome"].astype(int) - scored["scoreAway"].astype(int)).rename("margin")
    frame = pd.concat([scored[["game_id", "period", "elapsed_cs"]], margin], axis=1)
    changed = frame.groupby("game_id", sort=False)["margin"].diff().ne(0)
    return frame[changed].astype({"elapsed_cs": int})


def usage_events(events: pd.DataFrame) -> pd.DataFrame:
    rows = events[events["actionType"].isin(USAGE_WEIGHTS) & pd.to_numeric(events["personId"], errors="coerce").fillna(0).gt(0)]
    return pd.DataFrame(
        {
            "game_id": rows["game_id"],
            "team_id": pd.to_numeric(rows["teamId"], errors="coerce").astype("Int64"),
            "period": rows["period"].astype(int),
            "elapsed_cs": rows["elapsed_cs"].astype(int),
            "player_id": pd.to_numeric(rows["personId"], errors="coerce").astype(int),
            "weight": rows["actionType"].map(USAGE_WEIGHTS).astype(float),
        }
    )


def load_segments() -> pd.DataFrame:
    """Accepted team-games only: every second covered by five players who reconcile to the box."""
    path = tables_dir() / "fact_lineup_segments.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing lineup reconstruction {path}; run `python -m src build` from the layer folder")
    columns = ["game_id", "season", "game_date", "team_id", "period", "start_cs", "end_cs", *LINEUP_COLUMNS, "team_game_accepted"]
    segments = pd.read_parquet(path, columns=columns)
    segments = segments[segments["team_game_accepted"]].drop(columns=["team_game_accepted"])
    segments["game_id"] = segments["game_id"].astype(str)
    return segments.sort_values(["game_id", "team_id", "period", "start_cs"], kind="mergesort").reset_index(drop=True)
