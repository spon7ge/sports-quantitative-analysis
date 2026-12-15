"""Refit game_simulation_engine/end_game/end_game_policy.csv from built events.

    .venv/bin/python scripts/fit_end_game_policy.py s21 s22 s23 s24 s25 s26

Uses the last two minutes of the fourth quarter and of every overtime.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from game_simulation_engine.end_game.end_game import (  # noqa: E402
    EndGamePolicy,
    end_game_possessions,
    fit_end_game_policy,
    fit_shot_shifts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("seasons", nargs="+", help="built season folders, e.g. s26")
    args = parser.parse_args()

    frames, shot_frames = [], []
    for season in args.seasons:
        path = ROOT / "data" / "PlayByPlay" / "built" / season / "events.parquet"
        events = pd.read_parquet(path)
        possessions = end_game_possessions(events)
        frames.append(possessions[possessions["period"] >= 4])
        shots = events[events["actionType"].isin(["Made Shot", "Missed Shot"])]
        made = shots["actionType"].eq("Made Shot")
        # Score columns already include a made shot; take it back out.
        own = np.where(shots["side"] == "h", 1, -1) * shots["shotValue"] * made
        shot_frames.append(
            pd.DataFrame(
                {
                    "period": shots["period"],
                    "sec_left": shots["sec_left"],
                    "margin": shots["score_h"] - shots["score_v"] - own,
                    "shotValue": shots["shotValue"],
                    "made": made,
                }
            )
        )
    possessions = pd.concat(frames, ignore_index=True)
    shifts = fit_shot_shifts(pd.concat(shot_frames, ignore_index=True))
    table = fit_end_game_policy(possessions, shot_shifts=shifts)
    path = EndGamePolicy(table).save()
    late = table["n"].sum()
    print(f"{late} late possessions from {', '.join(args.seasons)} -> {path}")


if __name__ == "__main__":
    main()
