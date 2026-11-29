"""One Layer 1 game script per game: pace, margin path, and overtime."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pbp_history.constants import LATE_CHECKPOINTS, REGULATION_PERIODS
from pbp_history.events import elapsed_seconds

# Margin checkpoints by elapsed game seconds, home perspective.
_PERIOD_ENDS = (("margin_q1", 720.0), ("margin_h1", 1440.0), ("margin_q3", 2160.0))


def margin_before(state: pd.DataFrame, elapsed: float) -> int:
    """Home margin from every event strictly before ``elapsed``.

    A basket stamped exactly at a checkpoint has not been scored yet at that
    checkpoint, which matches how the current Layer 1 reads late margins.
    """

    earlier = state.loc[state["elapsed_s"].lt(elapsed)]
    if earlier.empty:
        return 0
    return int(earlier["margin_home_after"].iloc[-1])


def build_game_scripts(
    games: pd.DataFrame, state: pd.DataFrame, possessions: pd.DataFrame
) -> pd.DataFrame:
    counts = (
        possessions.groupby(["game_id", "offense_side"]).size().unstack(fill_value=0)
    )
    records = []
    for game_id, game_state in state.groupby("game_id", sort=False):
        periods = int(game_state["period"].max())
        n_ot = max(periods - REGULATION_PERIODS, 0)
        minutes = 48.0 + 5.0 * n_ot
        home_poss = (
            int(counts.at[game_id, "home"])
            if game_id in counts.index and "home" in counts
            else 0
        )
        away_poss = (
            int(counts.at[game_id, "away"])
            if game_id in counts.index and "away" in counts
            else 0
        )
        margin = game_state["margin_home_after"].to_numpy()
        signs = np.sign(margin[margin != 0])
        record = {
            "game_id": game_id,
            "n_periods": periods,
            "went_ot": n_ot > 0,
            "n_ot": n_ot,
            "game_minutes": minutes,
            "home_poss": home_poss,
            "away_poss": away_poss,
            "poss_avg": (home_poss + away_poss) / 2.0,
            "pace48": (home_poss + away_poss) / 2.0 * 48.0 / minutes,
            "score_home_final": int(game_state["score_home_after"].iloc[-1]),
            "score_away_final": int(game_state["score_away_after"].iloc[-1]),
            "lead_changes": int((np.diff(signs) != 0).sum()) if len(signs) > 1 else 0,
            "home_max_lead": int(max(margin.max(initial=0), 0)),
            "away_max_lead": int(max(-margin.min(initial=0), 0)),
        }
        for name, at in _PERIOD_ENDS:
            record[name] = margin_before(game_state, at + 1e-9)
        for name, left in LATE_CHECKPOINTS:
            record[name] = margin_before(
                game_state, elapsed_seconds(REGULATION_PERIODS, left)
            )
        record["margin_reg"] = margin_before(game_state, 2880.0 + 1e-9)
        record["margin_final"] = record["score_home_final"] - record["score_away_final"]
        records.append(record)
    scripts = pd.DataFrame.from_records(records)
    keep = ["game_id", "season", "game_date", "home_team_id", "away_team_id"]
    return games[keep].merge(scripts, on="game_id", how="right")
