"""Canonical historical play-by-play tables, starting with Layer 1 game state."""

from __future__ import annotations

import pandas as pd
from pbp_history.events import (
    build_events,
    build_games,
    clock_seconds,
    elapsed_seconds,
    season_of_game,
)
from pbp_history.possessions import build_possessions
from pbp_history.quality import build_quality
from pbp_history.scripts import build_game_scripts, margin_before
from pbp_history.store import TABLES, HistoryStore


def build_layer1(pbp: pd.DataFrame, box: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every Layer 1 table for the games in ``pbp``."""

    games = build_games(pbp, box)
    events = build_events(pbp, games)
    possessions, state = build_possessions(events, games)
    scripts = build_game_scripts(games, state, possessions)
    quality = build_quality(games, events, state, possessions, scripts)
    return {
        "games": games,
        "pbp_events": events,
        "game_state_history": state,
        "team_possessions": possessions,
        "game_scripts": scripts,
        "reconstruction_quality": quality,
    }


__all__ = [
    "TABLES",
    "HistoryStore",
    "build_events",
    "build_game_scripts",
    "build_games",
    "build_layer1",
    "build_possessions",
    "build_quality",
    "clock_seconds",
    "elapsed_seconds",
    "margin_before",
    "season_of_game",
]
