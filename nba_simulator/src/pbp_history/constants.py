"""Shared limits and labels for the historical play-by-play tables."""

from __future__ import annotations

SCHEMA_VERSION = "1.0.0"

REGULATION_PERIODS = 4
REGULATION_PERIOD_SECONDS = 720.0
OVERTIME_PERIOD_SECONDS = 300.0

# NBA franchise ids. The feed stores a team id in ``personId`` on team rows
# (team rebounds, team turnovers), so this range separates teams from players.
TEAM_ID_MIN = 1610612737
TEAM_ID_MAX = 1610612766

ACTION_TYPES = {
    "Made Shot": "made_shot",
    "Missed Shot": "missed_shot",
    "Heave": "heave",
    "Free Throw": "free_throw",
    "Rebound": "rebound",
    "Turnover": "turnover",
    "Foul": "foul",
    "Substitution": "substitution",
    "Timeout": "timeout",
    "Jump Ball": "jump_ball",
    "Violation": "violation",
    "Ejection": "ejection",
    "Instant Replay": "instant_replay",
}

# Quality gates. A possession imbalance or a run of unexplained side switches
# beyond these sends a game to review instead of gold.
MAX_POSSESSION_GAP = 3
MAX_IMPLICIT_CHANGES = 3

# Game-script checkpoints in seconds left in the fourth quarter.
LATE_CHECKPOINTS = (("margin_6", 360.0), ("margin_2", 120.0))
