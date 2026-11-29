"""Per-lineup probability arrays consumed by the simulator.

Arrays with a leading axis of length ``n_states`` are indexed by the game-state
bucket from ``parse.state_index``. Player axes follow ``ids`` order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OffenseBundle:
    ids: np.ndarray  # (5,)
    handler: np.ndarray  # (S, 5) on-ball share
    keep: np.ndarray  # (S, 5) P(handler keeps | handler)
    pass_to: np.ndarray  # (S, 5, 5) P(target | handler passes); zero diagonal
    actor_share: np.ndarray  # (S, 5) implied share of terminal actions, for diagnostics
    terminal: np.ndarray  # (S, 5, 3) P(fga, ft_trip, tov | actor)
    team_tov: np.ndarray  # (S,) P(team turnover) per chance, before any handler
    zone: np.ndarray  # (5, 5) P(zone | FGA)
    fg: np.ndarray  # (S, 5, 5) P(make | actor, zone)
    and1: np.ndarray  # (5,) P(and-one | make)
    trip: np.ndarray  # (5, 3) P(1, 2, 3 free throws | trip)
    ft_pct: np.ndarray  # (5,)
    stolen: np.ndarray  # (5,) P(steal | turnover by actor), league-average defense
    oreb: np.ndarray  # (5,) offensive rebound weight per live miss
    team_oreb: float
    reb_kind_factor: np.ndarray  # (2,) offensive odds multiplier for FG / FT misses
    p_empty: float  # possession ends with no chance (period buzzer, etc.)


@dataclass(frozen=True)
class DefenseBundle:
    ids: np.ndarray  # (5,)
    steal_factor: float  # lineup steal strength relative to league
    steal_w: np.ndarray  # (5,) who gets the steal
    block_given_miss: np.ndarray  # (5,) P(block | missed FGA, zone), lineup-adjusted
    block_w: np.ndarray  # (5,) who gets the block
    dreb: np.ndarray  # (5,) defensive rebound weight per live miss
    team_dreb: float
