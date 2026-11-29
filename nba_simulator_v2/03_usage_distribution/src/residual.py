"""Usage residual read off the joint simulate_game already drew.

The chance model is unchanged. Pace and minutes are the schedule that was
passed in. Across the simulated paths, the slope of a player's points on his
team's points is the hedge ratio for that total. Pinning the total at the
number being held removes the shared part. What keeps its sign is a usage
residual. What goes to zero or flips was the total, and the total is already
the position for the game.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import STAT_INDEX
from src.simulate import GameSimulation

_PTS = STAT_INDEX["pts"]


@dataclass(frozen=True)
class PaceTicket:
    """The game total. This is the pace position."""

    home_total: float
    away_total: float
    home_mean: float
    away_mean: float

    @property
    def edge(self) -> float:
        return (self.home_mean + self.away_mean) - (self.home_total + self.away_total)

    @property
    def lean(self) -> str | None:
        if self.edge > 0:
            return "over"
        if self.edge < 0:
            return "under"
        return None


@dataclass(frozen=True)
class PropTicket:
    """One player prop whose lean survived pinning his team total."""

    player_id: int
    team_side: str
    line: float
    lean: str
    raw_edge: float
    hedged_edge: float
    correlation: float
    beta: float


@dataclass(frozen=True)
class GamePosition:
    """One position for one game: the total, plus at most one residual prop."""

    pace: PaceTicket
    second_ticket: PropTicket | None


def read_joint(sim: GameSimulation) -> pd.DataFrame:
    """Correlation and hedge ratio of each player's points with his team total.

    ``beta`` is the ordinary-least-squares slope of player points on team
    points across paths. ``residual_sd`` is the size of what that slope does
    not explain. A team total that does not move has no slope, so ``beta`` is
    0 and the correlation is undefined.
    """
    _require_paths(sim)
    home = sim.score[:, 0].astype(float)
    away = sim.score[:, 1].astype(float)
    rows = []
    for column, player_id in enumerate(sim.player_ids):
        side = _side(sim.player_side[column])
        team = home if side == "home" else away
        correlation, beta, residual_sd = _slope(sim.stats[:, column, _PTS], team)
        rows.append({
            "player_id": int(player_id),
            "side": side,
            "correlation": correlation,
            "beta": beta,
            "player_mean": float(np.mean(sim.stats[:, column, _PTS], dtype=float)),
            "team_mean": float(team.mean()),
            "residual_sd": residual_sd,
        })
    return pd.DataFrame(rows)


def game_position(
    sim: GameSimulation,
    lines: Mapping[int, float],
    team_totals: Mapping[str, float],
) -> GamePosition:
    """The total, and one player prop only when its lean survives the hedge.

    ``team_totals`` maps ``home`` and ``away`` to the numbers the totals are
    pinned at. A prop leans over when the simulated mean is above its line.
    The hedged mean moves that player by ``beta`` times the gap between the
    pinned total and the simulated team mean. The prop is a second ticket
    when the hedged lean is strictly on the same side. The largest absolute
    hedged lean is kept. An equal lean keeps the smaller player id. A lean
    that lands on zero or changes side is not turned into the other side.
    """
    joint = read_joint(sim)
    totals = _team_totals(team_totals)
    offered = _lines(lines, set(joint["player_id"].astype(int)))
    pace = PaceTicket(
        home_total=totals["home"],
        away_total=totals["away"],
        home_mean=float(sim.score[:, 0].mean()),
        away_mean=float(sim.score[:, 1].mean()),
    )
    by_player = joint.set_index("player_id")
    tickets = []
    for player_id, line in offered.items():
        row = by_player.loc[player_id]
        pinned = totals[str(row["side"])]
        hedged_mean = float(row["player_mean"]) + float(row["beta"]) * (pinned - float(row["team_mean"]))
        raw_edge = float(row["player_mean"]) - line
        hedged_edge = hedged_mean - line
        if raw_edge == 0.0 or hedged_edge == 0.0 or (raw_edge > 0.0) != (hedged_edge > 0.0):
            continue
        tickets.append(PropTicket(
            player_id=player_id,
            team_side=str(row["side"]),
            line=line,
            lean="over" if hedged_edge > 0.0 else "under",
            raw_edge=raw_edge,
            hedged_edge=hedged_edge,
            correlation=float(row["correlation"]),
            beta=float(row["beta"]),
        ))
    tickets.sort(key=lambda ticket: (-abs(ticket.hedged_edge), ticket.player_id))
    return GamePosition(pace=pace, second_ticket=tickets[0] if tickets else None)


def _slope(player: np.ndarray, team: np.ndarray) -> tuple[float, float, float]:
    points = np.asarray(player, dtype=float)
    total = np.asarray(team, dtype=float)
    if not np.isfinite(points).all() or not np.isfinite(total).all():
        raise ValueError("simulated points must be finite")
    points_centered = points - points.mean()
    total_centered = total - total.mean()
    total_ss = float(np.dot(total_centered, total_centered))
    points_ss = float(np.dot(points_centered, points_centered))
    if total_ss == 0.0:
        return float("nan"), 0.0, float(np.sqrt(points_ss / points.size))
    covariance = float(np.dot(points_centered, total_centered))
    beta = covariance / total_ss
    correlation = float("nan") if points_ss == 0.0 else covariance / np.sqrt(points_ss * total_ss)
    residual = points_centered - beta * total_centered
    return correlation, beta, float(np.sqrt(np.dot(residual, residual) / residual.size))


def _require_paths(sim: GameSimulation) -> None:
    if not isinstance(sim, GameSimulation):
        raise ValueError("expected the result of simulate_game")
    stats, score = sim.stats, sim.score
    if stats.ndim != 3 or score.ndim != 2 or stats.shape[0] != score.shape[0] or score.shape[1] != 2:
        raise ValueError("simulated paths are not a home and away score")
    if stats.shape[0] < 2:
        raise ValueError("need at least two simulated paths")
    if stats.shape[1] != len(sim.player_ids) or len(sim.player_side) != len(sim.player_ids):
        raise ValueError("player ids do not match the simulated stats")
    if len(set(int(player_id) for player_id in sim.player_ids)) != len(sim.player_ids):
        raise ValueError("player ids are duplicated")
    if stats.shape[2] <= _PTS:
        raise ValueError("simulated stats have no points column")


def _side(value) -> str:
    side = str(value)
    if side not in ("home", "away"):
        raise ValueError(f"player side must be home or away, got {side}")
    return side


def _team_totals(team_totals: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(team_totals, Mapping):
        raise ValueError("team totals must map home and away to finite numbers")
    missing = {"home", "away"} - set(team_totals)
    if missing:
        raise ValueError(f"team totals are missing {sorted(missing)}")
    parsed = {}
    for side in ("home", "away"):
        value = team_totals[side]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{side} total must be a finite number")
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"{side} total must be a finite number")
        parsed[side] = number
    return parsed


def _lines(lines: Mapping[int, float], known: set[int]) -> dict[int, float]:
    if not isinstance(lines, Mapping):
        raise ValueError("lines must map a player id to a finite line")
    parsed = {}
    for player_id, line in lines.items():
        if isinstance(player_id, bool) or not isinstance(player_id, (int, np.integer)):
            raise ValueError("player id must be an integer")
        pid = int(player_id)
        if pid not in known:
            raise ValueError(f"player {pid} is not in the simulation")
        if isinstance(line, bool) or not isinstance(line, (int, float, np.integer, np.floating)):
            raise ValueError("line must be a finite number")
        number = float(line)
        if not np.isfinite(number):
            raise ValueError("line must be a finite number")
        parsed[pid] = number
    return parsed
