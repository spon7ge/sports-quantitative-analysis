"""Who fills whose minutes, from reconstructed five-man lineups.

For teammates i and j, the absorb share is

    P(i on court | j off court) - P(i on court | j on court)

over competitive (non-garbage) seconds of games both played. Summed over i,
the shares for one j equal 1: they split j's slot among his teammates. So
`share * j_minutes` is how many of j's minutes i would pick up if j's whole
game looked like the stretches he sits. The usage table applies the same
on/off split to usage events (FGA, 0.44 * FTA, turnovers).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from minutes_gbm.blowout import LINEUP_COLUMNS


@dataclass(frozen=True)
class PairGame:
    players: np.ndarray
    on: np.ndarray
    both: np.ndarray
    total: float


def _lineup_matrix(segments: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    lineups = segments.loc[:, list(LINEUP_COLUMNS)].to_numpy(dtype=np.int64)
    players = np.unique(lineups)
    index = np.searchsorted(players, lineups)
    matrix = np.zeros((len(segments), len(players)), dtype=float)
    np.put_along_axis(matrix, index, 1.0, axis=1)
    return players, matrix


def pair_seconds(segments: pd.DataFrame, exclude: list[tuple[int, int, int]]) -> PairGame:
    """On-court seconds per player and per pair, with `exclude` intervals removed."""
    start = segments["start_cs"].to_numpy(dtype=np.int64)
    end = segments["end_cs"].to_numpy(dtype=np.int64)
    period = segments["period"].to_numpy(dtype=np.int64)
    duration = (end - start).astype(float)
    for interval_period, low, high in exclude:
        same = period == interval_period
        duration -= np.where(same, np.clip(np.minimum(end, high) - np.maximum(start, low), 0, None), 0)
    seconds = duration / 100.0
    players, matrix = _lineup_matrix(segments)
    both = matrix.T @ (matrix * seconds[:, None])
    return PairGame(players=players, on=np.diag(both).copy(), both=both, total=float(seconds.sum()))


class PairState:
    """Decayed pair sums for one team. Only games where both players took the floor count for a pair."""

    def __init__(self, prior_seconds: float, capacity: int = 64) -> None:
        self.prior_seconds = float(prior_seconds)
        self.index: dict[int, int] = {}
        self._both = np.zeros((capacity, capacity))
        self._i_on = np.zeros((capacity, capacity))
        self._j_on = np.zeros((capacity, capacity))
        self._total = np.zeros((capacity, capacity))

    def _slots(self, players: np.ndarray) -> np.ndarray:
        for player in players:
            if int(player) not in self.index:
                self.index[int(player)] = len(self.index)
        needed = len(self.index)
        if needed > self._both.shape[0]:
            size = max(needed, 2 * self._both.shape[0])
            for name in ("_both", "_i_on", "_j_on", "_total"):
                old = getattr(self, name)
                grown = np.zeros((size, size))
                grown[: old.shape[0], : old.shape[1]] = old
                setattr(self, name, grown)
        return np.array([self.index[int(player)] for player in players], dtype=np.int64)

    def decay(self, factor: float) -> None:
        if factor != 1.0:
            for array in (self._both, self._i_on, self._j_on, self._total):
                array *= factor

    def update(self, game: PairGame) -> None:
        slots = self._slots(game.players)
        grid = np.ix_(slots, slots)
        self._both[grid] += game.both
        self._i_on[grid] += game.on[:, None]
        self._j_on[grid] += game.on[None, :]
        self._total[grid] += game.total

    def absorb_share(self, player: int, teammate: int) -> float:
        i = self.index.get(int(player))
        j = self.index.get(int(teammate))
        if i is None or j is None or i == j:
            return float("nan")
        total = self._total[i, j]
        if total <= 0:
            return float("nan")
        both, i_on, j_on = self._both[i, j], self._i_on[i, j], self._j_on[i, j]
        rate = i_on / total
        prior = self.prior_seconds
        j_off = total - j_on
        if j_off + prior <= 0 or j_on + prior <= 0:
            return float("nan")
        on_when_off = (i_on - both + prior * rate) / (j_off + prior)
        on_when_on = (both + prior * rate) / (j_on + prior)
        return float(on_when_off - on_when_on)


def usage_on_off(events: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Usage-event counts for each ordered pair (player, teammate), split by whether the teammate was on.

    `events`: period, elapsed_cs, player_id, weight, for one team-game.
    Shares are the player's events over team events while he was on court.
    """
    players, matrix = _lineup_matrix(segments)
    ordered = segments.reset_index(drop=True)
    seg_index = np.full(len(events), -1, dtype=np.int64)
    ev_period = events["period"].to_numpy(dtype=np.int64)
    ev_time = events["elapsed_cs"].to_numpy(dtype=np.int64)
    for period, part in ordered.groupby("period", sort=False):
        starts = part["start_cs"].to_numpy(dtype=np.int64)
        ends = part["end_cs"].to_numpy(dtype=np.int64)
        mask = ev_period == period
        position = np.searchsorted(starts, ev_time[mask], side="right") - 1
        inside = (position >= 0) & (ev_time[mask] < ends[np.clip(position, 0, None)])
        seg_index[np.where(mask)[0][inside]] = part.index.to_numpy()[position[inside]]
    keep = seg_index >= 0
    on = matrix[seg_index[keep]]
    weight = events["weight"].to_numpy(dtype=float)[keep]
    actor = np.searchsorted(players, events["player_id"].to_numpy(dtype=np.int64)[keep])
    actor_known = (actor < len(players)) & (players[np.clip(actor, 0, len(players) - 1)] == events["player_id"].to_numpy(dtype=np.int64)[keep])
    by_player = np.zeros_like(on)
    by_player[np.where(actor_known)[0], actor[actor_known]] = weight[actor_known]
    team_with = on.T @ (on * weight[:, None])
    own_with = by_player.T @ on
    team_on = np.diag(team_with)
    own_total = by_player.sum(axis=0)
    i, j = np.meshgrid(np.arange(len(players)), np.arange(len(players)), indexing="ij")
    off_diag = i != j
    frame = pd.DataFrame(
        {
            "player_id": players[i[off_diag]],
            "teammate_id": players[j[off_diag]],
            "team_events_with": team_with[off_diag],
            "events_with": own_with[off_diag],
            "team_events_without": (team_on[:, None] - team_with)[off_diag],
            "events_without": (own_total[:, None] - own_with)[off_diag],
        }
    )
    return add_usage_shares(frame)


def add_usage_shares(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["share_with"] = out["events_with"] / out["team_events_with"].where(out["team_events_with"] > 0)
    out["share_without"] = out["events_without"] / out["team_events_without"].where(out["team_events_without"] > 0)
    return out
