"""Two-step possession simulation, vectorized over independent game draws.

One chance:
  1. team turnover (no player), else sample the handler from the on-ball share;
  2. handler keeps, or makes exactly one pass to a teammate (the actor);
  3. the actor's terminal action: FGA, free-throw trip, or turnover;
  4. FGA: zone, make, and-one, block; trip: 1-3 free throws;
  5. a live miss (missed FGA or missed final FT) is rebounded; an offensive
     rebound starts another chance in the same possession.

An assist is credited only when the handler passed and the shot was made.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from src.bundles import DefenseBundle, OffenseBundle
from src.config import STAT_INDEX, STATS, THREE_ZONES, GameStateBins
from src.parse import DEF_COLS, OFF_COLS, state_index

_PTS, _FGM, _FGA = STAT_INDEX["pts"], STAT_INDEX["fgm"], STAT_INDEX["fga"]
_FG3M, _FG3A = STAT_INDEX["fg3m"], STAT_INDEX["fg3a"]
_FTM, _FTA = STAT_INDEX["ftm"], STAT_INDEX["fta"]
_OREB, _DREB, _REB = STAT_INDEX["oreb"], STAT_INDEX["dreb"], STAT_INDEX["reb"]
_AST, _TOV, _STL, _BLK = STAT_INDEX["ast"], STAT_INDEX["tov"], STAT_INDEX["stl"], STAT_INDEX["blk"]
_TEAM_TOV = 3
_MISS_FG, _MISS_FT = 0, 1
_MIN_THREE = min(THREE_ZONES)


class BundleProvider(Protocol):
    def offense_bundle(self, lineup: tuple[int, ...]) -> OffenseBundle: ...
    def defense_bundle(self, lineup: tuple[int, ...]) -> DefenseBundle: ...


@dataclass(frozen=True)
class PossessionOutcome:
    points: np.ndarray  # (n,)
    stats: np.ndarray  # (n, 10, len(STATS)); offense ids then defense ids, bundle order


def _categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cum = np.cumsum(probs, axis=-1)
    u = rng.random(cum.shape[0]) * cum[:, -1]
    return np.minimum((u[:, None] >= cum).sum(axis=1), probs.shape[-1] - 1)


def _turnovers(stats, i, actor, off, deff, rng) -> None:
    stats[i, actor, _TOV] += 1
    p = np.clip(off.stolen[actor] * deff.steal_factor, 0.0, 1.0)
    stolen = rng.random(len(i)) < p
    if stolen.any():
        stealer = _categorical(np.broadcast_to(deff.steal_w, (int(stolen.sum()), 5)), rng)
        stats[i[stolen], 5 + stealer, _STL] += 1


def _field_goals(stats, points, live, sub, i, actor, handler, kept, st, off, deff, rng) -> None:
    n = len(i)
    zone = _categorical(off.zone[actor], rng)
    is3 = zone >= _MIN_THREE
    made = rng.random(n) < off.fg[st, actor, zone]
    and1 = made & (rng.random(n) < off.and1[actor])
    ft_made = and1 & (rng.random(n) < off.ft_pct[actor])
    pts = made * np.where(is3, 3, 2) + ft_made
    stats[i, actor, _FGA] += 1
    stats[i, actor, _FG3A] += is3
    stats[i, actor, _FGM] += made
    stats[i, actor, _FG3M] += made & is3
    stats[i, actor, _FTA] += and1
    stats[i, actor, _FTM] += ft_made
    stats[i, actor, _PTS] += pts
    points[i] += pts
    assisted = made & ~kept
    stats[i[assisted], handler[assisted], _AST] += 1

    miss = ~made
    blocked = miss & (rng.random(n) < deff.block_given_miss[zone])
    if blocked.any():
        blocker = _categorical(np.broadcast_to(deff.block_w, (int(blocked.sum()), 5)), rng)
        stats[i[blocked], 5 + blocker, _BLK] += 1
    live[sub[miss]] = _MISS_FG
    live[sub[and1 & ~ft_made]] = _MISS_FT


def _free_throw_trips(stats, points, live, sub, i, actor, off, rng) -> None:
    n_ft = _categorical(off.trip[actor], rng) + 1
    p = off.ft_pct[actor]
    last_made = rng.random(len(i)) < p
    made = rng.binomial(n_ft - 1, p) + last_made
    stats[i, actor, _FTA] += n_ft
    stats[i, actor, _FTM] += made
    stats[i, actor, _PTS] += made
    points[i] += made
    live[sub[~last_made]] = _MISS_FT


def _rebounds(stats, i, kind, off, deff, rng) -> np.ndarray:
    """Resolve live misses; returns True where the offense kept the ball."""
    factor = off.reb_kind_factor[kind][:, None]
    n = len(i)
    weights = np.concatenate([
        off.oreb[None, :] * factor,
        np.broadcast_to(deff.dreb, (n, 5)),
        off.team_oreb * factor,
        np.full((n, 1), deff.team_dreb),
    ], axis=1)
    pick = _categorical(weights, rng)
    off_player, def_player = pick < 5, (pick >= 5) & (pick < 10)
    stats[i[off_player], pick[off_player], _OREB] += 1
    stats[i[def_player], pick[def_player], _DREB] += 1
    return off_player | (pick == 10)


def simulate_possession(off: OffenseBundle, deff: DefenseBundle, state: np.ndarray, rng: np.random.Generator,
                        max_chances: int = 8) -> PossessionOutcome:
    """One possession for each of ``len(state)`` independent draws.

    ``state`` holds each draw's game-state bucket at possession start. Pass an
    array of length 1 to simulate a single possession.
    """
    n = len(state)
    stats = np.zeros((n, 10, len(STATS)), dtype=np.int16)
    points = np.zeros(n, dtype=np.int32)
    alive = rng.random(n) >= off.p_empty
    for _ in range(max_chances):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        st = state[idx]
        handler = _categorical(off.handler[st], rng)
        kept = rng.random(idx.size) < off.keep[st, handler]
        target = _categorical(off.pass_to[st, handler], rng)
        actor = np.where(kept, handler, target)
        term = _categorical(off.terminal[st, actor], rng)
        term[rng.random(idx.size) < off.team_tov[st]] = _TEAM_TOV
        live = np.full(idx.size, -1)

        m = np.flatnonzero(term == 2)
        if m.size:
            _turnovers(stats, idx[m], actor[m], off, deff, rng)
        m = np.flatnonzero(term == 0)
        if m.size:
            _field_goals(stats, points, live, m, idx[m], actor[m], handler[m], kept[m], st[m], off, deff, rng)
        m = np.flatnonzero(term == 1)
        if m.size:
            _free_throw_trips(stats, points, live, m, idx[m], actor[m], off, rng)

        alive[:] = False
        m = np.flatnonzero(live >= 0)
        if m.size:
            kept_ball = _rebounds(stats, idx[m], live[m], off, deff, rng)
            alive[idx[m[kept_ball]]] = True
    stats[..., _REB] = stats[..., _OREB] + stats[..., _DREB]
    return PossessionOutcome(points=points, stats=stats)


@dataclass(frozen=True)
class GameSimulation:
    player_ids: np.ndarray  # (P,)
    player_side: np.ndarray  # (P,) "home" / "away"
    stats: np.ndarray  # (n_sims, P, len(STATS))
    score: np.ndarray  # (n_sims, 2) home, away

    def stat(self, player_id: int, name: str) -> np.ndarray:
        col = int(np.flatnonzero(self.player_ids == player_id)[0])
        return self.stats[:, col, STAT_INDEX[name]]

    def prob_over(self, player_id: int, name: str, line: float) -> float:
        """P(stat > line) under the simulated distribution."""
        return float((self.stat(player_id, name) > line).mean())

    def summary(self, quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)) -> pd.DataFrame:
        values = self.stats.astype(float)
        q = np.quantile(values, quantiles, axis=0)
        rows = []
        for p, pid in enumerate(self.player_ids):
            for k, name in enumerate(STATS):
                row = {"player_id": int(pid), "side": self.player_side[p], "stat": name,
                       "mean": values[:, p, k].mean(), "sd": values[:, p, k].std()}
                row.update({f"q{round(qq * 100)}": q[j, p, k] for j, qq in enumerate(quantiles)})
                rows.append(row)
        return pd.DataFrame(rows)


def _players(schedule: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    home = schedule["offense_side"].eq("home").to_numpy()[:, None]
    off, deff = schedule[OFF_COLS].to_numpy(np.int64), schedule[DEF_COLS].to_numpy(np.int64)
    home_ids = np.unique(np.where(home, off, deff))
    away_ids = np.unique(np.where(home, deff, off))
    ids = np.concatenate([home_ids, away_ids])
    return ids, np.array(["home"] * len(home_ids) + ["away"] * len(away_ids))


def simulate_game(schedule: pd.DataFrame, params: BundleProvider, n_sims: int, seed: int | None = None,
                  bins: GameStateBins | None = None, max_chances: int = 8) -> GameSimulation:
    """Simulate every possession in ``schedule`` for ``n_sims`` independent games.

    ``schedule`` has one row per possession in game order with columns
    ``offense_side`` ("home"/"away"), ``period``, ``off_1..off_5`` and
    ``def_1..def_5``. The score margin, and therefore the game state, evolves
    separately inside each simulated game.
    """
    bins = bins or GameStateBins()
    rng = np.random.default_rng(seed)
    ids, sides = _players(schedule)
    column = {int(pid): c for c, pid in enumerate(ids)}
    stats = np.zeros((n_sims, len(ids), len(STATS)), dtype=np.int16)
    score = np.zeros((n_sims, 2), dtype=np.int32)
    off_ids, def_ids = schedule[OFF_COLS].to_numpy(np.int64), schedule[DEF_COLS].to_numpy(np.int64)
    for row, (side, period) in enumerate(zip(schedule["offense_side"], schedule["period"], strict=True)):
        off = params.offense_bundle(tuple(int(x) for x in off_ids[row]))
        deff = params.defense_bundle(tuple(int(x) for x in def_ids[row]))
        o = 0 if side == "home" else 1
        state = state_index(score[:, o] - score[:, 1 - o], np.full(n_sims, period), bins)
        out = simulate_possession(off, deff, np.atleast_1d(state), rng, max_chances)
        cols = [column[int(p)] for p in np.concatenate([off.ids, deff.ids])]
        stats[:, cols] += out.stats
        score[:, o] += out.points
    return GameSimulation(player_ids=ids, player_side=sides, stats=stats, score=score)
