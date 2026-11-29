"""Garbage time from the PBP score path, and how hard each team and player gets pulled.

Per game: the fourth-quarter intervals that count as garbage time, each
player's seconds inside them, and "minutes lost": the garbage minutes a player
would have logged at his competitive-time share, minus what he logged.

As of each game (earlier games only): the league blowout rate by spread band,
the team's blowout frequency, the team's core-player pull rate (lost / expected
garbage seconds: 1 is fully pulled, 0 plays through), and each player's
garbage-time court share against his competitive-time share.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from minutes_gbm.config import (
    BLOWOUT_HALF_LIFE_GAMES,
    GARBAGE_LATE_MARGIN,
    GARBAGE_LATE_SECONDS,
    GARBAGE_MARGIN,
    PULL_PRIOR_MINUTES,
    SPREAD_BIN_EDGES,
    SPREAD_PRIOR_GAMES,
)

PERIOD_CS = 72000
FOURTH = 4
LINEUP_COLUMNS = ("p1", "p2", "p3", "p4", "p5")


@dataclass(frozen=True)
class BlowoutSettings:
    margin: int = GARBAGE_MARGIN
    late_margin: int = GARBAGE_LATE_MARGIN
    late_seconds: int = GARBAGE_LATE_SECONDS
    half_life_games: float | None = BLOWOUT_HALF_LIFE_GAMES
    pull_prior_minutes: float = PULL_PRIOR_MINUTES
    spread_edges: tuple[float, ...] = SPREAD_BIN_EDGES
    spread_prior_games: float = SPREAD_PRIOR_GAMES
    # A player whose competitive-time share is at least this is a core player for the team pull rate.
    core_share: float = 0.5


def decay_factor(half_life: float | None) -> float:
    return 1.0 if half_life is None else 0.5 ** (1.0 / half_life)


def garbage_intervals(margins: pd.DataFrame, settings: BlowoutSettings = BlowoutSettings()) -> list[tuple[int, int, int]]:
    """Fourth-quarter (period, start_cs, end_cs) intervals of garbage time.

    `margins` holds (period, elapsed_cs, margin) after each scoring change, in
    game order. The margin is constant until the next change and carries
    across period boundaries.
    """
    if margins.empty:
        return []
    ordered = margins.sort_values(["period", "elapsed_cs"], kind="stable")
    before = ordered[ordered["period"] < FOURTH]
    start_margin = int(before["margin"].iloc[-1]) if len(before) else 0
    fourth = ordered[ordered["period"].eq(FOURTH)].drop_duplicates("elapsed_cs", keep="last")
    late_cs = PERIOD_CS - settings.late_seconds * 100
    changes = dict(zip(fourth["elapsed_cs"].astype(int), fourth["margin"].astype(int), strict=True))
    breaks = sorted({0, late_cs, PERIOD_CS, *[t for t in changes if 0 <= t < PERIOD_CS]})
    current = changes.get(0, start_margin)
    intervals: list[tuple[int, int, int]] = []
    for start, end in zip(breaks[:-1], breaks[1:], strict=True):
        current = changes.get(start, current)
        size = abs(current)
        if size >= settings.margin or (start >= late_cs and size >= settings.late_margin):
            if intervals and intervals[-1][2] == start:
                intervals[-1] = (FOURTH, intervals[-1][1], end)
            else:
                intervals.append((FOURTH, start, end))
    return intervals


def garbage_exposure(segments: pd.DataFrame, intervals: list[tuple[int, int, int]]) -> tuple[pd.DataFrame, float, float]:
    """Per-player on-court and garbage seconds for one team-game, plus team garbage and game seconds."""
    start = segments["start_cs"].to_numpy(dtype=np.int64)
    end = segments["end_cs"].to_numpy(dtype=np.int64)
    period = segments["period"].to_numpy(dtype=np.int64)
    overlap = np.zeros(len(segments), dtype=float)
    for interval_period, low, high in intervals:
        same = period == interval_period
        overlap += np.where(same, np.clip(np.minimum(end, high) - np.maximum(start, low), 0, None), 0)
    duration = (end - start).astype(float)
    players = segments.loc[:, list(LINEUP_COLUMNS)].to_numpy(dtype=np.int64)
    long = pd.DataFrame(
        {
            "player_id": players.ravel(),
            "on_s": np.repeat(duration / 100.0, players.shape[1]),
            "garbage_on_s": np.repeat(overlap / 100.0, players.shape[1]),
        }
    )
    exposure = long.groupby("player_id", sort=True, as_index=False).sum()
    return exposure, float(overlap.sum() / 100.0), float(duration.sum() / 100.0)


def minutes_lost(on_s, garbage_on_s, game_s, garbage_s):
    """Garbage minutes at the player's competitive-time share, minus garbage minutes played."""
    on_s, garbage_on_s, game_s, garbage_s = (np.asarray(value, dtype=float) for value in (on_s, garbage_on_s, game_s, garbage_s))
    competitive = np.where(garbage_s > 0, game_s - garbage_s, np.nan)
    share = np.divide(on_s - garbage_on_s, competitive, out=np.zeros_like(on_s * 1.0), where=np.isfinite(competitive) & (competitive > 0))
    lost = np.where(garbage_s > 0, (share * garbage_s - garbage_on_s) / 60.0, 0.0)
    return float(lost) if lost.ndim == 0 else lost


def spread_band(abs_spread: pd.Series, edges: tuple[float, ...]) -> pd.Series:
    values = pd.to_numeric(abs_spread, errors="coerce")
    band = np.searchsorted(np.asarray(edges[1:], dtype=float), values.to_numpy(dtype=float), side="right").astype(float)
    return pd.Series(np.where(values.isna(), np.nan, band), index=abs_spread.index)


def _spread_rates(team_games: pd.DataFrame, settings: BlowoutSettings) -> pd.DataFrame:
    """League blowout rate and mean garbage minutes per spread band, from strictly earlier dates."""
    frame = team_games[["team_id", "game_id", "game_date", "abs_spread", "garbage_s"]].copy()
    frame["band"] = spread_band(frame["abs_spread"], settings.spread_edges)
    known = frame[frame["garbage_s"].notna() & frame["band"].notna()].copy()
    known["blow"] = known["garbage_s"].gt(0).astype(float)
    known["garbage_min"] = known["garbage_s"] / 60.0
    dates = pd.DatetimeIndex(sorted(frame["game_date"].unique()))
    bands = range(len(settings.spread_edges))
    daily = known.groupby(["game_date", "band"]).agg(n=("blow", "size"), blow=("blow", "sum"), gmin=("garbage_min", "sum"))
    daily = daily.unstack("band").reindex(dates).fillna(0.0)
    prior = daily.cumsum().shift(1).fillna(0.0)
    n_all = sum(prior[("n", b)] for b in bands if ("n", b) in prior)
    blow_all = sum(prior[("blow", b)] for b in bands if ("blow", b) in prior)
    gmin_all = sum(prior[("gmin", b)] for b in bands if ("gmin", b) in prior)
    rate_all = blow_all / n_all.replace(0, np.nan)
    gmin_mean_all = gmin_all / blow_all.replace(0, np.nan)
    k = settings.spread_prior_games
    rows = []
    for band in bands:
        n = prior[("n", band)] if ("n", band) in prior else 0.0 * n_all
        blow = prior[("blow", band)] if ("blow", band) in prior else 0.0 * n_all
        gmin = prior[("gmin", band)] if ("gmin", band) in prior else 0.0 * n_all
        rows.append(
            pd.DataFrame(
                {
                    "game_date": dates,
                    "band": float(band),
                    "p_blowout_spread": ((blow + k * rate_all) / (n + k)).to_numpy(),
                    "exp_garbage_min_spread": ((gmin + k * gmin_mean_all) / (blow + k)).to_numpy(),
                }
            )
        )
    table = pd.concat(rows, ignore_index=True)
    out = frame.merge(table, on=["game_date", "band"], how="left")
    return out[["team_id", "game_id", "p_blowout_spread", "exp_garbage_min_spread"]]


def blowout_features(team_games: pd.DataFrame, player_games: pd.DataFrame, settings: BlowoutSettings = BlowoutSettings()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-game blowout features for every team-game and player-game row.

    `team_games`: team_id, game_id, game_date, abs_spread, garbage_s, game_s.
    `player_games`: team_id, game_id, player_id, on_s, garbage_on_s.
    Unknown garbage (NaN) means the row is scored but does not update any state.
    """
    lam = decay_factor(settings.half_life_games)
    order = team_games.sort_values(["game_date", "game_id", "team_id"], kind="mergesort").reset_index(drop=True)
    by_game = {key: part for key, part in player_games.groupby(["team_id", "game_id"], sort=False)}
    team_state: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(4))  # weight, blowouts, lost, expected
    # competitive on, competitive total, garbage on, garbage total (seconds)
    player_state: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(4))
    league = np.zeros(2)
    pending = np.zeros(2)
    current_date = None
    k_seconds = settings.pull_prior_minutes * 60.0
    team_rows, player_rows = [], []
    for game in order.itertuples(index=False):
        if game.game_date != current_date:
            league += pending
            pending = np.zeros(2)
            current_date = game.game_date
        team_id = int(game.team_id)
        state = team_state[team_id]
        league_pull = league[0] / league[1] if league[1] > 0 else np.nan
        team_rate = state[1] / state[0] if state[0] > 0 else np.nan
        team_pull = state[2] / state[3] if state[3] > 0 else league_pull
        team_rows.append({"team_id": team_id, "game_id": game.game_id, "game_date": game.game_date, "team_blowout_rate": team_rate, "team_pull_rate": team_pull})
        players = by_game.get((team_id, game.game_id))
        if players is None:
            continue
        for player_id in players["player_id"].astype(int):
            garbage = _player_garbage(player_state[player_id], team_pull, k_seconds)
            player_rows.append({"team_id": team_id, "game_id": game.game_id, "player_id": player_id, **garbage})
        garbage_s = float(game.garbage_s)
        competitive = float(game.game_s) - garbage_s
        if not np.isfinite(garbage_s) or competitive <= 0:
            continue
        state[:] *= lam
        state[0] += 1.0
        state[1] += float(garbage_s > 0)
        on = players["on_s"].to_numpy(dtype=float)
        garbage_on = players["garbage_on_s"].to_numpy(dtype=float)
        valid = np.isfinite(on) & np.isfinite(garbage_on)
        share = (on - garbage_on) / competitive
        for player_id, player_on, player_garbage, ok in zip(players["player_id"], on, garbage_on, valid, strict=True):
            if ok:
                player = player_state[int(player_id)]
                player *= lam
                player += (player_on - player_garbage, competitive, player_garbage, garbage_s)
        if garbage_s <= 0:
            continue
        expected = share * garbage_s
        lost = expected - garbage_on
        core = valid & (share >= settings.core_share)
        state[2] += lost[core].sum()
        state[3] += expected[core].sum()
        pending += np.array([lost[core].sum(), expected[core].sum()])
    team_feats = pd.DataFrame(team_rows).merge(_spread_rates(order, settings), on=["team_id", "game_id"], how="left")
    player_feats = pd.DataFrame(player_rows, columns=["team_id", "game_id", "player_id", *PLAYER_GARBAGE_COLUMNS])
    return team_feats, player_feats


PLAYER_GARBAGE_COLUMNS = ("player_garbage_share", "player_garbage_gap", "player_garbage_exposure_min")


def _player_garbage(state: np.ndarray, team_pull: float, k_seconds: float) -> dict[str, float]:
    """Share of garbage time on court, shrunk toward the competitive share scaled by the team's pull.

    The gap (competitive share minus garbage share) is the fraction of garbage
    time the player gives up, bounded in [-1, 1] for every role.
    """
    comp_on, comp_total, garbage_on, garbage_total = state
    comp_share = comp_on / comp_total if comp_total > 0 else np.nan
    prior = comp_share * (1.0 - team_pull) if np.isfinite(team_pull) else comp_share
    if np.isfinite(prior):
        prior = float(np.clip(prior, 0.0, 1.0))
        garbage_share = (garbage_on + k_seconds * prior) / (garbage_total + k_seconds)
    else:
        garbage_share = garbage_on / garbage_total if garbage_total > 0 else np.nan
    return {"player_garbage_share": garbage_share, "player_garbage_gap": comp_share - garbage_share, "player_garbage_exposure_min": garbage_total / 60.0}
