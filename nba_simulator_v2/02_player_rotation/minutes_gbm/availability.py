"""Tonight's teammate availability and the minutes it frees up.

A candidate is anyone who appeared for the team in one of its previous
`lookback_games` games, plus anyone available tonight. A candidate is out when
he is not available tonight. Historically "available" is "has a box row",
because the repo has no inactive lists. Live, it comes from the injury report.
A candidate whose latest appearance on or before tonight is for another team
has been traded and is not counted as out.

Every feature for game g uses candidate stats and pair history from games
before g. Tonight's availability is the only same-game input, and only for
key players: whether a reserve gets a box row depends on garbage time, so a
count of everyone who appeared tonight would leak the game script.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from minutes_gbm.config import (
    KEY_MINUTES,
    PAIR_HALF_LIFE_GAMES,
    PAIR_PRIOR_SECONDS,
    ROSTER_LOOKBACK_GAMES,
    WOWY_SHRINK_GAMES,
)
from minutes_gbm.lineups import PairGame, PairState

STAT_WINDOW = 10

AVAILABILITY_FEATURES: tuple[str, ...] = (
    "n_key_out",
    "vacated_minutes",
    "vacated_fresh_minutes",
    "vacated_usage",
    "vacated_starters",
    "vacated_same_pos_minutes",
    "wowy_delta",
    "wowy_games_without",
    "absorb_minutes",
    "returning_minutes",
    "absorb_returning_minutes",
    "own_missed_streak",
    "n_key_available",
)


@dataclass(frozen=True)
class AvailabilitySettings:
    shrink_games: float = WOWY_SHRINK_GAMES
    half_life_games: float | None = PAIR_HALF_LIFE_GAMES
    pair_prior_seconds: float = PAIR_PRIOR_SECONDS


def _player_history(box: pd.DataFrame) -> pd.DataFrame:
    """Post-game rolling stats of each appearance. Joined to later games only."""
    played = box[box["minutes"].notna()].sort_values(["player_id", "game_date", "game_id"], kind="mergesort").copy()
    grouped = played.groupby("player_id", sort=False)
    played["mean_min_10"] = grouped["minutes"].transform(lambda s: s.rolling(STAT_WINDOW, min_periods=1).mean())
    played["start_rate_10"] = grouped["starter"].transform(lambda s: s.astype(float).rolling(STAT_WINDOW, min_periods=1).mean())
    played["usg_10"] = grouped["usg_pct"].transform(lambda s: s.rolling(STAT_WINDOW, min_periods=1).mean())
    played["pos_last"] = played["pos_group"]
    return played[["player_id", "game_date", "mean_min_10", "start_rate_10", "usg_10", "pos_last"]]


def build_candidates(box: pd.DataFrame, lookback_games: int = ROSTER_LOOKBACK_GAMES, key_minutes: float = KEY_MINUTES) -> pd.DataFrame:
    """One row per (team-game, candidate). `box` rows with NaN minutes are available but not yet played."""
    games = (
        box.groupby(["team_id", "game_id"], sort=False)
        .agg(game_date=("game_date", "min"), season=("season", "first"))
        .reset_index()
        .sort_values(["team_id", "game_date", "game_id"], kind="mergesort")
    )
    present_sets = box.groupby(["team_id", "game_id"], sort=False)["player_id"].agg(lambda ids: frozenset(int(i) for i in ids))
    rows = []
    for team_id, team_games in games.groupby("team_id", sort=False):
        window: deque[frozenset[int]] = deque(maxlen=lookback_games)
        last_present: dict[int, int] = {}
        for index, game in enumerate(team_games.itertuples(index=False)):
            tonight = present_sets[(team_id, game.game_id)]
            recent = frozenset().union(*window) if window else frozenset()
            for player in sorted(recent | tonight):
                seen = last_present.get(player)
                rows.append(
                    {
                        "season": game.season,
                        "team_id": int(team_id),
                        "game_id": game.game_id,
                        "game_date": game.game_date,
                        "player_id": player,
                        "present": player in tonight,
                        "in_lookback": player in recent,
                        "missed_streak": 0 if seen is None else index - seen - 1,
                    }
                )
            for player in tonight:
                last_present[player] = index
            window.append(tonight)
    candidates = pd.DataFrame(rows)
    outcomes = box[["team_id", "game_id", "player_id", "minutes", "starter", "pos_group"]]
    candidates = candidates.merge(outcomes, on=["team_id", "game_id", "player_id"], how="left")
    history = _player_history(box)
    left = candidates.sort_values(["game_date", "player_id"], kind="mergesort")
    right = history.sort_values(["game_date", "player_id"], kind="mergesort")
    merged = pd.merge_asof(left, right, on="game_date", by="player_id", direction="backward", allow_exact_matches=False)
    merged["pos_group"] = merged["pos_group"].where(merged["pos_group"].notna(), merged["pos_last"])
    merged = _drop_traded(merged, box)
    merged["key"] = merged["in_lookback"] & merged["mean_min_10"].ge(key_minutes)
    return merged.drop(columns=["pos_last"]).sort_values(["team_id", "game_date", "game_id", "player_id"], kind="mergesort").reset_index(drop=True)


def _drop_traded(candidates: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Absent candidates whose latest team, as of tonight, is another team."""
    appearances = box[["player_id", "game_date", "team_id"]].rename(columns={"team_id": "latest_team"})
    appearances = appearances.sort_values(["game_date", "player_id"], kind="mergesort").drop_duplicates(["player_id", "game_date"], keep="last")
    left = candidates.sort_values(["game_date", "player_id"], kind="mergesort")
    merged = pd.merge_asof(left, appearances, on="game_date", by="player_id", direction="backward", allow_exact_matches=True)
    traded = ~merged["present"] & merged["latest_team"].notna() & merged["latest_team"].ne(merged["team_id"])
    return merged.loc[~traded].drop(columns=["latest_team"])


class _Decayed:
    """Sums keyed by pair that decay by team-game count, applied lazily when touched."""

    def __init__(self, factor: float, width: int) -> None:
        self.factor = factor
        self.width = width
        self.values: dict[tuple[int, int], np.ndarray] = {}
        self.stamp: dict[tuple[int, int], int] = {}

    def get(self, key: tuple[int, int], now: int) -> np.ndarray:
        value = self.values.get(key)
        if value is None:
            return np.zeros(self.width)
        if self.factor != 1.0:
            return value * self.factor ** (now - self.stamp[key])
        return value

    def add(self, key: tuple[int, int], now: int, delta: np.ndarray) -> None:
        self.values[key] = self.get(key, now) + delta
        self.stamp[key] = now


def availability_features(
    candidates: pd.DataFrame,
    pair_games: dict[tuple[str, int], PairGame],
    settings: AvailabilitySettings = AvailabilitySettings(),
) -> pd.DataFrame:
    """Features for every present candidate. Rows with NaN minutes are scored but do not update history."""
    factor = 1.0 if settings.half_life_games is None else 0.5 ** (1.0 / settings.half_life_games)
    out = []
    ordered = candidates.sort_values(["team_id", "game_date", "game_id", "player_id"], kind="mergesort")
    for team_id, team_rows in ordered.groupby("team_id", sort=False):
        wowy = _Decayed(factor, 4)  # n_with, minutes_with, n_without, minutes_without
        pairs = PairState(prior_seconds=settings.pair_prior_seconds)
        for now, (game_id, game) in enumerate(team_rows.groupby("game_id", sort=False)):
            present = game[game["present"]]
            key_out = game[~game["present"] & game["key"]]
            returning = present[present["key"] & present["missed_streak"].ge(1)]
            n_key_available = int(present["key"].sum())
            for row in present.itertuples(index=False):
                out.append(_row_features(row, key_out, returning, wowy, pairs, now, settings, n_key_available))
            _update_wowy(wowy, present, game[game["key"]], now)
            pair_game = pair_games.get((game_id, int(team_id)))
            if pair_game is not None:
                pairs.decay(factor)
                pairs.update(pair_game)
    columns = ["team_id", "game_id", "game_date", "player_id", *AVAILABILITY_FEATURES]
    return pd.DataFrame(out, columns=columns)


def _row_features(row, key_out, returning, wowy, pairs, now, settings, n_key_available) -> dict:
    player = int(row.player_id)
    minutes_out = key_out["mean_min_10"].to_numpy(dtype=float)
    absorb, wowy_delta, wowy_without = [], 0.0, 0.0
    for teammate, teammate_minutes in zip(key_out["player_id"], minutes_out, strict=True):
        n_with, sum_with, n_without, sum_without = wowy.get((player, int(teammate)), now)
        if n_with > 0 and n_without > 0:
            delta = sum_without / n_without - sum_with / n_with
            wowy_delta += delta * n_without / (n_without + settings.shrink_games)
        wowy_without += n_without
        share = pairs.absorb_share(player, int(teammate))
        if np.isfinite(share):
            absorb.append(share * teammate_minutes)
    back = returning[returning["player_id"].ne(player)]
    absorb_back = [pairs.absorb_share(player, int(t)) * m for t, m in zip(back["player_id"], back["mean_min_10"], strict=True)]
    absorb_back = [value for value in absorb_back if np.isfinite(value)]
    same_pos = key_out["pos_group"].eq(row.pos_group).to_numpy() if isinstance(row.pos_group, str) else np.zeros(len(key_out), dtype=bool)
    usage = key_out["usg_10"].to_numpy(dtype=float) * minutes_out / 48.0
    return {
        "team_id": int(row.team_id),
        "game_id": row.game_id,
        "game_date": row.game_date,
        "player_id": player,
        "n_key_out": int(len(key_out)),
        "vacated_minutes": float(minutes_out.sum()),
        "vacated_fresh_minutes": float(minutes_out[key_out["missed_streak"].to_numpy() == 0].sum()),
        "vacated_usage": float(np.nansum(usage)),
        "vacated_starters": float(key_out["start_rate_10"].ge(0.5).sum()),
        "vacated_same_pos_minutes": float(minutes_out[same_pos].sum()),
        "wowy_delta": float(wowy_delta),
        "wowy_games_without": float(wowy_without),
        "absorb_minutes": float(np.sum(absorb)) if absorb else (0.0 if len(key_out) == 0 else np.nan),
        "returning_minutes": float(back["mean_min_10"].sum()),
        "absorb_returning_minutes": float(np.sum(absorb_back)) if absorb_back else (0.0 if len(back) == 0 else np.nan),
        "own_missed_streak": float(row.missed_streak),
        "n_key_available": float(n_key_available),
    }


def _update_wowy(wowy: _Decayed, present: pd.DataFrame, key_rows: pd.DataFrame, now: int) -> None:
    played = present[present["minutes"].notna()]
    if played.empty or key_rows.empty:
        return
    for player, minutes in zip(played["player_id"], played["minutes"], strict=True):
        for teammate, there in zip(key_rows["player_id"], key_rows["present"], strict=True):
            if teammate == player:
                continue
            delta = np.array([1.0, minutes, 0.0, 0.0]) if there else np.array([0.0, 0.0, 1.0, minutes])
            wowy.add((int(player), int(teammate)), now, delta)
