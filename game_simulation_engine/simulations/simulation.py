import bisect
from collections import Counter

import numpy as np
import pandas as pd

STATS = [
    "pts",
    "fga",
    "fgm",
    "fg3a",
    "fg3m",
    "fta",
    "ftm",
    "tov",
    "ast",
    "oreb",
    "dreb",
    "reb",
]
OT_MINUTES = 5


def _playing(rotation):
    """Keep the coaching rotation. proj_min is 0 for everyone else on the sheet."""
    return rotation.loc[rotation["proj_min"].gt(0)]


class _Team:
    """Fixed player rates, one simulation's minutes, and its box score."""

    def __init__(self, rotation, usage, scoring, assists, rebounds, before):
        self.rotation = rotation.copy()
        self.ids = list(rotation.index)
        self.projected = rotation["proj_min"].to_numpy(dtype=float)
        self.models = (usage, assists, rebounds)

        rates = scoring.for_rotation(self.ids, before)
        self.rates = [rates[pid] for pid in self.ids]
        self.usage_rates = usage.rotation_rates(self.ids, before)
        self.assist_rates = assists.rotation_rates(self.ids, before)
        self.rebound_rates = rebounds.rotation_rates(self.ids, before)
        self.set_minutes(self.projected)

    def set_minutes(self, minutes):
        """Weight the fixed rates by one simulation's minutes, in self.ids order."""
        usage, assists, rebounds = self.models
        self.minutes = np.asarray(minutes, dtype=float)
        self.cum = usage.weight(self.usage_rates, self.minutes)
        self.assists = assists.weight(self.assist_rates, self.minutes)
        self.rebounders = rebounds.weight(self.rebound_rates, self.minutes)

    def reset(self):
        self.box: list[Counter[str]] = [Counter() for _ in self.ids]
        self.pts = self.poss = self.oreb = self.dreb = 0

    def pick(self, rng):
        """Index of the player who uses the next play."""
        return bisect.bisect(self.cum, rng.random())


class SimulateGame:
    """Monte Carlo simulation of a matchup, one possession at a time."""

    def __init__(
        self,
        usage,
        scoring,
        assists,
        rebounds,
        minutes_distribution,
        pace_sd=4.5,
        seed=None,
    ):
        """
        usage, scoring, assists, rebounds: simulator component models
        minutes_distribution: out-of-sample minute residual sampler
        pace_sd: game-to-game standard deviation of possessions
        """
        self.usage = usage
        self.scoring = scoring
        self.assists = assists
        self.rebounds = rebounds
        self.minutes_distribution = minutes_distribution
        self.pace_sd = pace_sd
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        home_minutes,
        away_minutes,
        pace,
        n=10_000,
        before=None,
        sample_minutes=None,
    ):
        """
        Simulate one matchup n times.
        home_minutes, away_minutes: Rotations output DataFrames with proj_min
            and starter columns
        pace: expected possessions per team over 48 minutes, such as the value
            from Possessions.expected(home, away, before)
        before: game date, so the models only use earlier games
        sample_minutes: optional function(side, player_ids, projected, rng)
            returning one simulation's minutes in player_ids order. The default
            draws from minutes_distribution. Players with no projected minutes
            are left out of every later layer.
        Returns (players, games): player-simulation and game-simulation rows.
        """
        models = (self.usage, self.scoring, self.assists, self.rebounds)
        home = _Team(_playing(home_minutes), *models, before)
        away = _Team(_playing(away_minutes), *models, before)
        constants = self.rebounds.league_constants(before)

        players, games = [], []
        for sim in range(n):
            for side, team in (("home", home), ("away", away)):
                team.set_minutes(self._draw_minutes(side, team, sample_minutes))
            self._match(home, away, constants)
            ot = self._game(home, away, pace)
            scale = (48 + OT_MINUTES * ot) / 48
            game = {"sim": sim, "ot": ot}
            for side, team in (("home", home), ("away", away)):
                game |= {
                    f"{side}_{key}": getattr(team, key)
                    for key in ("pts", "poss", "oreb", "dreb")
                }
                players += [
                    {
                        "sim": sim,
                        "team": side,
                        "player_id": pid,
                        "min": m * scale,
                        **box,
                    }
                    for pid, m, box in zip(team.ids, team.minutes.tolist(), team.box)
                ]
            games.append(game)

        columns = ["sim", "team", "player_id", "min", *STATS]
        players = pd.DataFrame(players).reindex(columns=columns)
        players[STATS] = players[STATS].fillna(0).astype(int)
        players["reb"] = players["oreb"] + players["dreb"]
        return players, pd.DataFrame(games)

    def _draw_minutes(self, side, team, sample_minutes):
        """One simulation's minutes in team.ids order."""
        if sample_minutes is not None:
            drawn = sample_minutes(side, team.ids, team.projected, self.rng)
            return np.asarray(drawn, dtype=float)
        drawn = self.minutes_distribution.sample(team.rotation, self.rng)
        return drawn.reindex(team.ids).to_numpy(dtype=float)

    def _match(self, home, away, constants):
        """Offensive rebound chances for each side's misses."""
        home.on_miss = self.rebounds.combine(
            home.rebounders, away.rebounders, constants
        )
        away.on_miss = self.rebounds.combine(
            away.rebounders, home.rebounders, constants
        )

    def _game(self, home, away, pace):
        """Play one game, overtime included. Returns the number of overtimes."""
        home.reset()
        away.reset()
        first, second = (home, away) if self.rng.random() < 0.5 else (away, home)
        n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
        ot = 0
        while True:
            for _ in range(n_poss):
                self._possession(first, second)
                self._possession(second, first)
            if home.pts != away.pts:
                return ot
            ot += 1
            n_poss = max(1, int(round(pace * OT_MINUTES / 48)))

    def _possession(self, offense, defense):
        """Plays until the offense scores, turns it over, or the defense rebounds."""
        offense.poss += 1
        while True:
            i = offense.pick(self.rng)
            outcome, shot, stats = self.scoring.simulate_play(
                offense.rates[i], self.rng
            )
            offense.box[i].update(stats)
            offense.pts += stats.get("pts", 0)
            if outcome == "made":
                passer = self.assists.simulate_assist(
                    offense.assists[i], shot, self.rng
                )
                if passer is not None:
                    offense.box[passer]["ast"] += 1
            if outcome not in ("missed", "ft_missed"):
                return
            miss = "ft" if outcome == "ft_missed" else shot
            offensive, rebounder = self.rebounds.simulate_rebound(
                offense.on_miss, miss, self.rng
            )
            if offensive:
                offense.oreb += 1
                if rebounder is not None:
                    offense.box[rebounder]["oreb"] += 1
            else:
                defense.dreb += 1
                if rebounder is not None:
                    defense.box[rebounder]["dreb"] += 1
                return
