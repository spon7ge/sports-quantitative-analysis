import bisect
from collections import Counter

import numpy as np
import pandas as pd
from game_simulation_engine.end_game.end_game import END_SECONDS, EndGamePolicy
from game_simulation_engine.minutes.blowout import (
    BLOWOUT_RATE,
    STARTER_CUT,
    blowout_shift,
)
from game_simulation_engine.minutes.overtime import (
    OT_MINUTES,
    overtime_period_minutes,
)

_FITTED = object()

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


def _playing(rotation):
    """Keep the coaching rotation. proj_min is 0 for everyone else on the sheet."""
    return rotation.loc[rotation["proj_min"].gt(0)]


def _team_id(rotation):
    """The rotation's team, from its team_id column. None without one."""
    if "team_id" not in rotation.columns:
        return None
    ids = pd.to_numeric(rotation["team_id"], errors="coerce").dropna()
    return None if ids.empty else int(ids.mode().iloc[0])


class _Team:
    """One simulation's minutes and box score. Scoring rates are redrawn each game."""

    def __init__(self, rotation, usage, scoring, assists, rebounds, before):
        self.rotation = rotation.copy()
        self.ids = list(rotation.index)
        self.projected = rotation["proj_min"].to_numpy(dtype=float)
        self.models = (usage, assists, rebounds)
        self.scoring = scoring
        self.rate_posterior = scoring.rate_posterior(self.ids, before)
        self.rates = None
        self.usage_rates = usage.rotation_rates(self.ids, before)
        self.assist_rates = assists.rotation_rates(self.ids, before)
        self.rebound_rates = rebounds.rotation_rates(self.ids, before)
        self.team_id = _team_id(rotation)
        self.defense_faced = {}
        self.set_minutes(self.projected)

    def draw_scoring(self, rng):
        """Beta make rates, Dirichlet mix, shooting shock and the opponent's defense."""
        drawn = self.scoring.draw_rates(
            self.rate_posterior, rng, defense=self.defense_faced
        )
        self.rates = [drawn[pid] for pid in self.ids]

    def set_minutes(self, minutes):
        """Weight usage, assists and rebounds by one simulation's regulation minutes."""
        self.minutes = np.asarray(minutes, dtype=float)
        self.ot_period = np.zeros_like(self.minutes)
        self._weight(self.minutes)

    def start_overtime(self):
        """Hand the floor to the overtime five for the rest of the game."""
        self.ot_period = overtime_period_minutes(self.minutes)
        self._weight(self.ot_period * 48 / OT_MINUTES)

    def _weight(self, minutes):
        """Play, assist and rebound weights for minutes on a 48-minute scale."""
        usage, assists, rebounds = self.models
        self.cum = usage.weight(self.usage_rates, minutes)
        self.assists = assists.weight(self.assist_rates, minutes)
        self.rebounders = rebounds.weight(self.rebound_rates, minutes)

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
        pace_sd=4.0,
        seed=None,
        blowout_rate=BLOWOUT_RATE,
        blowout_cut=STARTER_CUT,
        end_game=_FITTED,
    ):
        """
        usage, scoring, assists, rebounds: simulator component models
        minutes_distribution: out-of-sample minute residual sampler
        pace_sd: game-to-game standard deviation of possessions
        blowout_rate, blowout_cut: share of games decided by 21+ points and the
            starter minutes lost in them, from minutes.blowout. Rate 0 turns it off.
        end_game: EndGamePolicy for the last two minutes of regulation and of
            each overtime. Defaults to the shipped fit; None plays them like
            the rest of the game.
        """
        if end_game is _FITTED:
            end_game = EndGamePolicy.load()
        self.end_game = end_game
        self.usage = usage
        self.scoring = scoring
        self.assists = assists
        self.rebounds = rebounds
        self.minutes_distribution = minutes_distribution
        self.pace_sd = pace_sd
        self.blowout_rate = blowout_rate
        self.blowout_cut = blowout_cut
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
            and starter columns. A team_id column lets each offense shoot
            against the other team's zone defense; without it shots are unadjusted.
        pace: expected possessions per team over 48 minutes, such as the value
            from Possessions.expected(home, away, before)
        before: game date, so the models only use earlier games
        sample_minutes: optional function(side, player_ids, projected, rng)
            returning one simulation's minutes in player_ids order. The default
            draws from minutes_distribution and applies the blowout shift; a
            custom function's minutes are used as returned. Players with no
            projected minutes are left out of every later layer.
        Returns (players, games): player-simulation and game-simulation rows.
        """
        models = (self.usage, self.scoring, self.assists, self.rebounds)
        home = _Team(_playing(home_minutes), *models, before)
        away = _Team(_playing(away_minutes), *models, before)
        home.defense_faced = self.scoring.defense(away.team_id, before)
        away.defense_faced = self.scoring.defense(home.team_id, before)
        constants = self.rebounds.league_constants(before)

        players, games = [], []
        for sim in range(n):
            # A blowout is a property of the game, so both benches empty together.
            blowout = self.blowout_rate > 0 and self.rng.random() < self.blowout_rate
            for side, team in (("home", home), ("away", away)):
                team.set_minutes(
                    self._draw_minutes(side, team, sample_minutes, blowout)
                )
            # Independent Betas fatten each player's game. The shared shock is
            # what makes teammates hot or cold together, which over/under and
            # same-game prices need. Draw once per game, not once per play.
            home.draw_scoring(self.rng)
            away.draw_scoring(self.rng)
            self._match(home, away, constants)
            ot = self._game(home, away, pace, constants)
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
                        "min": m,
                        **box,
                    }
                    for pid, m, box in zip(
                        team.ids,
                        (team.minutes + ot * team.ot_period).tolist(),
                        team.box,
                    )
                ]
            games.append(game)

        columns = ["sim", "team", "player_id", "min", *STATS]
        players = pd.DataFrame(players).reindex(columns=columns)
        players[STATS] = players[STATS].fillna(0).astype(int)
        players["reb"] = players["oreb"] + players["dreb"]
        return players, pd.DataFrame(games)

    def _draw_minutes(self, side, team, sample_minutes, blowout):
        """One simulation's minutes in team.ids order."""
        if sample_minutes is not None:
            drawn = sample_minutes(side, team.ids, team.projected, self.rng)
            return np.asarray(drawn, dtype=float)
        drawn = self.minutes_distribution.sample(team.rotation, self.rng)
        drawn = drawn.reindex(team.ids).to_numpy(dtype=float)
        if self.blowout_rate <= 0:
            return drawn
        return blowout_shift(
            drawn,
            team.rotation["starter"].to_numpy(dtype=bool),
            blowout,
            cut=self.blowout_cut,
            rate=self.blowout_rate,
        )

    def _match(self, home, away, constants):
        """Offensive rebound chances for each side's misses."""
        home.on_miss = self.rebounds.combine(
            home.rebounders, away.rebounders, constants
        )
        away.on_miss = self.rebounds.combine(
            away.rebounders, home.rebounders, constants
        )

    def _game(self, home, away, pace, constants):
        """Play one game, overtime included. Returns the number of overtimes."""
        home.reset()
        away.reset()
        first, second = (home, away) if self.rng.random() < 0.5 else (away, home)
        n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
        period_seconds = 48 * 60
        ot = 0
        while True:
            end = END_SECONDS if self.end_game is not None else 0
            # Possessions are paced per 48 minutes; the final two are on a clock.
            paced = int(round(n_poss * (period_seconds - end) / 2880))
            for _ in range(paced if end else max(1, paced)):
                self._possession(first, second)
                self._possession(second, first)
            if end:
                self._end_phase(first, second, end)
            if home.pts != away.pts:
                return ot
            if ot == 0:
                home.start_overtime()
                away.start_overtime()
                self._match(home, away, constants)
            ot += 1
            n_poss = pace
            period_seconds = OT_MINUTES * 60

    def _end_phase(self, offense, defense, seconds):
        """The last `seconds` of a period, one EndGamePolicy lookup per possession.

        The trailing team fouls a leader before he can shoot, a leader runs
        clock, and a team down late forces threes. A foul stops the clock, so
        the team behind gets extra possessions to catch up.
        """
        clock = float(seconds)
        while clock > 0:
            margin = offense.pts - defense.pts
            p_foul, open_seconds, p_three = self.end_game.lookup(margin, clock)
            if self.rng.random() < p_foul:
                clock -= self.end_game.foul_seconds
                self._possession(offense, defense, play="foul")
            else:
                clock -= open_seconds
                forced = self.rng.random() < self.end_game.force_three(p_three)
                self._possession(
                    offense,
                    defense,
                    play="three" if forced else None,
                    shift=self.end_game.shot_shift(max(clock, 0.0)),
                )
            offense, defense = defense, offense

    def _possession(self, offense, defense, play=None, shift=None):
        """Plays until the offense scores, turns it over, or the defense rebounds.

        play: "foul" opens with a two-shot trip, "three" with a three-point
        attempt. Plays after an offensive rebound are ordinary.
        shift: (two-point, three-point) logit make shift for every shot, such
        as a contested shot at the buzzer.
        """
        offense.poss += 1
        while True:
            i = offense.pick(self.rng)
            r = offense.rates[i]
            if shift is not None:
                r = self.scoring.shifted_rates(r, *shift)
            if play == "foul":
                outcome, shot, stats = self.scoring.simulate_free_throws(r, self.rng)
            else:
                outcome, shot, stats = self.scoring.simulate_play(
                    r, self.rng, three=play == "three"
                )
            play = None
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
