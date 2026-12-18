import bisect
from collections import Counter

import numpy as np
import pandas as pd
from game_simulation_engine.end_game.end_game import END_SECONDS, EndGamePolicy
from game_simulation_engine.minutes.blowout import (
    BLOWOUT_LEAD,
    BLOWOUT_RATE,
    STARTER_CUT,
    blowout_shift,
)
from game_simulation_engine.minutes.overtime import (
    OT_MINUTES,
    overtime_period_minutes,
)
from game_simulation_engine.scoring.scoring import POINTS

_FITTED = object()
# Logit make-rate pull per point of margin away from the expected score.
# Independent possessions make margins too wide; this couples the teams
# while leaving the mean total nearly unchanged. 0.008 put a 3-game,
# 2,000-sim 2026-27 diagnostic at margin SD 13.6, down from 17.6 with
# reversion off.
MARGIN_REVERSION = 0.008
# Home margin edge in points. Split across the two offenses so the total stays put.
HOME_COURT = 1.4
# Logit make-rate shift that moves one point of a team's expected score.
# With reversion on, 1.4 home-court points moved POR-IND mean margin by 1.43.
HOME_COURT_LOGIT_PER_POINT = 0.028
# Late fourth: last 6 minutes of regulation, as a share of paced possessions.
LATE_FOURTH = 0.875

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


def _finite(name, value):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _nonnegative(name, value):
    number = _finite(name, value)
    if number < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return number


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
        self.pts = self.poss = self.reg_poss = self.oreb = self.dreb = 0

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
        blowout_lead=BLOWOUT_LEAD,
        margin_reversion=MARGIN_REVERSION,
        home_court=HOME_COURT,
        end_game=_FITTED,
    ):
        """
        usage, scoring, assists, rebounds: simulator component models
        minutes_distribution: out-of-sample minute residual sampler
        pace_sd: game-to-game standard deviation of possessions
        blowout_rate, blowout_cut: league blowout rate used to center the
            minute shift, and the starter minutes lost in a blowout. Rate 0
            turns the shift off. The blowout itself is read from the simulated
            score, not drawn before tip.
        blowout_lead: point lead late in the fourth that starts a blowout
        margin_reversion: logit pull per point of margin away from the
            expected score path. 0 leaves possessions independent.
        home_court: points added to the home team's expected margin through a
            scoring-rate shift. 0 turns it off.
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
        self.pace_sd = _nonnegative("pace_sd", pace_sd)
        self.blowout_rate = _nonnegative("blowout_rate", blowout_rate)
        self.blowout_cut = _nonnegative("blowout_cut", blowout_cut)
        self.blowout_lead = _nonnegative("blowout_lead", blowout_lead)
        self.margin_reversion = _nonnegative("margin_reversion", margin_reversion)
        self.home_court = _finite("home_court", home_court)
        self.rng = np.random.default_rng(seed)
        self._expected_margin = 0.0
        self._pace_for_progress = 1.0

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
        home.is_home = True
        away.is_home = False
        home.defense_faced = self.scoring.defense(away.team_id, before)
        away.defense_faced = self.scoring.defense(home.team_id, before)
        constants = self.rebounds.league_constants(before)

        players, games = [], []
        for sim in range(n):
            for side, team in (("home", home), ("away", away)):
                team.set_minutes(
                    self._draw_minutes(side, team, sample_minutes)
                )
            # Independent Betas fatten each player's game. The shared shock is
            # what makes teammates hot or cold together, which over/under and
            # same-game prices need. Draw once per game, not once per play.
            home.draw_scoring(self.rng)
            away.draw_scoring(self.rng)
            self._apply_game_scoring(home, away)
            self._match(home, away, constants)
            ot, blowout = self._game(home, away, pace, constants)
            game = {"sim": sim, "ot": ot, "blowout": blowout}
            for side, team in (("home", home), ("away", away)):
                game |= {
                    f"{side}_{key}": getattr(team, key)
                    for key in ("pts", "poss", "reg_poss", "oreb", "dreb")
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

    def _draw_minutes(self, side, team, sample_minutes):
        """One simulation's minutes in team.ids order.

        Blowout minutes start on the close-game side of the centered shift.
        The game itself flips them if a late lead reaches blowout_lead.
        """
        team.starters = (
            team.rotation["starter"].to_numpy(dtype=bool)
            if "starter" in team.rotation.columns
            else np.zeros(len(team.ids), dtype=bool)
        )
        team.blowout_minutes = sample_minutes is None and self.blowout_rate > 0
        if sample_minutes is not None:
            drawn = sample_minutes(side, team.ids, team.projected, self.rng)
            team.base_minutes = np.asarray(drawn, dtype=float)
            return team.base_minutes
        drawn = self.minutes_distribution.sample(team.rotation, self.rng)
        drawn = drawn.reindex(team.ids).to_numpy(dtype=float)
        team.base_minutes = drawn
        if not team.blowout_minutes:
            return drawn
        return blowout_shift(
            drawn,
            team.starters,
            False,
            cut=self.blowout_cut,
            rate=self.blowout_rate,
        )

    def _apply_game_scoring(self, home, away):
        """Home-court make-rate split, then the expected margin used for reversion."""
        half = 0.5 * self.home_court * HOME_COURT_LOGIT_PER_POINT
        self._shift_team_rates(home, half)
        self._shift_team_rates(away, -half)
        # Home court is already in the shifted rates, so the play-point gap
        # is the reversion target. Adding home_court again would double-count it.
        self._expected_margin = 100.0 * (
            self._team_play_points(home) - self._team_play_points(away)
        )

    def _team_play_points(self, team):
        """Minutes-weighted expected points per play from the drawn rates."""
        weights = np.maximum(np.asarray(team.minutes, dtype=float), 0.0)
        if weights.sum() <= 0:
            weights = np.ones(len(team.rates), dtype=float)
        points = np.array([self._play_points(rates) for rates in team.rates])
        return float(np.average(points, weights=weights))

    def _play_points(self, rates):
        trips = (
            rates["ft_trip"] * (2.0 + rates.get("trip3_rate", 0.0)) * rates["ft_pct"]
        )
        shots = 0.0
        for shot in self.scoring.shots:
            make = rates[f"{shot}_pct"]
            shots += rates[shot] * make * (
                POINTS[shot] + rates.get("and1_rate", 0.0) * rates["ft_pct"]
            )
        return trips + shots

    def _margin_pull(self, offense, defense):
        """Logit shift that pulls the live margin toward the expected path."""
        if self.margin_reversion <= 0:
            return 0.0
        home_pts = offense.pts if offense.is_home else defense.pts
        away_pts = defense.pts if offense.is_home else offense.pts
        played = offense.poss + defense.poss
        progress = min(1.0, played / max(self._pace_for_progress, 1.0))
        target = self._expected_margin * progress
        gap = target - (home_pts - away_pts)
        signed = gap if offense.is_home else -gap
        return self.margin_reversion * signed

    def _shift_team_rates(self, team, shift):
        if shift == 0 or team.rates is None:
            return
        team.rates = [
            self.scoring.shifted_rates(rates, shift, shift) for rates in team.rates
        ]

    def _enter_blowout(self, home, away):
        """Both benches empty together once the simulated lead is a blowout."""
        for team in (home, away):
            if not team.blowout_minutes:
                continue
            team.set_minutes(
                blowout_shift(
                    team.base_minutes,
                    team.starters,
                    True,
                    cut=self.blowout_cut,
                    rate=self.blowout_rate,
                )
            )

    def _maybe_blowout(self, home, away, blowout, late_enough):
        if blowout or not late_enough or self.blowout_rate <= 0:
            return blowout
        if abs(home.pts - away.pts) < self.blowout_lead:
            return False
        self._enter_blowout(home, away)
        return True

    def _match(self, home, away, constants):
        """Offensive rebound chances for each side's misses."""
        home.on_miss = self.rebounds.combine(
            home.rebounders, away.rebounders, constants
        )
        away.on_miss = self.rebounds.combine(
            away.rebounders, home.rebounders, constants
        )

    def _game(self, home, away, pace, constants):
        """Play one game, overtime included. Returns (overtimes, blowout)."""
        home.reset()
        away.reset()
        first, second = (home, away) if self.rng.random() < 0.5 else (away, home)
        n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
        self._pace_for_progress = 2.0 * max(n_poss, 1)
        period_seconds = 48 * 60
        ot = 0
        blowout = False
        while True:
            end = END_SECONDS if self.end_game is not None else 0
            # Possessions are paced per 48 minutes; the final two are on a clock.
            paced = int(round(n_poss * (period_seconds - end) / 2880))
            n_loop = paced if end else max(1, paced)
            late = int(round(LATE_FOURTH * n_loop)) if ot == 0 else n_loop + 1
            for i in range(n_loop):
                if ot == 0:
                    blowout = self._maybe_blowout(
                        home, away, blowout, late_enough=i >= late
                    )
                self._possession(first, second)
                self._possession(second, first)
            if end:
                blowout = self._end_phase(
                    first, second, end, home, away, blowout, ot == 0
                )
            if home.pts != away.pts:
                if ot == 0:
                    home.reg_poss = home.poss
                    away.reg_poss = away.poss
                return ot, blowout
            if ot == 0:
                home.reg_poss = home.poss
                away.reg_poss = away.poss
                home.start_overtime()
                away.start_overtime()
                self._match(home, away, constants)
            ot += 1
            n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
            period_seconds = OT_MINUTES * 60

    def _end_phase(self, offense, defense, seconds, home, away, blowout, regulation):
        """The last `seconds` of a period, one EndGamePolicy lookup per possession.

        The trailing team fouls a leader before he can shoot, a leader runs
        clock, and a team down late forces threes. A foul stops the clock, so
        the team behind gets extra possessions to catch up.
        """
        clock = float(seconds)
        while clock > 0:
            if regulation:
                blowout = self._maybe_blowout(
                    home, away, blowout, late_enough=True
                )
            margin = offense.pts - defense.pts
            p_foul, open_seconds, p_three = self.end_game.lookup(margin, clock)
            if self.rng.random() < p_foul:
                clock -= self.end_game.foul_seconds
                self._possession(offense, defense, play="foul")
            else:
                if self.rng.random() < self.end_game.p_last(margin, clock):
                    clock = 0.0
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
        return blowout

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
            pull = self._margin_pull(offense, defense)
            if shift is not None or pull:
                shift2 = (shift[0] if shift is not None else 0.0) + pull
                shift3 = (shift[1] if shift is not None else 0.0) + pull
                r = self.scoring.shifted_rates(r, shift2, shift3)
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
