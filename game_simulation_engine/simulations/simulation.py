import bisect
import warnings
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
from game_simulation_engine.minutes.substitutions import (
    FloorState,
    load_rotation_stints,
    reconcile_draw,
    team_on_floor_profile,
)
from game_simulation_engine.scoring.scoring import POINTS
from game_simulation_engine.simulations.score_time import (
    apply_to_rates,
    lookup as score_time_lookup,
)

_FITTED = object()
# Logit make-rate pull per point of margin away from the matchup's average
# simulated margin. Independent possessions make margins too wide; this
# couples the teams while leaving the mean total nearly unchanged. Replayed
# 2026-27 games before Dec 4 fit 0.006; 0.008 over-shrunk live leads. The target
# is the matchup's unreverted simulated mean, not each game's play-point gap.
MARGIN_REVERSION = 0.006
# The same pull on the combined score, toward the matchup's average total. It
# moves both offenses together, so the margin is unaffected.
TOTAL_REVERSION = 0.003
# Share of the average margin taken from results-based team ratings when no
# spread is given. Box-score rates alone made favorites look too weak.
RATING_WEIGHT = 0.5
RATING_BASELINE_N = 2000
# Home margin edge in points. Split across the two offenses so the total stays put.
HOME_COURT = 1.4
# Logit make-rate shift that moves one point of a team's expected score.
# With reversion on, 1.4 home-court points moved POR-IND mean margin by 1.43.
HOME_COURT_LOGIT_PER_POINT = 0.028
# Blowout minutes start when this many seconds remain in regulation.
LATE_FOURTH_SECONDS = 6 * 60
# Pilot solve for a market spread and total. Same seed every batch so the
# search is stable; a separate generator keeps the reported sims untouched.
MARKET_PILOT_N = 750
MARKET_MAX_ITER = 12
MARKET_MARGIN_TOL = 0.5
MARKET_TOTAL_TOL = 1.0
MARKET_MAX_SHIFT = 0.45
MARKET_PILOT_SEED_OFFSET = 1_000_003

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


def _positive_int(name, value):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if number != value or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return number


def _apply_locked_minutes(drawn, player_ids, locked_minutes):
    """Hold locked players at the given minutes and rescale the rest to 240."""
    if not locked_minutes:
        return drawn
    minutes = np.asarray(drawn, dtype=float).copy()
    locked_idx = []
    locked_sum = 0.0
    for index, player_id in enumerate(player_ids):
        if player_id in locked_minutes or int(player_id) in locked_minutes:
            value = locked_minutes.get(player_id, locked_minutes.get(int(player_id)))
            minutes[index] = max(0.0, float(value))
            locked_idx.append(index)
            locked_sum += minutes[index]
    if not locked_idx:
        return minutes
    unlocked = [i for i in range(len(minutes)) if i not in set(locked_idx)]
    remaining = max(0.0, 240.0 - locked_sum)
    if unlocked:
        weights = np.maximum(minutes[unlocked], 0.0)
        if weights.sum() <= 0:
            weights = np.ones(len(unlocked))
        minutes[unlocked] = weights / weights.sum() * remaining
    return minutes


def _playing(rotation):
    """Keep the coaching rotation. proj_min is 0 for everyone else on the sheet."""
    return rotation.loc[rotation["proj_min"].gt(0)]


def late_fourth(seconds_left):
    """True in the last six minutes of regulation, including the end-game clock."""
    return float(seconds_left) <= LATE_FOURTH_SECONDS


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
        self.use_floor = False
        self.profile = None
        self.starters = (
            rotation["starter"].to_numpy(dtype=bool)
            if "starter" in rotation.columns
            else np.zeros(len(self.ids), dtype=bool)
        )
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
        self.drawn = self.minutes.copy()
        self.ot_period = np.zeros_like(self.minutes)
        if getattr(self, "use_floor", False):
            if self.floor is None:
                self.floor = FloorState(
                    self.ids,
                    self.starters,
                    self.minutes,
                    getattr(self, "profile", None),
                )
            else:
                self.floor.target = self.minutes.copy()
            self._weight_floor()
            return
        self.floor = None
        self._weight(self.minutes)

    def start_overtime(self):
        """Hand the floor to the overtime five for the rest of the game."""
        self.ot_period = overtime_period_minutes(self.minutes)
        if self.floor is not None:
            order = np.argsort(-self.minutes)
            self.floor.on_floor = [int(i) for i in order[:5]]
            self.floor.target = self.minutes + self.ot_period
            self.floor.stint_seconds = 0.0
            self._weight_floor()
            return
        self._weight(self.ot_period * 48 / OT_MINUTES)

    def _weight_floor(self):
        minutes = np.zeros(len(self.ids), dtype=float)
        minutes[self.floor.on_floor] = 48.0
        self._weight(minutes)

    def credit_floor(self, seconds):
        if self.floor is None:
            return
        self.floor.credit(seconds)

    def maybe_substitute(self, elapsed, remaining, force=False):
        if self.floor is None:
            return False
        changed = self.floor.maybe_substitute(elapsed, remaining, force=force)
        if changed:
            self._weight_floor()
        return changed

    def reported_minutes(self, ot):
        if self.floor is not None:
            return self.floor.realized
        return self.minutes + ot * self.ot_period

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
        total_reversion=TOTAL_REVERSION,
        rating_weight=RATING_WEIGHT,
        home_court=HOME_COURT,
        end_game=_FITTED,
        market_pilot_n=MARKET_PILOT_N,
        market_max_iter=MARKET_MAX_ITER,
        market_margin_tol=MARKET_MARGIN_TOL,
        market_total_tol=MARKET_TOTAL_TOL,
        market_max_shift=MARKET_MAX_SHIFT,
        score_time=False,
        substitutions=False,
        stints=None,
    ):
        """
        usage, scoring, assists, rebounds: simulator component models
        minutes_distribution: out-of-sample minute residual sampler
        pace_sd: game-to-game standard deviation of possessions
        blowout_rate, blowout_cut: league blowout rate used as the centering
            prior during the calibration pass, and the starter minutes lost
            in a blowout. Rate 0 turns the shift off. The blowout itself is
            read from the simulated score, not drawn before tip. The reported
            sims center the minute shift on this matchup's calibrated trigger
            rate, so starter minutes stay on the projection.
        blowout_lead: point lead in the last six minutes of regulation that
            starts a blowout
        margin_reversion: logit pull per point of margin away from this
            matchup's average simulated margin. 0 leaves possessions
            independent.
        total_reversion: the same pull on the combined score, toward this
            matchup's average total. 0 turns it off.
        rating_weight: share of the average margin taken from rating_margin
            in run()
        home_court: points added to the home team's expected margin through a
            scoring-rate shift. 0 turns it off.
        end_game: EndGamePolicy for the last two minutes of regulation and of
            each overtime. Defaults to the shipped fit; None plays them like
            the rest of the game.
        market_pilot_n: simulations in each market-calibration batch
        market_max_iter: cap on spread/total shooting-shift updates
        market_margin_tol: stop when the pilot mean margin is this close
        market_total_tol: stop when the pilot mean total is this close
        market_max_shift: largest absolute logit shift applied to either team
        score_time: change pace, three-point share and make rates with the
            lead and quarter before the last two minutes. False keeps the
            old fixed-possession loop. Live default is off: it did not get
            closer on both halftime checks, and the 98-game replay got worse.
        substitutions: put five players on the floor and change that five at
            stoppages. False keeps the current minute-weighted engine.
        stints: optional built stints with game_date. None loads usable
            data/PlayByPlay/built games from 2020-21 onward.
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
        self.total_reversion = _nonnegative("total_reversion", total_reversion)
        self.rating_weight = min(1.0, _nonnegative("rating_weight", rating_weight))
        self.home_court = _finite("home_court", home_court)
        self.market_pilot_n = _positive_int("market_pilot_n", market_pilot_n)
        self.market_max_iter = _positive_int("market_max_iter", market_max_iter)
        self.market_margin_tol = _nonnegative("market_margin_tol", market_margin_tol)
        self.market_total_tol = _nonnegative("market_total_tol", market_total_tol)
        self.market_max_shift = _nonnegative("market_max_shift", market_max_shift)
        self.score_time = bool(score_time)
        self.substitutions = bool(substitutions)
        self.stints = stints
        self._seed = seed
        self.last_lineup_ok = True
        self._gap_rows = []
        self._draw_notes = []
        self.last_pair_minutes = []
        self.rng = np.random.default_rng(seed)
        self._expected_margin = 0.0
        self._expected_total = None
        self._center_rate = self.blowout_rate
        self._pace_for_progress = 1.0
        self._market_home_shift = 0.0
        self._market_away_shift = 0.0
        self._anchor_spread = False
        self._in_overtime = False

    def run(
        self,
        home_minutes,
        away_minutes,
        pace,
        n=10_000,
        before=None,
        sample_minutes=None,
        target_spread=None,
        target_total=None,
        locked_minutes=None,
        rating_margin=None,
        rating_baseline=None,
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
        target_spread: optional home-side spread, the same convention as
            TeamOutcome.spread(). -8.5 means home is favored by 8.5, so the
            target average margin (home - away) is +8.5. None leaves the
            matchup unanchored.
        target_total: optional full-game total. None leaves the total
            unanchored. Pace is left as given; the shooting shift covers
            whatever gap remains after that pace.
        locked_minutes: optional {player_id: minutes}. After the usual
            minute draw, those players keep the given minutes and everyone
            else is rescaled so the team still totals 240. None leaves the
            draw unchanged.
        rating_margin: optional home margin expected from team results. Without
            a target_spread, rating_weight of its gap to the simulated mean is
            added to that mean. Ignored when a target_spread is given.
        rating_baseline: optional (home sheet, away sheet, pace) to measure
            that gap on, such as the lineup before a visitor's edits.
        Returns (players, games): player-simulation and game-simulation rows.
        """
        if target_spread is not None:
            target_spread = _finite("target_spread", target_spread)
        if target_total is not None:
            target_total = _finite("target_total", target_total)
            if target_total <= 0:
                raise ValueError("target_total must be a finite positive number")
        models = (self.usage, self.scoring, self.assists, self.rebounds)
        home = _Team(_playing(home_minutes), *models, before)
        away = _Team(_playing(away_minutes), *models, before)
        home.locked_minutes = locked_minutes or {}
        away.locked_minutes = locked_minutes or {}
        home.is_home = True
        away.is_home = False
        home.defense_faced = self.scoring.defense(away.team_id, before)
        away.defense_faced = self.scoring.defense(home.team_id, before)
        constants = self.rebounds.league_constants(before)
        self.last_lineup_ok = True
        self._gap_rows = []
        self._draw_notes = []
        self.last_pair_minutes = []
        if self.substitutions:
            self._arm_floors(home, away, before)

        self._market_home_shift = 0.0
        self._market_away_shift = 0.0
        self._anchor_spread = target_spread is not None
        self._in_overtime = False
        self._expected_total = target_total
        if target_spread is not None:
            self._expected_margin = -target_spread
        elif rating_margin is not None and self.rating_weight > 0 and n > 0:
            base = (home, away, pace)
            if rating_baseline is not None:
                base = (
                    _Team(_playing(rating_baseline[0]), *models, before),
                    _Team(_playing(rating_baseline[1]), *models, before),
                    rating_baseline[2],
                )
                base[0].is_home, base[1].is_home = True, False
                base[0].defense_faced = home.defense_faced
                base[1].defense_faced = away.defense_faced
            mean, total = self._free_means(
                home, away, pace, constants, n, sample_minutes
            )
            base_mean = mean
            if rating_baseline is not None:
                base_mean, _ = self._free_means(
                    *base, constants, RATING_BASELINE_N, sample_minutes
                )
            gap = _finite("rating_margin", rating_margin) - base_mean
            self._expected_margin = mean + self.rating_weight * gap
            target_spread = -self._expected_margin
            if self._expected_total is None:
                self._expected_total = total
        anchored = target_spread is not None or target_total is not None
        self._calibrate_matchup(
            home,
            away,
            pace,
            constants,
            n,
            sample_minutes,
            skip_mean=target_spread is not None,
            skip_rate=anchored,
        )
        if anchored:
            self._calibrate_market(
                home,
                away,
                pace,
                constants,
                sample_minutes,
                target_spread,
                target_total,
            )
            self._calibrate_blowout_rate(
                home, away, pace, constants, n, sample_minutes
            )
            # Blowout minutes change late scoring, so solve the shifts again
            # on the same trigger rate the reported sims will use.
            self._calibrate_market(
                home,
                away,
                pace,
                constants,
                sample_minutes,
                target_spread,
                target_total,
            )
        # Calibration plays are not part of the reported sample.
        self.last_pair_minutes = []
        self._gap_rows = []
        self._draw_notes = []
        players, games = self._play(
            home, away, pace, constants, n, sample_minutes
        )

        columns = ["sim", "team", "player_id", "min", *STATS]
        if self.substitutions:
            columns.append("min_drawn")
        players = pd.DataFrame(players).reindex(columns=columns)
        players[STATS] = players[STATS].fillna(0).astype(int)
        players["reb"] = players["oreb"] + players["dreb"]
        return players, pd.DataFrame(games)

    def minute_gap_report(self):
        """Mean absolute gap between realized and drawn minutes, by player."""
        if not self._gap_rows:
            return pd.DataFrame(columns=["player_id", "mae", "mean_drawn", "mean_realized"])
        rows = pd.DataFrame(self._gap_rows)
        grouped = rows.groupby("player_id", as_index=False).agg(
            mae=("gap", "mean"),
            mean_drawn=("drawn", "mean"),
            mean_realized=("realized", "mean"),
        )
        return grouped

    def _calibrate_matchup(
        self,
        home,
        away,
        pace,
        constants,
        n,
        sample_minutes,
        skip_mean=False,
        skip_rate=False,
    ):
        """Estimate this matchup's mean margin and blowout trigger rate.

        Reversion is off on the first pass so the pull target is the
        unreverted simulated mean, not the play-point gap. The trigger rate
        is then estimated on a second pass that already pulls toward that
        mean, because reversion changes how often a late lead reaches
        blowout_lead. Reported sims center minutes on that second rate.
        A market spread replaces the unreverted mean, and a market solve
        estimates the trigger rate after the shooting shifts are known.
        """
        self._center_rate = self.blowout_rate
        if not skip_mean:
            self._expected_margin = 0.0
        needs_mean = not skip_mean and (
            self.margin_reversion > 0 or self.total_reversion > 0
        )
        needs_rate = (
            sample_minutes is None and self.blowout_rate > 0 and not skip_rate
        )
        if n <= 0 or not (needs_mean or needs_rate):
            return
        if needs_mean:
            self._expected_margin, total = self._free_means(
                home, away, pace, constants, n, sample_minutes
            )
            if self._expected_total is None:
                self._expected_total = total
        if needs_rate:
            self._calibrate_blowout_rate(
                home, away, pace, constants, n, sample_minutes
            )

    def _free_means(self, home, away, pace, constants, n, sample_minutes):
        """Mean margin and total with both reversion pulls off."""
        saved = self.margin_reversion, self.total_reversion
        self.margin_reversion = self.total_reversion = 0.0
        try:
            _, rows = self._play(home, away, pace, constants, n, sample_minutes)
        finally:
            self.margin_reversion, self.total_reversion = saved
        games = pd.DataFrame(rows)
        return (
            float((games["home_pts"] - games["away_pts"]).mean()),
            float((games["home_pts"] + games["away_pts"]).mean()),
        )

    def _calibrate_blowout_rate(
        self, home, away, pace, constants, n, sample_minutes
    ):
        """Center blowout minutes on this matchup's simulated trigger rate."""
        if n <= 0 or sample_minutes is not None or self.blowout_rate <= 0:
            return
        _, rate_rows = self._play(
            home, away, pace, constants, n, sample_minutes
        )
        self._center_rate = float(pd.DataFrame(rate_rows)["blowout"].mean())

    def _pilot_seed(self):
        if self._seed is None:
            return MARKET_PILOT_SEED_OFFSET
        return int(self._seed) + MARKET_PILOT_SEED_OFFSET

    def _clip_shift(self, shift):
        cap = self.market_max_shift
        return float(np.clip(shift, -cap, cap))

    def _set_market_shifts(self, spread_shift, total_shift):
        """Spread is equal and opposite; total moves both teams together."""
        self._market_home_shift = total_shift + spread_shift
        self._market_away_shift = total_shift - spread_shift

    def _pilot_means(self, home, away, pace, constants, sample_minutes):
        """Mean margin and total from one pilot batch on a fresh pilot seed."""
        saved = self.rng
        self.rng = np.random.default_rng(self._pilot_seed())
        try:
            _, rows = self._play(
                home,
                away,
                pace,
                constants,
                self.market_pilot_n,
                sample_minutes,
            )
        finally:
            self.rng = saved
        games = pd.DataFrame(rows)
        margin = float((games["home_pts"] - games["away_pts"]).mean())
        total = float((games["home_pts"] + games["away_pts"]).mean())
        return margin, total

    def _calibrate_market(
        self,
        home,
        away,
        pace,
        constants,
        sample_minutes,
        target_spread,
        target_total,
    ):
        """Solve one shooting shift per team so pilots sit on the market.

        Each batch reuses the same pilot seed. The reported loop keeps its
        own generator, so these draws never consume the main stream.
        """
        target_margin = None if target_spread is None else -target_spread
        spread_shift = 0.0
        total_shift = 0.0
        if self._market_home_shift or self._market_away_shift:
            total_shift = 0.5 * (
                self._market_home_shift + self._market_away_shift
            )
            spread_shift = 0.5 * (
                self._market_home_shift - self._market_away_shift
            )
        margin = total = None
        for _ in range(self.market_max_iter):
            self._set_market_shifts(spread_shift, total_shift)
            margin, total = self._pilot_means(
                home, away, pace, constants, sample_minutes
            )
            margin_ok = (
                target_margin is None
                or abs(margin - target_margin) <= self.market_margin_tol
            )
            total_ok = (
                target_total is None
                or abs(total - target_total) <= self.market_total_tol
            )
            if margin_ok and total_ok:
                return
            if target_margin is not None:
                # Equal and opposite shifts move the margin by about twice
                # one team's point response.
                spread_shift = self._clip_shift(
                    spread_shift
                    + (target_margin - margin)
                    * HOME_COURT_LOGIT_PER_POINT
                    / 2.0
                )
            if target_total is not None:
                total_shift = self._clip_shift(
                    total_shift
                    + (target_total - total)
                    * HOME_COURT_LOGIT_PER_POINT
                    / 2.0
                )
        self._set_market_shifts(spread_shift, total_shift)
        warnings.warn(
            "market calibration did not converge: "
            f"pilot margin {margin:.2f} vs target "
            f"{'n/a' if target_margin is None else f'{target_margin:.2f}'}, "
            f"pilot total {total:.2f} vs target "
            f"{'n/a' if target_total is None else f'{target_total:.2f}'}",
            RuntimeWarning,
            stacklevel=2,
        )

    def _play(self, home, away, pace, constants, n, sample_minutes):
        players, games = [], []
        for sim in range(n):
            for side, team in (("home", home), ("away", away)):
                if self.substitutions:
                    team.floor = None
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
                        team.reported_minutes(ot).tolist(),
                        team.box,
                    )
                ]
                if self.substitutions:
                    for row, drawn, realized in zip(
                        players[-len(team.ids) :],
                        team.drawn.tolist(),
                        team.reported_minutes(ot).tolist(),
                    ):
                        row["min_drawn"] = drawn + (
                            0.0 if ot == 0 else float(team.ot_period[team.ids.index(row["player_id"])])
                        )
                        self._gap_rows.append(
                            {
                                "player_id": row["player_id"],
                                "drawn": row["min_drawn"],
                                "realized": realized,
                                "gap": abs(realized - row["min_drawn"]),
                            }
                        )
                    if team.floor is not None and not team.floor.ok:
                        self.last_lineup_ok = False
                    if team.floor is not None:
                        self.last_pair_minutes.append(
                            {
                                "sim": sim,
                                "team": side,
                                "pairs": dict(team.floor.pair_minutes),
                            }
                        )
            games.append(game)
        return players, games

    def _minute_caps(self, team):
        """Per-player minute ceilings from the rotation sheet, if present."""
        if "min_cap" not in team.rotation.columns:
            return None
        return team.rotation["min_cap"].reindex(team.ids)

    def _draw_minutes(self, side, team, sample_minutes):
        """One simulation's minutes in team.ids order.

        Blowout minutes start on the close-game side of the centered shift.
        The game itself flips them if a lead in the last six minutes reaches
        blowout_lead.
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
            if self.substitutions:
                team.base_minutes, note = reconcile_draw(team.base_minutes)
                self._draw_notes.append(note)
            return _apply_locked_minutes(
                team.base_minutes, team.ids, getattr(team, "locked_minutes", None)
            )
        drawn = self.minutes_distribution.sample(team.rotation, self.rng)
        drawn = drawn.reindex(team.ids).to_numpy(dtype=float)
        if self.substitutions:
            drawn, note = reconcile_draw(drawn)
            self._draw_notes.append(note)
        team.base_minutes = drawn
        if team.blowout_minutes:
            drawn = blowout_shift(
                drawn,
                team.starters,
                False,
                cut=self.blowout_cut,
                rate=self._center_rate,
                caps=self._minute_caps(team),
            )
        return _apply_locked_minutes(
            drawn, team.ids, getattr(team, "locked_minutes", None)
        )

    def _apply_game_scoring(self, home, away):
        """Home-court make-rate split, then any market shooting shifts."""
        half = 0.5 * self.home_court * HOME_COURT_LOGIT_PER_POINT
        self._shift_team_rates(home, half + self._market_home_shift)
        self._shift_team_rates(away, -half + self._market_away_shift)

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
        """Logit shift that pulls the live score toward the matchup mean path."""
        # The mean total already includes overtime, so its pull stops there too.
        total_on = (
            self.total_reversion > 0
            and self._expected_total is not None
            and not self._in_overtime
        )
        played = offense.poss + defense.poss
        progress = min(1.0, played / max(self._pace_for_progress, 1.0))
        pull = 0.0
        if total_on:
            pull = self.total_reversion * (
                self._expected_total * progress - offense.pts - defense.pts
            )
        if self.margin_reversion <= 0:
            return pull
        # A market spread is a regulation margin. Overtime is a new period,
        # so do not keep pulling toward the full-game number.
        if self._anchor_spread and self._in_overtime:
            return pull
        home_pts = offense.pts if offense.is_home else defense.pts
        away_pts = defense.pts if offense.is_home else offense.pts
        target = self._expected_margin * progress
        gap = target - (home_pts - away_pts)
        signed = gap if offense.is_home else -gap
        return pull + self.margin_reversion * signed

    def _shift_team_rates(self, team, shift):
        if shift == 0 or team.rates is None:
            return
        team.rates = [
            self.scoring.shifted_rates(rates, shift, shift) for rates in team.rates
        ]

    def _arm_floors(self, home, away, before):
        """Load each team's recent on-floor pattern from built stints."""
        if self.stints is None:
            self.stints = load_rotation_stints()
        for team in (home, away):
            team.use_floor = True
            team.profile = team_on_floor_profile(
                self.stints,
                team_id=team.team_id,
                before=before,
                player_ids=team.ids,
            )
            team.floor = None

    def _after_possession(
        self, home, away, seconds, elapsed, remaining, constants, force=False
    ):
        """Credit floor time and allow a stoppage substitution."""
        if not self.substitutions:
            return
        if seconds > 0:
            home.credit_floor(seconds)
            away.credit_floor(seconds)
        changed = home.maybe_substitute(elapsed, remaining, force=force)
        changed = away.maybe_substitute(elapsed, remaining, force=force) or changed
        if home.floor is not None and (
            len(home.floor.on_floor) != 5 or len(set(home.floor.on_floor)) != 5
        ):
            self.last_lineup_ok = False
        if away.floor is not None and (
            len(away.floor.on_floor) != 5 or len(set(away.floor.on_floor)) != 5
        ):
            self.last_lineup_ok = False
        if changed:
            rebound = constants if constants is not None else getattr(self, "_constants", None)
            if rebound is not None:
                self._match(home, away, rebound)

    def _enter_blowout(self, home, away):
        """Both benches empty together once the simulated lead is a blowout."""
        for team in (home, away):
            if not team.blowout_minutes:
                continue
            shifted = blowout_shift(
                team.base_minutes,
                team.starters,
                True,
                cut=self.blowout_cut,
                rate=self._center_rate,
                caps=self._minute_caps(team),
            )
            # base_minutes is the draw before the visitor's minutes were held.
            team.set_minutes(
                _apply_locked_minutes(
                    shifted, team.ids, getattr(team, "locked_minutes", None)
                )
            )
            if team.floor is not None:
                team.maybe_substitute(0.0, 1.0, force=True)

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
        self._constants = constants
        first, second = (home, away) if self.rng.random() < 0.5 else (away, home)
        n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
        self._pace_for_progress = 2.0 * max(n_poss, 1)
        period_seconds = 48 * 60
        ot = 0
        blowout = False
        self._in_overtime = False
        if self.score_time:
            return self._game_score_time(
                home, away, first, second, n_poss, period_seconds, pace, constants
            )
        while True:
            end = END_SECONDS if self.end_game is not None else 0
            # Possessions are paced per 48 minutes; the final two are on a clock.
            paced = int(round(n_poss * (period_seconds - end) / 2880))
            n_loop = paced if end else max(1, paced)
            paced_seconds = period_seconds - end
            pair_seconds = 0.0 if n_loop <= 0 else paced_seconds / n_loop
            poss_seconds = pair_seconds / 2.0
            period_elapsed = 0.0 if ot == 0 else 48 * 60
            for i in range(n_loop):
                if ot == 0:
                    elapsed = 0.0 if n_loop <= 0 else paced_seconds * i / n_loop
                    blowout = self._maybe_blowout(
                        home,
                        away,
                        blowout,
                        late_enough=late_fourth(period_seconds - elapsed),
                    )
                    if self.substitutions and i == 0:
                        self._after_possession(
                            home, away, 0.0, elapsed, period_seconds - elapsed, constants, force=True
                        )
                self._possession(first, second)
                period_elapsed += poss_seconds
                self._after_possession(
                    home,
                    away,
                    poss_seconds,
                    period_elapsed if ot == 0 else period_elapsed,
                    max(period_seconds - (period_elapsed if ot == 0 else 0.0), 0.0),
                    constants,
                )
                self._possession(second, first)
                period_elapsed += poss_seconds
                self._after_possession(
                    home,
                    away,
                    poss_seconds,
                    period_elapsed if ot == 0 else period_elapsed,
                    max(period_seconds - (period_elapsed if ot == 0 else 0.0), 0.0),
                    constants,
                )
            if end:
                blowout = self._end_phase(
                    first, second, end, home, away, blowout, ot == 0
                )
            if self.substitutions and ot == 0:
                for team in (home, away):
                    if team.floor is not None:
                        team.floor.close_to_target(48 * 60)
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
            self._in_overtime = True
            n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
            period_seconds = OT_MINUTES * 60

    def _game_score_time(
        self, home, away, first, second, n_poss, period_seconds, pace, constants
    ):
        """Regulation and overtime on a clock, with lead-and-quarter effects."""
        clock = float(period_seconds)
        ot = 0
        blowout = False
        while True:
            end = END_SECONDS if self.end_game is not None else 0
            # n_poss is a 48-minute count. Duration stays on that scale in OT too.
            base_dur = 2880.0 / (2.0 * max(n_poss, 1))
            while clock > end:
                if ot == 0:
                    blowout = self._maybe_blowout(
                        home,
                        away,
                        blowout,
                        late_enough=late_fourth(clock),
                    )
                    quarter = 1 + min(3, int((period_seconds - clock) // (12 * 60)))
                else:
                    quarter = 4
                for offense, defense in ((first, second), (second, first)):
                    if clock <= end:
                        break
                    effect = score_time_lookup(
                        offense.pts - defense.pts, quarter, clock
                    )
                    self._possession(offense, defense, score_effect=effect)
                    spent = min(base_dur * effect.pace, max(clock - end, 0.0))
                    clock -= spent
                    elapsed = (period_seconds - clock) if ot == 0 else (48 * 60 + (period_seconds - clock))
                    self._after_possession(
                        home,
                        away,
                        spent,
                        elapsed,
                        max(clock, 0.0),
                        constants,
                    )
            if end:
                blowout = self._end_phase(
                    first, second, end, home, away, blowout, ot == 0
                )
            if self.substitutions and ot == 0:
                for team in (home, away):
                    if team.floor is not None:
                        team.floor.close_to_target(48 * 60)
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
            self._in_overtime = True
            n_poss = max(1, int(round(self.rng.normal(pace, self.pace_sd))))
            period_seconds = OT_MINUTES * 60
            clock = float(period_seconds)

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
                    home, away, blowout, late_enough=late_fourth(clock)
                )
            margin = offense.pts - defense.pts
            p_foul, open_seconds, p_three = self.end_game.lookup(margin, clock)
            before = clock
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
            spent = max(before - max(clock, 0.0), 0.0)
            elapsed = (48 * 60 - max(clock, 0.0)) if regulation else (48 * 60 + (OT_MINUTES * 60 - max(clock, 0.0)))
            self._after_possession(
                home, away, spent, elapsed, max(clock, 0.0), None
            )
            offense, defense = defense, offense
        return blowout

    def _possession(self, offense, defense, play=None, shift=None, score_effect=None):
        """Plays until the offense scores, turns it over, or the defense rebounds.

        play: "foul" opens with a two-shot trip, "three" with a three-point
        attempt. Plays after an offensive rebound are ordinary.
        shift: (two-point, three-point) logit make shift for every shot, such
        as a contested shot at the buzzer.
        score_effect: optional lead-and-quarter pace is applied by the caller;
        this method uses the three-point and make-rate parts.
        """
        offense.poss += 1
        while True:
            i = offense.pick(self.rng)
            r = offense.rates[i]
            if score_effect is not None:
                r = apply_to_rates(r, self.scoring.shots, POINTS, score_effect)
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
