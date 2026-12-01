"""Joint pregame loop: chances, score, clock, and substitutions together.

One draw is one path. Every draw steps forward on the same chance index.
The chance model is built in so a test does not need a fitted usage bundle.
It does not call ``simulate_possession`` and it does not import another layer.

Efficiency enters only as a logit shift. A positive shock makes that team's
offense more efficient:

    p_make' = sigmoid(logit(p_make) + shock)
    p_tov'  = sigmoid(logit(p_tov) - shock)

``shock`` is the caller draw times that side's scale, plus an optional mean
shift. Margin and total are outputs. They are not latents inside the chance.

Overtime, when enabled, reuses this loop. Fouls carry over. Player rows are
the full game, which is the settlement default. Regulation points are stored
on the frame attrs so a caller can see what overtime changed.

Tempo scales the number of regulation possessions around
``possessions_per_team_mean`` (declared 100, both teams share the draw's
tempo). The mean is printed. It is not fit. If the caller passes no
possession-length template, the schedule is flat inside each period.
A possession is rescaled so it stays inside its period. Regulation is
4 x 720 seconds = 288000 centiseconds. Stage 1's centisecond clock is the
unit accepted here; that layer is not imported.

Realized minutes are seconds on the court divided by 60. A score-blind
rotation puts the rest of the roster on the floor for a share of regulation,
and possessions go to whoever is in that five. Blowout and foul trouble still
override the rotation. Minutes are not scaled after the path.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.live_config import (
    AWAY_TEAM_ID,
    CS_PER_MINUTE,
    CS_PER_SECOND,
    DRAW_COLUMNS,
    HOME_TEAM_ID,
    LiveSimConfig,
)
from src.live_rotation import build_regulation_schedule
from src.live_subs import players_to_pull, replace_pulled

_N_STATS = 13
(
    _PTS,
    _FGM,
    _FGA,
    _TPM,
    _TPA,
    _FTM,
    _FTA,
    _REB,
    _AST,
    _TOV,
    _STL,
    _BLK,
    _PF,
) = range(_N_STATS)
_STAT_KEYS = (
    "PTS",
    "FGM",
    "FGA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
)
_SCRIPTS = (None, "turnover", "blowout_home", "decisive_ot")


def logit(probability: float) -> float:
    p = float(np.clip(probability, 1e-6, 1.0 - 1e-6))
    return float(np.log(p / (1.0 - p)))


def sigmoid(value) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def apply_efficiency_shock(baseline: float, shock: float, *, kind: str) -> float:
    """Logit shift used by the chance model. ``kind`` is ``make`` or ``turnover``."""

    if kind == "make":
        shifted = logit(baseline) + float(shock)
    elif kind == "turnover":
        shifted = logit(baseline) - float(shock)
    else:
        raise ValueError("kind must be 'make' or 'turnover'")
    return float(np.asarray(sigmoid(shifted)).reshape(-1)[0])


def on_court_handler_probs(n_on_court: int = 5) -> np.ndarray:
    """Equal handler shares for the five players on the court. They sum to 1."""

    if n_on_court != 5:
        raise ValueError("the tiny model fields five players")
    return np.full(5, 1.0 / 5.0)


def offense_is_intentionally_fouled(
    period: int,
    seconds_remaining: float,
    margin_for_offense: float,
    config: LiveSimConfig | None = None,
) -> bool:
    """True when the defense is trailing late and fouls the team with the ball.

    ``margin_for_offense`` is offense score minus defense score. The leading
    team is fouled only on its own chance: the trailing team does not turn
    its own possession into free throws.
    """

    settings = config if config is not None else LiveSimConfig()
    return bool(
        period >= settings.intentional_foul_period
        and seconds_remaining <= settings.intentional_foul_seconds
        and 0 < margin_for_offense <= settings.intentional_foul_margin
    )


def game_totals(player_frame: pd.DataFrame, home_team_id: int) -> pd.DataFrame:
    """One row per draw: ``draw_id``, ``home_pts``, ``away_pts`` from player PTS."""

    if not isinstance(player_frame, pd.DataFrame):
        raise TypeError("player_frame must be a DataFrame")
    if "PTS" not in player_frame.columns:
        raise ValueError("player frame is missing PTS")
    grouped = (
        player_frame.groupby(["draw_id", "team_id"], sort=True)["PTS"].sum().unstack(fill_value=0)
    )
    if home_team_id not in grouped.columns:
        raise ValueError(f"home_team_id {home_team_id} not in frame")
    away_cols = [column for column in grouped.columns if column != home_team_id]
    if len(away_cols) != 1:
        raise ValueError("expected exactly one away team")
    out = pd.DataFrame(
        {
            "draw_id": grouped.index.to_numpy(),
            "home_pts": grouped[home_team_id].to_numpy(),
            "away_pts": grouped[away_cols[0]].to_numpy(),
        }
    )
    return out.reset_index(drop=True)


@dataclass
class _Block:
    count: np.ndarray
    dur: np.ndarray
    home: np.ndarray


def _seconds_to_cs(seconds: float) -> int:
    return int(round(float(seconds) * CS_PER_SECOND))


def _period_durations(template: np.ndarray | None, start: int, k: int, period_cs: int) -> np.ndarray:
    """Integer centiseconds that sum to the period. A possession cannot cross it."""

    if template is None:
        weights = np.ones(k, dtype=float)
    else:
        idx = np.arange(start, start + k) % len(template)
        weights = np.asarray(template, dtype=float)[idx]
    raw = weights / weights.sum() * float(period_cs)
    cs = np.floor(raw).astype(np.int32)
    left = int(period_cs - int(cs.sum()))
    if left > 0:
        order = np.argsort(-(raw - cs), kind="mergesort")
        cs[order[:left]] += 1
    elif left < 0:
        order = np.argsort(-cs, kind="mergesort")
        for i in range(-left):
            cs[order[i % k]] -= 1
    if int(cs.sum()) != period_cs:
        raise RuntimeError("possession durations do not fill the period")
    return cs


def _regulation_blocks(
    tempos: np.ndarray, template: np.ndarray | None, config: LiveSimConfig
) -> tuple[list[_Block], np.ndarray]:
    n = len(tempos)
    per_team = np.maximum(1, np.rint(config.possessions_per_team_mean * tempos).astype(np.int32))
    total = per_team * 2
    period_cs = _seconds_to_cs(config.period_seconds)
    counts = np.zeros((n, config.n_periods), dtype=np.int32)
    for draw in range(n):
        base, extra = divmod(int(total[draw]), config.n_periods)
        for period in range(config.n_periods):
            counts[draw, period] = base + (1 if period < extra else 0)
    blocks: list[_Block] = []
    cursor = np.zeros(n, dtype=np.int32)
    for period in range(config.n_periods):
        kmax = int(counts[:, period].max())
        dur = np.zeros((n, kmax), dtype=np.int32)
        home = np.zeros((n, kmax), dtype=bool)
        for draw in range(n):
            k = int(counts[draw, period])
            if k == 0:
                continue
            start = int(cursor[draw])
            dur[draw, :k] = _period_durations(template, start, k, period_cs)
            home[draw, :k] = (np.arange(start, start + k) % 2) == 0
            cursor[draw] = start + k
        blocks.append(_Block(counts[:, period].copy(), dur, home))
    return blocks, per_team


def _overtime_block(per_team: np.ndarray, config: LiveSimConfig) -> _Block:
    """Home starts overtime. Lengths fill 300 seconds and do not cross it."""

    reg_seconds = float(config.n_periods * config.period_seconds)
    raw = np.rint((per_team.astype(float) * 2.0) * (config.overtime_seconds / reg_seconds))
    raw = np.maximum(raw.astype(np.int32), 2)
    raw = raw + (raw % 2)
    ot_cs = _seconds_to_cs(config.overtime_seconds)
    n = len(per_team)
    kmax = int(raw.max())
    dur = np.zeros((n, kmax), dtype=np.int32)
    home = np.zeros((n, kmax), dtype=bool)
    for draw in range(n):
        k = int(raw[draw])
        dur[draw, :k] = _period_durations(None, 0, k, ot_cs)
        home[draw, :k] = (np.arange(k) % 2) == 0
    return _Block(raw.astype(np.int32), dur, home)


def _sample_slots(rng: np.random.Generator, n: int, probs: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probs)
    draw = rng.random(n)
    return np.minimum((draw[:, None] >= cumulative).sum(axis=1), len(probs) - 1).astype(np.int32)


class _Sim:
    def __init__(
        self,
        *,
        game_id: str,
        home_ids: np.ndarray,
        away_ids: np.ndarray,
        home_starters: list[int],
        away_starters: list[int],
        home_eff: np.ndarray,
        away_eff: np.ndarray,
        config: LiveSimConfig,
        rng: np.random.Generator,
        script: str | None,
        per_team: np.ndarray,
        mean_margin_home: float,
        mean_total: float,
        home_schedule: np.ndarray,
        away_schedule: np.ndarray,
        home_replace: list[int],
        away_replace: list[int],
    ) -> None:
        self.game_id = game_id
        self.home_ids = home_ids
        self.away_ids = away_ids
        self.home_starter_ids = list(home_starters)
        self.away_starter_ids = list(away_starters)
        self.home_lookup = {int(player): i for i, player in enumerate(home_ids)}
        self.away_lookup = {int(player): i for i, player in enumerate(away_ids)}
        self.home_eff = home_eff
        self.away_eff = away_eff
        self.config = config
        self.rng = rng
        self.script = script
        self.per_team = per_team
        self.mean_margin_home = mean_margin_home
        self.mean_total = mean_total
        self.n = len(home_eff)
        self.handler_probs = on_court_handler_probs()
        self.home_on = np.tile(
            np.array([self.home_lookup[player] for player in home_starters], dtype=np.int32),
            (self.n, 1),
        )
        self.away_on = np.tile(
            np.array([self.away_lookup[player] for player in away_starters], dtype=np.int32),
            (self.n, 1),
        )
        self.home_stats = np.zeros((self.n, len(home_ids), _N_STATS), dtype=np.int32)
        self.away_stats = np.zeros((self.n, len(away_ids), _N_STATS), dtype=np.int32)
        self.home_cs = np.zeros((self.n, len(home_ids)), dtype=np.int32)
        self.away_cs = np.zeros((self.n, len(away_ids)), dtype=np.int32)
        self.home_pts = np.zeros(self.n, dtype=np.int32)
        self.away_pts = np.zeros(self.n, dtype=np.int32)
        self.home_schedule = home_schedule
        self.away_schedule = away_schedule
        self.home_replace = home_replace
        self.away_replace = away_replace
        self.unavailable_home: list[set[int]] = [set() for _ in range(self.n)]
        self.unavailable_away: list[set[int]] = [set() for _ in range(self.n)]
        self.offense_home = np.ones(self.n, dtype=bool)
        self.ot_scored = np.zeros(self.n, dtype=bool)
        self.min_start: int | None = None
        self.draws = np.arange(self.n, dtype=np.int32)

    def run(self, blocks: list[_Block]) -> pd.DataFrame:
        everyone = np.ones(self.n, dtype=bool)
        period_cs = _seconds_to_cs(self.config.period_seconds)
        for index, block in enumerate(blocks):
            self._play_period(index + 1, period_cs, block, everyone)
        if self.min_start is None:
            raise RuntimeError("regulation produced no chances")
        reg_home = self.home_pts.copy()
        reg_away = self.away_pts.copy()
        played = np.zeros(self.n, dtype=bool)
        ot_count = np.zeros(self.n, dtype=np.int32)
        if self.config.include_overtime and self.config.max_overtimes > 0:
            ot_cs = _seconds_to_cs(self.config.overtime_seconds)
            for ot in range(self.config.max_overtimes):
                tied = self.home_pts == self.away_pts
                if not np.any(tied):
                    break
                played[tied] = True
                ot_count[tied] += 1
                self._play_period(
                    self.config.n_periods + ot + 1,
                    ot_cs,
                    _overtime_block(self.per_team, self.config),
                    tied,
                )
        frame = self._frame()
        differ = (self.home_pts != reg_home) | (self.away_pts != reg_away)
        frame.attrs["regulation_seconds"] = int(self.config.n_periods * self.config.period_seconds)
        frame.attrs["min_chance_start_clock_cs"] = int(self.min_start)
        frame.attrs["regulation_home_pts"] = reg_home
        frame.attrs["regulation_away_pts"] = reg_away
        frame.attrs["played_overtime"] = played
        frame.attrs["overtimes_played"] = ot_count
        frame.attrs["ot_point_diff_count"] = int(np.sum(differ))
        frame.attrs["possessions_per_team_mean"] = self.config.possessions_per_team_mean
        frame.attrs["target_mean_margin"] = self.mean_margin_home
        frame.attrs["target_mean_total"] = self.mean_total
        frame.attrs["margin_sd_prior"] = self.config.margin_sd
        frame.attrs["total_sd_prior"] = self.config.total_sd
        return frame

    def _play_period(self, period: int, clock0: int, block: _Block, participants: np.ndarray) -> None:
        clock = np.where(participants, clock0, 0).astype(np.int32)
        kmax = block.dur.shape[1]
        for j in range(kmax):
            active = participants & (block.count > j)
            if not np.any(active):
                continue
            self._play_possession(period, clock, block.dur[:, j], block.home[:, j], active)
        if np.any(clock > 0):
            self._credit(clock)
            clock[:] = 0

    def _play_possession(
        self,
        period: int,
        clock: np.ndarray,
        dur: np.ndarray,
        offense_home: np.ndarray,
        active: np.ndarray,
    ) -> None:
        self.offense_home = offense_home
        self._apply_rotation(period, clock, active)
        remaining = np.where(active, dur, 0).astype(np.int32)
        cont = active.copy()
        max_chances = self.config.max_chances_per_possession
        for chance in range(max_chances):
            alive = cont & (clock > 0) & (remaining > 0)
            if not np.any(alive):
                break
            start = int(clock[alive].min())
            if start <= 0:
                raise RuntimeError("chance started at a dead clock")
            if self.min_start is None or start < self.min_start:
                self.min_start = start
            if self.script is None:
                ended = self._model_chance(alive, period, clock)
            else:
                ended = self._script(alive, period)
            half = remaining // 2
            take_all = ended | (chance == max_chances - 1) | (half < 1)
            slice_cs = np.where(take_all, remaining, half)
            slice_cs = np.minimum(slice_cs, clock)
            slice_cs = np.where(alive, slice_cs, 0).astype(np.int32)
            self._credit(slice_cs)
            clock -= slice_cs
            remaining -= slice_cs
            self._apply_subs(period, clock, alive)
            cont = alive & ~ended & (remaining > 0) & (clock > 0)
        leftover = np.minimum(remaining, np.maximum(clock, 0))
        leftover = np.where(active, leftover, 0).astype(np.int32)
        if np.any(leftover):
            self._credit(leftover)
            clock -= leftover

    def _model_chance(self, alive: np.ndarray, period: int, clock: np.ndarray) -> np.ndarray:
        handlers = _sample_slots(self.rng, self.n, self.handler_probs)
        off_player = self._from_lineup(self._offense_on(), handlers)
        shock = np.where(self.offense_home, self.home_eff, self.away_eff)
        p_make = sigmoid(logit(self.config.make_prob) + shock)
        p_tov = sigmoid(logit(self.config.turnover_prob) - shock)
        margin_off = np.where(
            self.offense_home,
            self.home_pts - self.away_pts,
            self.away_pts - self.home_pts,
        )
        seconds = clock.astype(float) / CS_PER_SECOND
        intentional = (
            alive
            & (period >= self.config.intentional_foul_period)
            & (seconds <= self.config.intentional_foul_seconds)
            & (margin_off > 0)
            & (margin_off <= self.config.intentional_foul_margin)
        )
        is_foul = alive & ~intentional & (self.rng.random(self.n) < self.config.foul_per_chance)
        is_shooting = is_foul & (self.rng.random(self.n) < self.config.shooting_foul_share)
        free_throws = intentional | is_shooting
        self._charge_pf(intentional | is_foul)
        self._free_throws(free_throws, off_player)
        terminal = alive & ~free_throws
        is_tov = terminal & (self.rng.random(self.n) < p_tov)
        self._turnover(is_tov, off_player, steal=True)
        oreb = self._field_goal(terminal & ~is_tov, off_player, handlers, p_make)
        return ~oreb

    def _script(self, alive: np.ndarray, period: int) -> np.ndarray:
        handlers = _sample_slots(self.rng, self.n, self.handler_probs)
        off_player = self._from_lineup(self._offense_on(), handlers)
        if self.script == "turnover":
            self._turnover(alive, off_player, steal=False)
        elif self.script == "blowout_home":
            self._made_two(alive & self.offense_home, off_player)
            self._turnover(alive & ~self.offense_home, off_player, steal=False)
        elif self.script == "decisive_ot":
            if period <= self.config.n_periods:
                self._turnover(alive, off_player, steal=False)
            else:
                score_now = alive & self.offense_home & ~self.ot_scored
                self._made_two(score_now, off_player)
                self.ot_scored[score_now] = True
                self._turnover(alive & ~score_now, off_player, steal=False)
        else:
            raise RuntimeError(f"unknown script {self.script}")
        return np.ones(self.n, dtype=bool)

    def _field_goal(
        self,
        is_fga: np.ndarray,
        off_player: np.ndarray,
        handlers: np.ndarray,
        p_make: np.ndarray,
    ) -> np.ndarray:
        is3 = is_fga & (self.rng.random(self.n) < self.config.three_rate)
        made = is_fga & (self.rng.random(self.n) < p_make)
        self._add_off(off_player, _FGA, 1, is_fga)
        self._add_off(off_player, _TPA, 1, is3)
        self._add_off(off_player, _FGM, 1, made)
        self._add_off(off_player, _TPM, 1, made & is3)
        points = np.zeros(self.n, dtype=np.int32)
        points[made & is3] = 3
        points[made & ~is3] = 2
        self._add_off(off_player, _PTS, points, made)
        self._add_team_points(points, made)
        assisted = made & (self.rng.random(self.n) < self.config.assist_given_make)
        other = self.rng.integers(0, 4, size=self.n)
        ast_slot = (other + (other >= handlers)).astype(np.int32)
        self._add_off(self._from_lineup(self._offense_on(), ast_slot), _AST, 1, assisted)
        miss = is_fga & ~made
        blocked = miss & (self.rng.random(self.n) < self.config.block_given_miss)
        self._add_def(
            self._from_lineup(self._defense_on(), self.rng.integers(0, 5, size=self.n)),
            _BLK,
            1,
            blocked,
        )
        oreb = miss & (self.rng.random(self.n) < self.config.oreb_given_miss)
        self._add_off(
            self._from_lineup(self._offense_on(), self.rng.integers(0, 5, size=self.n)),
            _REB,
            1,
            oreb,
        )
        self._add_def(
            self._from_lineup(self._defense_on(), self.rng.integers(0, 5, size=self.n)),
            _REB,
            1,
            miss & ~oreb,
        )
        return oreb

    def _free_throws(self, mask: np.ndarray, off_player: np.ndarray) -> None:
        if not np.any(mask):
            return
        made = self.rng.binomial(2, self.config.ft_make_prob, size=self.n).astype(np.int32)
        self._add_off(off_player, _FTA, 2, mask)
        self._add_off(off_player, _FTM, made, mask)
        self._add_off(off_player, _PTS, made, mask)
        self._add_team_points(made, mask)

    def _made_two(self, mask: np.ndarray, off_player: np.ndarray) -> None:
        if not np.any(mask):
            return
        self._add_off(off_player, _FGA, 1, mask)
        self._add_off(off_player, _FGM, 1, mask)
        self._add_off(off_player, _PTS, 2, mask)
        points = np.zeros(self.n, dtype=np.int32)
        points[mask] = 2
        self._add_team_points(points, mask)

    def _turnover(self, mask: np.ndarray, off_player: np.ndarray, *, steal: bool) -> None:
        if not np.any(mask):
            return
        self._add_off(off_player, _TOV, 1, mask)
        if not steal:
            return
        stolen = mask & (self.rng.random(self.n) < self.config.steal_given_turnover)
        if not np.any(stolen):
            return
        defender = self._from_lineup(self._defense_on(), self.rng.integers(0, 5, size=self.n))
        self._add_def(defender, _STL, 1, stolen)

    def _charge_pf(self, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        defender = self._from_lineup(self._defense_on(), self.rng.integers(0, 5, size=self.n))
        self._add_def(defender, _PF, 1, mask)

    def _offense_on(self) -> np.ndarray:
        return np.where(self.offense_home[:, None], self.home_on, self.away_on)

    def _defense_on(self) -> np.ndarray:
        return np.where(self.offense_home[:, None], self.away_on, self.home_on)

    def _from_lineup(self, lineup: np.ndarray, slots: np.ndarray) -> np.ndarray:
        return lineup[self.draws, slots]

    def _add_off(self, player: np.ndarray, stat: int, amount, mask: np.ndarray) -> None:
        self._add_side(player, stat, amount, mask, offense=True)

    def _add_def(self, player: np.ndarray, stat: int, amount, mask: np.ndarray) -> None:
        self._add_side(player, stat, amount, mask, offense=False)

    def _add_side(self, player: np.ndarray, stat: int, amount, mask: np.ndarray, *, offense: bool) -> None:
        values = np.broadcast_to(np.asarray(amount, dtype=np.int32), (self.n,))
        if offense:
            home = np.flatnonzero(mask & self.offense_home)
            away = np.flatnonzero(mask & ~self.offense_home)
        else:
            home = np.flatnonzero(mask & ~self.offense_home)
            away = np.flatnonzero(mask & self.offense_home)
        if home.size:
            np.add.at(self.home_stats, (home, player[home], stat), values[home])
        if away.size:
            np.add.at(self.away_stats, (away, player[away], stat), values[away])

    def _add_team_points(self, points: np.ndarray, mask: np.ndarray) -> None:
        home = mask & self.offense_home
        away = mask & ~self.offense_home
        if np.any(home):
            self.home_pts[home] += points[home]
        if np.any(away):
            self.away_pts[away] += points[away]

    def _credit(self, slice_cs: np.ndarray) -> None:
        if not np.any(slice_cs):
            return
        for slot in range(5):
            np.add.at(self.home_cs, (self.draws, self.home_on[:, slot]), slice_cs)
            np.add.at(self.away_cs, (self.draws, self.away_on[:, slot]), slice_cs)

    def _apply_rotation(self, period: int, clock: np.ndarray, active: np.ndarray) -> None:
        if period > self.config.n_periods or not np.any(active):
            return
        period_cs = _seconds_to_cs(self.config.period_seconds)
        elapsed_min = np.floor((period_cs - clock) / CS_PER_MINUTE).astype(np.int32)
        minute = np.clip(elapsed_min, 0, 11)
        chosen = minute[active]
        self.home_on[active] = self.home_schedule[period - 1, chosen]
        self.away_on[active] = self.away_schedule[period - 1, chosen]
        for draw in np.flatnonzero(active):
            if self.unavailable_home[draw]:
                self.home_on[draw] = self._without_unavailable(
                    self.home_on[draw],
                    self.home_ids,
                    self.home_lookup,
                    self.home_replace,
                    self.unavailable_home[draw],
                )
            if self.unavailable_away[draw]:
                self.away_on[draw] = self._without_unavailable(
                    self.away_on[draw],
                    self.away_ids,
                    self.away_lookup,
                    self.away_replace,
                    self.unavailable_away[draw],
                )

    def _without_unavailable(
        self,
        on_idx: np.ndarray,
        ids: np.ndarray,
        lookup: dict[int, int],
        replace_order: list[int],
        unavailable: set[int],
    ) -> np.ndarray:
        on_ids = [int(ids[index]) for index in on_idx]
        blocked = [player for player in on_ids if player in unavailable]
        if not blocked:
            return on_idx
        new_ids = replace_pulled(on_ids, replace_order, blocked, unavailable)
        if len(set(new_ids)) != 5:
            raise RuntimeError("lineup is not five distinct players")
        return np.array([lookup[player] for player in new_ids], dtype=np.int32)

    def _apply_subs(self, period: int, clock: np.ndarray, touched: np.ndarray) -> None:
        if period < 4:
            early = self.config.foul_trouble_early_pf
            home_pf = int(self.home_stats[:, :, _PF].max())
            away_pf = int(self.away_stats[:, :, _PF].max())
            if home_pf < early and away_pf < early:
                return
        seconds = clock.astype(float) / CS_PER_SECOND
        margin = self.home_pts - self.away_pts
        for draw in np.flatnonzero(touched):
            self.home_on[draw] = self._sub_side(
                self.home_on[draw],
                self.home_ids,
                self.home_starter_ids,
                self.home_lookup,
                int(margin[draw]),
                float(seconds[draw]),
                period,
                self.home_stats[draw, :, _PF],
                self.unavailable_home[draw],
            )
            self.away_on[draw] = self._sub_side(
                self.away_on[draw],
                self.away_ids,
                self.away_starter_ids,
                self.away_lookup,
                int(-margin[draw]),
                float(seconds[draw]),
                period,
                self.away_stats[draw, :, _PF],
                self.unavailable_away[draw],
            )

    def _sub_side(
        self,
        on_idx: np.ndarray,
        ids: np.ndarray,
        starter_ids: list[int],
        lookup: dict[int, int],
        margin: int,
        seconds: float,
        period: int,
        pf: np.ndarray,
        unavailable: set[int],
    ) -> np.ndarray:
        on_ids = [int(ids[i]) for i in on_idx]
        fouls = {int(player): int(pf[j]) for j, player in enumerate(ids)}
        pulled = players_to_pull(
            on_ids, starter_ids, margin, seconds, period, fouls, self.config
        )
        if not pulled:
            return on_idx
        roster = [int(player) for player in ids]
        new_ids = replace_pulled(on_ids, roster, pulled, unavailable)
        for old, new in zip(on_ids, new_ids, strict=True):
            if old != new:
                unavailable.add(old)
        if len(set(new_ids)) != 5:
            raise RuntimeError("lineup is not five distinct players")
        return np.array([lookup[player] for player in new_ids], dtype=np.int32)

    def _frame(self) -> pd.DataFrame:
        home = self._block(self.home_ids, self.home_stats, self.home_cs, HOME_TEAM_ID)
        away = self._block(self.away_ids, self.away_stats, self.away_cs, AWAY_TEAM_ID)
        return pd.concat([home, away], ignore_index=True)

    def _block(self, ids: np.ndarray, stats: np.ndarray, cs: np.ndarray, team_id: int) -> pd.DataFrame:
        n_players = len(ids)
        flat = stats.reshape(self.n * n_players, _N_STATS)
        rows = self.n * n_players
        data: dict[str, np.ndarray] = {
            "game_id": np.full(rows, self.game_id, dtype=object),
            "draw_id": np.repeat(self.draws, n_players),
            "player_id": np.tile(ids, self.n),
            "team_id": np.full(rows, team_id, dtype=np.int32),
        }
        for index, name in enumerate(_STAT_KEYS):
            data[name] = flat[:, index]
        data["MIN"] = cs.reshape(rows) / CS_PER_MINUTE
        return pd.DataFrame({column: data[column] for column in DRAW_COLUMNS})


def _id_list(values, name: str) -> list[int]:
    if isinstance(values, (str, bytes)) or values is None:
        raise ValueError(f"{name} must be a list of player ids")
    out: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be integers, got {value!r}")
        out.append(int(value))
    if len(out) != len(set(out)):
        raise ValueError(f"{name} has duplicate ids")
    return out


def _starters(starters, roster: list[int], name: str) -> list[int]:
    ids = _id_list(starters, name)
    if len(ids) != 5:
        raise ValueError(f"{name} must be five players")
    roster_ids = set(roster)
    missing = [player for player in ids if player not in roster_ids]
    if missing:
        raise ValueError(f"{name} not on the roster: {missing}")
    return ids


def _vector(values, n: int, name: str, *, positive: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    return array


def _template(values) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("possession_seconds must be a non-empty 1-d schedule")
    if not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError("possession_seconds must be positive and finite")
    return array


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def simulate_live_game(
    *,
    game_id: str,
    home_roster: list[int],
    away_roster: list[int],
    home_starters: list[int],
    away_starters: list[int],
    n_draws: int,
    seed: int,
    tempos: np.ndarray,
    home_shocks: np.ndarray,
    away_shocks: np.ndarray,
    mean_margin_home: float,
    mean_total: float,
    config: LiveSimConfig | None = None,
    possession_seconds: np.ndarray | None = None,
    chance_script: str | None = None,
    home_shock_shift: float = 0.0,
    away_shock_shift: float = 0.0,
    home_minute_weights: dict | None = None,
    away_minute_weights: dict | None = None,
    echo: bool = True,
) -> pd.DataFrame:
    """Simulate ``n_draws`` paths. Targets are recorded; they do not nudge the score.

    Optional ``chance_script`` is a deterministic toy for tests:
    ``turnover``, ``blowout_home``, and ``decisive_ot``.
    ``home_shock_shift`` is added after scaling. It is the mean correction from
    ``apply_mean_shift``, not a second latent.

    ``home_minute_weights`` and ``away_minute_weights`` are playing-time
    shares for the score-blind rotation. Omitted weights use a declared
    32-minute starter prior and split the rest of the 240 player-minutes
    across the rest of that roster. Possessions follow the five on the court.
    """

    settings = config if config is not None else LiveSimConfig()
    if not isinstance(settings, LiveSimConfig):
        raise TypeError("config must be LiveSimConfig")
    if chance_script not in _SCRIPTS:
        raise ValueError(f"unknown chance_script {chance_script!r}")
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty string")
    n = _require_int(n_draws, "n_draws")
    if n < 1:
        raise ValueError("n_draws must be positive")
    _require_int(seed, "seed")
    if not np.isfinite(mean_margin_home) or not np.isfinite(mean_total):
        raise ValueError("mean targets must be finite")
    if not np.isfinite(home_shock_shift) or not np.isfinite(away_shock_shift):
        raise ValueError("shock shifts must be finite")
    home = _id_list(home_roster, "home_roster")
    away = _id_list(away_roster, "away_roster")
    if len(home) < 5 or len(away) < 5:
        raise ValueError("each roster needs at least five players")
    overlap = sorted(set(home) & set(away))
    if overlap:
        raise ValueError(f"rosters overlap: {overlap}")
    home_five = _starters(home_starters, home, "home_starters")
    away_five = _starters(away_starters, away, "away_starters")
    home_schedule, home_minutes = build_regulation_schedule(home, home_five, home_minute_weights)
    away_schedule, away_minutes = build_regulation_schedule(away, away_five, away_minute_weights)
    tempo = _vector(tempos, n, "tempos", positive=True)
    home_shock = _vector(home_shocks, n, "home_shocks")
    away_shock = _vector(away_shocks, n, "away_shocks")
    template = _template(possession_seconds)
    if echo:
        print(
            f"priors margin_sd={settings.margin_sd} total_sd={settings.total_sd} "
            f"regulation_possessions_per_team_mean={settings.possessions_per_team_mean}"
        )
    blocks, per_team = _regulation_blocks(tempo, template, settings)
    engine = _Sim(
        game_id=game_id,
        home_ids=np.asarray(home, dtype=np.int64),
        away_ids=np.asarray(away, dtype=np.int64),
        home_starters=home_five,
        away_starters=away_five,
        home_eff=home_shock * settings.home_shock_scale + home_shock_shift,
        away_eff=away_shock * settings.away_shock_scale + away_shock_shift,
        config=settings,
        rng=np.random.default_rng(seed),
        script=chance_script,
        per_team=per_team,
        mean_margin_home=float(mean_margin_home),
        mean_total=float(mean_total),
        home_schedule=home_schedule,
        away_schedule=away_schedule,
        home_replace=sorted(home, key=lambda player: (-home_minutes[player], player)),
        away_replace=sorted(away, key=lambda player: (-away_minutes[player], player)),
    )
    return engine.run(blocks)


def _fixture_rosters() -> dict:
    return {
        "home_roster": list(range(101, 109)),
        "away_roster": list(range(201, 209)),
        "home_starters": list(range(101, 106)),
        "away_starters": list(range(201, 206)),
    }


def _moment_line(prefix: str, totals: pd.DataFrame, *, margin_target, total_target, config: LiveSimConfig) -> str:
    margin = totals["home_pts"].to_numpy(dtype=float) - totals["away_pts"].to_numpy(dtype=float)
    total = totals["home_pts"].to_numpy(dtype=float) + totals["away_pts"].to_numpy(dtype=float)
    return (
        f"{prefix} mean_margin={margin.mean():.6f} sd_margin={margin.std(ddof=0):.6f} "
        f"target_mean_margin={margin_target} target_margin_sd={config.margin_sd} "
        f"mean_total={total.mean():.6f} sd_total={total.std(ddof=0):.6f} "
        f"target_mean_total={total_target} target_total_sd={config.total_sd}"
    )


def simulate_fixture_game(n_draws: int, seed: int) -> pd.DataFrame:
    """Eight-player rosters, five starters, no files. Smoke entry for later stages.

    This path does not calibrate and does not shift shock means. The printed
    mean and sd are the tiny model, not an NBA calibration.
    """

    n = _require_int(n_draws, "n_draws")
    _require_int(seed, "seed")
    rng = np.random.default_rng(seed)
    config = LiveSimConfig()
    frame = simulate_live_game(
        game_id="fixture",
        n_draws=n,
        seed=seed,
        tempos=np.ones(n),
        home_shocks=rng.normal(size=n),
        away_shocks=rng.normal(size=n),
        mean_margin_home=0.0,
        mean_total=210.0,
        config=config,
        echo=True,
        **_fixture_rosters(),
    )
    print(_moment_line("fixture", game_totals(frame, HOME_TEAM_ID), margin_target=0.0, total_target=210.0, config=config))
    return frame


def calibrate_shock_scales(
    seed: int,
    target_margin_sd: float,
    target_total_sd: float,
    config: LiveSimConfig | None = None,
) -> dict:
    """Move shock scales toward the target margin and total standard deviations.

    Uses a few hundred draws of the tiny model (``config.calibration_draws``),
    on the built-in eight-player rosters. If the simulated distribution is
    narrower than the targets, the returned scales are larger. The dataclass
    passed in is not modified, and nothing is written to a config file.
    The search is not an NBA fit: the priors stay the configured numbers.
    """

    settings = config if config is not None else LiveSimConfig()
    if not isinstance(settings, LiveSimConfig):
        raise TypeError("config must be LiveSimConfig")
    if target_margin_sd <= 0 or target_total_sd <= 0:
        raise ValueError("target standard deviations must be positive")
    _require_int(seed, "seed")
    scale_home = float(settings.home_shock_scale)
    scale_away = float(settings.away_shock_scale)
    n = int(settings.calibration_draws)
    rng = np.random.default_rng(seed)
    sd_margin = float("nan")
    sd_total = float("nan")
    rosters = _fixture_rosters()
    for step in range(int(settings.calibration_steps)):
        step_cfg = replace(settings, home_shock_scale=scale_home, away_shock_scale=scale_away)
        frame = simulate_live_game(
            game_id="calibrate",
            n_draws=n,
            seed=int(seed) + step,
            tempos=np.ones(n),
            home_shocks=rng.normal(size=n),
            away_shocks=rng.normal(size=n),
            mean_margin_home=0.0,
            mean_total=0.0,
            config=step_cfg,
            echo=False,
            **rosters,
        )
        totals = game_totals(frame, HOME_TEAM_ID)
        margin = totals["home_pts"].to_numpy(dtype=float) - totals["away_pts"].to_numpy(dtype=float)
        total = totals["home_pts"].to_numpy(dtype=float) + totals["away_pts"].to_numpy(dtype=float)
        sd_margin = float(np.std(margin, ddof=0))
        sd_total = float(np.std(total, ddof=0))
        ratio_margin = float(target_margin_sd) / max(sd_margin, 1e-6)
        ratio_total = float(target_total_sd) / max(sd_total, 1e-6)
        factor = float(np.clip(np.sqrt(ratio_margin * ratio_total), 0.25, 4.0))
        scale_home *= factor
        scale_away *= factor
    return {
        "home_shock_scale": float(scale_home),
        "away_shock_scale": float(scale_away),
        "sim_margin_sd": sd_margin,
        "sim_total_sd": sd_total,
        "target_margin_sd": float(target_margin_sd),
        "target_total_sd": float(target_total_sd),
        "n_draws": n,
        "seed": int(seed),
        "steps": int(settings.calibration_steps),
    }


def apply_mean_shift(
    draws_pilot: pd.DataFrame,
    mean_margin_home: float,
    mean_total: float,
) -> dict:
    """Additive shock-mean correction so the pilot's fitted means hit the targets.

    ``draws_pilot`` is one row per draw with ``home_shock``, ``away_shock``,
    ``home_pts``, and ``away_pts``. The shocks should be the effective shocks
    the pilot actually used (unit draw times scale). The correction is solved
    from the pilot's linear map of margin and total on those two shocks. It
    is not a second latent, and it does not touch the score directly.
    """

    if not isinstance(draws_pilot, pd.DataFrame):
        raise TypeError("draws_pilot must be a DataFrame")
    required = ("home_shock", "away_shock", "home_pts", "away_pts")
    missing = [column for column in required if column not in draws_pilot.columns]
    if missing:
        raise ValueError(f"draws_pilot missing {missing}")
    if len(draws_pilot) < 2:
        raise ValueError("draws_pilot needs at least two rows")
    if not np.isfinite(mean_margin_home) or not np.isfinite(mean_total):
        raise ValueError("mean targets must be finite")
    home_shock = draws_pilot["home_shock"].to_numpy(dtype=float)
    away_shock = draws_pilot["away_shock"].to_numpy(dtype=float)
    home_pts = draws_pilot["home_pts"].to_numpy(dtype=float)
    away_pts = draws_pilot["away_pts"].to_numpy(dtype=float)
    margin = home_pts - away_pts
    total = home_pts + away_pts
    design = np.column_stack([np.ones(len(home_shock)), home_shock, away_shock])
    coef_margin, _, _, _ = np.linalg.lstsq(design, margin, rcond=None)
    coef_total, _, _, _ = np.linalg.lstsq(design, total, rcond=None)
    jacobian = np.array(
        [
            [coef_margin[1], coef_margin[2]],
            [coef_total[1], coef_total[2]],
        ],
        dtype=float,
    )
    gap = np.array(
        [
            float(mean_margin_home) - float(margin.mean()),
            float(mean_total) - float(total.mean()),
        ]
    )
    shift, _, _, _ = np.linalg.lstsq(jacobian, gap, rcond=None)
    pred_margin = float(margin.mean() + coef_margin[1] * shift[0] + coef_margin[2] * shift[1])
    pred_total = float(total.mean() + coef_total[1] * shift[0] + coef_total[2] * shift[1])
    return {
        "home_shock_mean_shift": float(shift[0]),
        "away_shock_mean_shift": float(shift[1]),
        "pilot_mean_margin": float(margin.mean()),
        "pilot_mean_total": float(total.mean()),
        "target_mean_margin": float(mean_margin_home),
        "target_mean_total": float(mean_total),
        "predicted_mean_margin": pred_margin,
        "predicted_mean_total": pred_total,
        "margin_per_home_shock": float(coef_margin[1]),
        "margin_per_away_shock": float(coef_margin[2]),
        "total_per_home_shock": float(coef_total[1]),
        "total_per_away_shock": float(coef_total[2]),
    }


def simulate_targeted_game(
    *,
    game_id: str,
    home_roster: list[int],
    away_roster: list[int],
    home_starters: list[int],
    away_starters: list[int],
    n_draws: int,
    seed: int,
    tempos: np.ndarray,
    home_shocks: np.ndarray,
    away_shocks: np.ndarray,
    mean_margin_home: float,
    mean_total: float,
    config: LiveSimConfig | None = None,
    possession_seconds: np.ndarray | None = None,
    pilot_draws: int = 200,
    home_minute_weights: dict | None = None,
    away_minute_weights: dict | None = None,
    echo: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Pilot, shock-mean shift, then the full run at calibrated scales.

    Scales come back from ``calibrate_shock_scales`` and are applied on a
    copied config. The caller's ``LiveSimConfig`` object is left as it was,
    including the dataclass defaults of 1.0.
    """

    settings = config if config is not None else LiveSimConfig()
    if not isinstance(settings, LiveSimConfig):
        raise TypeError("config must be LiveSimConfig")
    pilot_n = _require_int(pilot_draws, "pilot_draws")
    if pilot_n < 2:
        raise ValueError("pilot_draws must be at least 2")
    found = calibrate_shock_scales(seed, settings.margin_sd, settings.total_sd, settings)
    scaled = replace(
        settings,
        home_shock_scale=found["home_shock_scale"],
        away_shock_scale=found["away_shock_scale"],
    )
    pilot_rng = np.random.default_rng(int(seed) + 1009)
    pilot_tempo = np.resize(np.asarray(tempos, dtype=float), pilot_n)
    pilot_home = pilot_rng.normal(size=pilot_n)
    pilot_away = pilot_rng.normal(size=pilot_n)
    pilot = simulate_live_game(
        game_id=game_id,
        home_roster=home_roster,
        away_roster=away_roster,
        home_starters=home_starters,
        away_starters=away_starters,
        n_draws=pilot_n,
        seed=int(seed) + 17,
        tempos=pilot_tempo,
        home_shocks=pilot_home,
        away_shocks=pilot_away,
        mean_margin_home=mean_margin_home,
        mean_total=mean_total,
        config=scaled,
        possession_seconds=possession_seconds,
        home_minute_weights=home_minute_weights,
        away_minute_weights=away_minute_weights,
        echo=False,
    )
    totals = game_totals(pilot, HOME_TEAM_ID)
    totals["home_shock"] = pilot_home * scaled.home_shock_scale
    totals["away_shock"] = pilot_away * scaled.away_shock_scale
    shift = apply_mean_shift(totals, mean_margin_home, mean_total)
    frame = simulate_live_game(
        game_id=game_id,
        home_roster=home_roster,
        away_roster=away_roster,
        home_starters=home_starters,
        away_starters=away_starters,
        n_draws=n_draws,
        seed=seed,
        tempos=tempos,
        home_shocks=home_shocks,
        away_shocks=away_shocks,
        mean_margin_home=mean_margin_home,
        mean_total=mean_total,
        config=scaled,
        possession_seconds=possession_seconds,
        home_shock_shift=shift["home_shock_mean_shift"],
        away_shock_shift=shift["away_shock_mean_shift"],
        home_minute_weights=home_minute_weights,
        away_minute_weights=away_minute_weights,
        echo=echo,
    )
    full = game_totals(frame, HOME_TEAM_ID)
    margin = full["home_pts"].to_numpy(dtype=float) - full["away_pts"].to_numpy(dtype=float)
    total = full["home_pts"].to_numpy(dtype=float) + full["away_pts"].to_numpy(dtype=float)
    summary = _moment_line(
        "targeted",
        full,
        margin_target=mean_margin_home,
        total_target=mean_total,
        config=settings,
    )
    if echo:
        print(summary)
    info = {
        "margin_sd_prior": settings.margin_sd,
        "total_sd_prior": settings.total_sd,
        "home_shock_scale": found["home_shock_scale"],
        "away_shock_scale": found["away_shock_scale"],
        "home_shock_mean_shift": shift["home_shock_mean_shift"],
        "away_shock_mean_shift": shift["away_shock_mean_shift"],
        "seed": int(seed),
        "include_overtime": settings.include_overtime,
        "possessions_per_team_mean": settings.possessions_per_team_mean,
        "pilot_draws": pilot_n,
        "n_draws": int(n_draws),
        "target_mean_margin": float(mean_margin_home),
        "target_mean_total": float(mean_total),
        "target_margin_sd": settings.margin_sd,
        "target_total_sd": settings.total_sd,
        "pilot_mean_margin": shift["pilot_mean_margin"],
        "pilot_mean_total": shift["pilot_mean_total"],
        "full_mean_margin": float(margin.mean()),
        "full_sd_margin": float(np.std(margin, ddof=0)),
        "full_mean_total": float(total.mean()),
        "full_sd_total": float(np.std(total, ddof=0)),
        "make_prob": settings.make_prob,
        "shock_link": "logit",
        "foul_per_chance": settings.foul_per_chance,
        "shooting_foul_share": settings.shooting_foul_share,
        "ft_make_prob": settings.ft_make_prob,
        "calibration_draws": found["n_draws"],
        "calibration_sim_margin_sd": found["sim_margin_sd"],
        "calibration_sim_total_sd": found["sim_total_sd"],
        "summary_line": summary,
        "overtime_default": True,
        "notes": (
            "Scales and the mean shift were fit on the tiny model only. "
            "Priors 12.5 and 18 were not fit. No config file was written."
        ),
    }
    frame.attrs["calibration"] = info
    return frame, info
