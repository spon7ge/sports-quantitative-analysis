"""Layer 2 and Layer 3 as one within-game process.

A player's minutes are the time he survives on the floor. Fouls, the
margin path, stint length, timeouts, and a rare injury or ejection all
pull him off that clock. Points that accrue only while he is on it then
move with his minutes. A whole-game template is one sample. Each
player-tick is a sample for these hazards.

The margin series is an input. Layer 1's final margin is the last tick,
and closing lineups read the last six minutes rather than that tick alone.
This module does not invent a path from the final margin.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from game_rotations.checks import _binary, _player_key
from game_rotations.participation import draw_script_availability
from role_context import OT_MIN, REG_MIN

# Six personal fouls is the league disqualification. Spread across 48
# minutes, that is the pace a player can keep without sitting.
FOUL_OUT = 6
FOUL_BUDGET = 6.0
# Two points of cushion so a starter does not re-enter on the same
# crossing that just sent him to the bench.
BLOWOUT_HYSTERESIS = 2.0
# Without a short rest, the starter is the first eligible name and the
# substitution would not change the floor.
REST_MINUTES = 2.0
PERIOD_MIN = REG_MIN / 4
# 2025-26 Rule 5.VI. Seven charged timeouts in regulation, at most four
# in the fourth period and two after the three-minute mark. Each overtime
# period allows two, and regulation leftovers do not carry. Two mandatory
# timeouts per regulation period, at the first dead ball after 6:59 and
# again after 2:59. On a one-minute clock those marks are local elapsed
# 5 and 9. A request past the cap is a technical; this walk skips it.
REGULATION_TIMEOUTS = 7
FOURTH_PERIOD_TIMEOUTS = 4
LATE_FOURTH_TIMEOUTS = 2
OVERTIME_TIMEOUTS = 2
LATE_FOURTH_ELAPSED = 45.0
MANDATORY_FIRST = 5.0
MANDATORY_SECOND = 9.0
# Fixed scale so the threshold's level and slope are identified.
# A free steepness trades off one-for-one with both.
FIT_STEEPNESS = 2.0
# A handful of ejections should not become a large probability.
EXIT_PRIOR_HITS = 0.5
EXIT_PRIOR_GAMES = 20.0
RETURN_PRIOR_HITS = 1.0
RETURN_PRIOR_CHANCES = 2.0
# On the standardized design. A timeout that always coincides with the sub
# would otherwise push its slope without a bound.
_RIDGE = 1e-3
_REASONS = frozenset(
    {"rotation", "foul_trouble", "blowout", "injury", "ejection", "censored"}
)
_TICK_COLUMNS = (
    "game_id",
    "team_id",
    "player_id",
    "stint_minutes",
    "fatigue_minutes",
    "timeout",
    "rotation_sub",
    "fouls",
    "elapsed_minutes",
    "foul_trouble_exit",
    "margin",
    "minutes_left",
    "is_starter",
    "blowout_exit",
    "injury_exit",
    "ejection_exit",
    "blowout_benched",
    "inside_threshold",
    "returned",
)
_STINT_COLUMNS = (
    "game_id",
    "team_id",
    "player_id",
    "is_starter",
    "start_elapsed",
    "end_elapsed",
    "game_minutes",
    "margin",
    "fouls",
    "timeout",
    "reason",
)


@dataclass(frozen=True)
class StintHazard:
    """Logit of a rotation sub on one tick the player is still at risk.

    The four numbers are the intercept and the slopes on minutes into the
    current stint, minutes already played in the game, and a timeout tick.
    """

    intercept: float
    stint_minutes: float
    fatigue: float
    timeout: float
    margin: float = 0.0
    minutes_left: float = 0.0
    starter_margin: float = 0.0
    foul_ahead: float = 0.0


@dataclass(frozen=True)
class ReplacementModel:
    """Smoothed observed outgoing/incoming substitution preferences."""

    pairs: tuple[tuple[object, object, float], ...] = ()
    positions: tuple[tuple[str, str, float], ...] = ()


@dataclass(frozen=True)
class TimeoutProcess:
    """Per-tick chance this team is charged, plus the observed count mix.

    margin is the slope on the absolute margin. lead is the slope on this
    team's signed margin, so a trailer and a leader need not call together.
    counts describe past games. The sampler does not draw that count.
    """

    intercept: float = 0.0
    elapsed: float = 0.0
    margin: float = 0.0
    counts: tuple[int, ...] = (0,)
    count_probabilities: tuple[float, ...] = (1.0,)
    lead: float = 0.0


@dataclass(frozen=True)
class FoulContextProcess:
    """Log-rate multipliers for bonus state and opponent foul drawing."""

    bonus: float = 0.0
    opponent: float = 0.0
    opponent_center: float = 0.0


@dataclass(frozen=True)
class FoulProcess:
    """Logit of sitting, given how far the foul count is ahead of pace."""

    intercept: float
    ahead: float


@dataclass(frozen=True)
class BlowoutRule:
    """Starters leave once the lead clears cushion + per_minute * minutes left.

    exit_steepness is the logit slope on that gap. return_probability is
    the chance, per tick, that a benched starter comes back once the lead
    is back inside the threshold by the hysteresis.
    """

    cushion: float
    per_minute: float
    exit_steepness: float
    return_probability: float


@dataclass(frozen=True)
class ExitMixture:
    """One latent per player-game, not a residual in the minute equation.

    injury_rate and ejection_rate are probabilities. An exit time is then
    uniform between exit_lo and exit_hi as fractions of the regulation game.
    """

    injury_rate: float
    ejection_rate: float
    exit_lo: float
    exit_hi: float


@dataclass(frozen=True)
class ClosingRule:
    """Closers follow the share of the late window inside close_margin.

    late_minutes is six because that is the window coaches use to choose
    a closing five. The final margin is only the last tick of that window.
    """

    late_minutes: float = 6.0
    close_margin: float = 8.0
    closeness_share: float = 0.5


@dataclass(frozen=True)
class RotationProcess:
    stint: StintHazard
    foul: FoulProcess
    blowout: BlowoutRule
    exits: ExitMixture
    closing: ClosingRule
    replacement: ReplacementModel = field(default_factory=ReplacementModel)
    feed_driven: bool = False
    timeout_model: TimeoutProcess = field(default_factory=TimeoutProcess)
    foul_context: FoulContextProcess = field(default_factory=FoulContextProcess)


@dataclass(frozen=True)
class RotationDraw:
    """One row per simulation, players in roster order.

    late_closeness is a property of the supplied path, so it is shared.
    """

    minutes: np.ndarray
    fouls: np.ndarray
    points: np.ndarray
    exit_reason: tuple[tuple[str, ...], ...]
    segments: tuple[tuple[dict, ...], ...]
    late_closeness: float
    n_ticks: int


def ahead_of_foul_pace(fouls, elapsed_minutes) -> np.ndarray:
    """Fouls above the straight line from zero to a foul-out at the buzzer."""

    count = np.asarray(fouls, dtype=float)
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    if not np.isfinite(count).all() or not np.isfinite(elapsed).all():
        raise ValueError("fouls and elapsed minutes must be finite")
    if (elapsed < 0).any():
        raise ValueError("elapsed minutes must be nonnegative")
    return count - FOUL_BUDGET * elapsed / REG_MIN


def blowout_threshold(minutes_left, rule: BlowoutRule) -> np.ndarray:
    """Lead, in points, at which starters become expendable."""

    _check_blowout(rule)
    left = np.asarray(minutes_left, dtype=float)
    if not np.isfinite(left).all() or (left < 0).any():
        raise ValueError("minutes_left must be finite and nonnegative")
    return rule.cushion + rule.per_minute * left


def late_closeness(margin_path, dt: float, rule: ClosingRule) -> float:
    """Share of the late window whose absolute margin is still close.

    A zero-length window has no blowout ticks in it, so the share is 1.
    The simulator still requires a positive window before it changes closers.
    """

    step = _dt(dt)
    path = _played_path(margin_path, step)
    _check_closing(rule)
    if rule.late_minutes == 0:
        return 1.0
    elapsed = np.arange(len(path)) * step
    late = elapsed >= (len(path) * step - rule.late_minutes)
    if not late.any():
        raise ValueError("late window is longer than the margin path")
    return float(np.mean(np.abs(path[late]) <= rule.close_margin))


def expand_stints(stints: pd.DataFrame, *, dt: float = 1.0) -> pd.DataFrame:
    """One player-tick per minute on the floor.

    The sub reason is written on the last tick only. Earlier ticks are
    survivals. Margin and fouls are held at the stint's ending values:
    a path that moves inside the stint has to be passed as ticks instead.
    """

    frame = _table(stints, _STINT_COLUMNS, "stints")
    step = _dt(dt)
    rows = []
    for stint in frame.itertuples(index=False):
        reason = str(stint.reason)
        if reason not in _REASONS:
            raise ValueError(f"unknown stint reason {stint.reason!r}")
        start = float(stint.start_elapsed)
        end = float(stint.end_elapsed)
        game_minutes = float(stint.game_minutes)
        if not all(np.isfinite(value) for value in (start, end, game_minutes)):
            raise ValueError("stint times must be finite")
        if start < 0 or end <= start or end > game_minutes + 1e-8:
            raise ValueError("stint must sit inside the game")
        if abs((end - start) / step - round((end - start) / step)) > 1e-8:
            raise ValueError("stint length must be a whole number of ticks")
        cursor = start
        while cursor < end - 1e-8:
            last = cursor + step >= end - 1e-8
            rows.append(
                {
                    "game_id": stint.game_id,
                    "team_id": stint.team_id,
                    "player_id": stint.player_id,
                    "stint_minutes": cursor - start,
                    "fatigue_minutes": cursor,
                    "timeout": float(stint.timeout) if last else 0.0,
                    "rotation_sub": float(last and reason == "rotation"),
                    "fouls": float(stint.fouls),
                    "elapsed_minutes": cursor,
                    "foul_trouble_exit": float(last and reason == "foul_trouble"),
                    "margin": float(stint.margin),
                    "minutes_left": game_minutes - cursor,
                    "is_starter": stint.is_starter,
                    "blowout_exit": float(last and reason == "blowout"),
                    "injury_exit": float(last and reason == "injury"),
                    "ejection_exit": float(last and reason == "ejection"),
                    "blowout_benched": 0.0,
                    "inside_threshold": 0.0,
                    "returned": 0.0,
                }
            )
            cursor += step
    if not rows:
        raise ValueError("stints did not contain any time on the floor")
    return pd.DataFrame(rows)


def fit_rotation_process(ticks: pd.DataFrame) -> tuple[RotationProcess, dict]:
    """Fit direct sit and replacement behavior on feed-derived player-ticks.

    The late window and the 8-point band are the coaching rule, not a
    coefficient. Estimating them from the same ticks would turn the
    conditioner into another fitted template.
    """

    frame = _table(ticks, _TICK_COLUMNS, "player ticks")
    _binary(frame["timeout"], "timeout")
    sit = _binary(frame["sit"], "sit") if "sit" in frame else _binary(
        frame["rotation_sub"], "rotation_sub"
    )
    foul_exit = _binary(frame["foul_trouble_exit"], "foul_trouble_exit")
    starter = _binary(frame["is_starter"], "is_starter")
    blowout_exit = _binary(frame["blowout_exit"], "blowout_exit")
    injury = _binary(frame["injury_exit"], "injury_exit")
    ejection = _binary(frame["ejection_exit"], "ejection_exit")
    benched = _binary(frame["blowout_benched"], "blowout_benched")
    inside = _binary(frame["inside_threshold"], "inside_threshold")
    returned = _binary(frame["returned"], "returned")
    for name in (
        "stint_minutes",
        "fatigue_minutes",
        "fouls",
        "elapsed_minutes",
        "margin",
        "minutes_left",
    ):
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must be finite")
        frame[name] = values

    ahead = ahead_of_foul_pace(frame["fouls"], frame["elapsed_minutes"])
    absolute_margin = np.abs(frame["margin"].to_numpy(dtype=float))
    stint_beta = _logit_mle(
        np.column_stack(
            [
                np.ones(len(frame)),
                frame["stint_minutes"],
                frame["fatigue_minutes"],
                frame["timeout"].to_numpy(dtype=float),
                absolute_margin,
                frame["minutes_left"].to_numpy(dtype=float),
                starter.astype(float) * absolute_margin,
                ahead,
            ]
        ),
        sit.astype(float),
    )
    feed_driven = "sit" in frame
    if feed_driven:
        foul_process = FoulProcess(-20.0, 0.0)
        blowout_rule = BlowoutRule(80.0, 0.0, FIT_STEEPNESS, 0.0)
    else:
        foul_beta = _logit_mle(
            np.column_stack([np.ones(len(frame)), ahead]),
            foul_exit.astype(float),
        )
        foul_process = FoulProcess(*map(float, foul_beta))
        starter_mask = np.asarray(starter, dtype=bool)
        cushion, per_minute = _fit_blowout(
            frame["margin"].to_numpy(dtype=float)[starter_mask],
            frame["minutes_left"].to_numpy(dtype=float)[starter_mask],
            blowout_exit[starter_mask].astype(float),
        )
        chances = benched & inside
        returns = float(returned[chances].sum()) if chances.any() else 0.0
        return_probability = (returns + RETURN_PRIOR_HITS) / (
            float(chances.sum()) + RETURN_PRIOR_CHANCES
        )
        blowout_rule = BlowoutRule(
            cushion, per_minute, FIT_STEEPNESS, return_probability
        )
    exits = _fit_exits(frame, injury, ejection)
    process = RotationProcess(
        stint=StintHazard(*map(float, stint_beta)),
        foul=foul_process,
        blowout=blowout_rule,
        exits=exits,
        closing=ClosingRule(),
        replacement=_fit_replacements(frame, sit),
        feed_driven=feed_driven,
        timeout_model=_fit_timeout_process(frame) if feed_driven else TimeoutProcess(),
        foul_context=_fit_foul_context(frame) if feed_driven else FoulContextProcess(),
    )
    _check_process(process)
    team_games = frame.groupby(["game_id", "team_id"], sort=False).ngroups
    diagnostics = {
        "n_player_ticks": int(len(frame)),
        "n_team_games": int(team_games),
        "ticks_per_team_game": float(len(frame) / team_games),
    }
    return process, diagnostics


def shared_timeouts(process, environment, rng):
    """Stoppages both walks see. Each team draws its own charged timeouts.

    The opponent's margin is the negation of the supplied path. A whistle
    is the union of the two charges, so the decisions are not copies.
    """

    paths = environment.attrs.get("margin_path")
    if not isinstance(paths, (list, tuple)) or len(paths) != len(environment):
        raise ValueError("environment needs one margin path per simulation")
    if not isinstance(process, RotationProcess):
        raise ValueError("process must be a RotationProcess")
    _check_process(process)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy Generator")
    home_flags = (
        environment["is_home"]
        if "is_home" in environment.columns
        else pd.Series(True, index=environment.index)
    )
    marks = []
    for row, path in enumerate(paths):
        if not process.feed_driven:
            marks.append(np.array([], dtype=float))
            continue
        flag = pd.to_numeric(home_flags.iloc[row], errors="coerce")
        reference_is_home = True if pd.isna(flag) else bool(flag)
        stoppages, _, _ = timeout_decisions(
            process, path, rng, reference_is_home=reference_is_home
        )
        marks.append(stoppages)
    return marks


def timeout_decisions(
    process,
    margin_path,
    rng,
    *,
    reference_is_home=True,
    dt=1.0,
):
    """Charges for this path and for the sign-flipped path.

    The first array is the shared stoppage. The second is the reference
    team. The third is the opponent. Mandatory timeouts are charged here,
    because they need both inventories and a home team.
    """

    if not isinstance(process, RotationProcess):
        raise ValueError("process must be a RotationProcess")
    _check_process(process)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy Generator")
    if not isinstance(reference_is_home, (bool, np.bool_)):
        raise ValueError("reference_is_home must be true or false")
    step = _dt(dt)
    path = _played_path(margin_path, step)
    _check_timeout_counts(process.timeout_model)
    reference, opponent = _charged_timeouts(
        process.timeout_model, path, rng, bool(reference_is_home), step
    )
    stoppages = np.unique(np.concatenate([reference, opponent]))
    return stoppages, reference, opponent


def minutes_from_process(process, role, environment, rng, timeouts=None, lineup_model=None):
    """Minutes and segments for one roster, one path per Layer 1 row.

    Unavailable players are left off the floor. The returned minute frame
    keeps every player on ``role``, in that order, so Layer 4 can align it.
    ``timeouts`` is one array of shared stoppages per simulation. Pass the
    same arrays to both teams: either whistle stops the clock.
    ``lineup_model``, when supplied, replaces the independent sit hazards
    with the lineup-aware walk and still returns this same minute frame
    and segment list.
    """

    paths = environment.attrs.get("margin_path")
    if not isinstance(paths, (list, tuple)) or len(paths) != len(environment):
        raise ValueError("environment needs one margin path per simulation")
    if "player_id" not in role.columns or "is_starter" not in role.columns:
        raise ValueError("role needs player_id and is_starter")
    available = (
        role["available"].to_numpy() == 1
        if "available" in role.columns
        else np.ones(len(role), dtype=bool)
    )
    if int(available.sum()) < 5:
        raise ValueError("rotation process needs five available players")
    base = np.repeat(available[None, :], len(environment), axis=0)
    if {"close_rate", "blowout_rate"} <= set(role.columns):
        margins = (
            pd.to_numeric(environment["team_margin"], errors="coerce").to_numpy(
                dtype=float
            )
            if "team_margin" in environment
            else np.asarray([path[-1] for path in paths], dtype=float)
        )
        active_draws = draw_script_availability(role, margins, base, rng)
    else:
        active_draws = base
    total = np.zeros((len(environment), len(role)))
    schedules = []
    positions = {
        player: index for index, player in enumerate(role["player_id"].tolist())
    }
    if timeouts is not None and len(timeouts) != len(paths):
        raise ValueError("timeouts need one set of times per simulation")
    for row, path in enumerate(paths):
        active = role.loc[active_draws[row]].reset_index(drop=True)
        roster = pd.DataFrame(
            {
                "player_id": active["player_id"].tolist(),
                "is_starter": active["is_starter"].to_numpy(),
            }
        )
        for name in (
            "position",
            "sit_bias",
            "opponent_foul_draw",
            "team_id",
            "foul_rate",
            "points_per_minute",
            "injury_rate",
            "ejection_rate",
            "foul_sit_rate",
            "opening_fouls",
        ):
            if name in active:
                roster[name] = active[name].to_numpy()
        if "opp_foul_draw_10" in active:
            roster["opponent_foul_draw"] = active["opp_foul_draw_10"].to_numpy()
        if {"pf_mean_10", "min_mean_10"} <= set(active.columns):
            played = pd.to_numeric(active["min_mean_10"], errors="coerce").to_numpy(
                dtype=float
            )
            fouls = pd.to_numeric(active["pf_mean_10"], errors="coerce").to_numpy(
                dtype=float
            )
            played = np.where(np.isfinite(played), played, 0.0)
            fouls = np.where(np.isfinite(fouls), fouls, 0.0)
            roster["foul_rate"] = np.clip(
                fouls / np.maximum(played, 1.0), 0.0, 0.5
            )
        marks = None if timeouts is None else timeouts[row]
        draw = simulate_rotations(
            process, roster, path, rng, timeouts=marks, lineup_model=lineup_model
        )
        columns = [positions[player] for player in roster["player_id"]]
        total[row, columns] = draw.minutes[0]
        schedules.append(draw.segments[0])
    minutes = pd.DataFrame(
        total, index=environment.index, columns=list(role["player_id"])
    )
    return minutes, schedules


def sample_timeout_times(
    model: TimeoutProcess,
    margin_path,
    rng: np.random.Generator,
    *,
    dt: float = 1.0,
) -> np.ndarray:
    """One team's charged timeouts, capped by the 2025-26 inventory.

    Each tick is its own draw. The stored count distribution is a
    diagnostic and is not the number of marks. A lone sample has no
    opponent and no mandatory whistle. Pass shared_timeouts for both.
    """

    if not isinstance(model, TimeoutProcess):
        raise ValueError("timeout model has the wrong type")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy Generator")
    step = _dt(dt)
    path = _played_path(margin_path, step)
    _check_timeout_counts(model)
    calls = []
    for tick, lead in enumerate(path):
        elapsed = float(tick * step)
        if not _timeout_allowed(elapsed, calls):
            continue
        if rng.random() < _call_probability(model, elapsed, lead):
            calls.append(elapsed)
    return np.asarray(calls, dtype=float)


def _charged_timeouts(model, path, rng, reference_is_home, step):
    home_margin = path if reference_is_home else -path
    away_margin = -home_margin
    calls = {"home": [], "away": []}
    margins = {"home": home_margin, "away": away_margin}
    period_charges = {}
    for tick in range(len(path)):
        elapsed = float(tick * step)
        period, origin = _period_origin(elapsed)
        events = period_charges.setdefault(period, [])
        if period <= 4:
            _place_mandatory(calls, events, elapsed, origin)
        for side in ("home", "away"):
            if _charged_now(calls[side], elapsed):
                continue
            if not _timeout_allowed(elapsed, calls[side]):
                continue
            probability = _call_probability(model, elapsed, margins[side][tick])
            if rng.random() < probability:
                calls[side].append(elapsed)
                events.append((side, elapsed))
    reference_side = "home" if reference_is_home else "away"
    opponent_side = "away" if reference_is_home else "home"
    return (
        np.asarray(calls[reference_side], dtype=float),
        np.asarray(calls[opponent_side], dtype=float),
    )


def _place_mandatory(calls, events, elapsed, origin):
    _place_window(calls, events, elapsed, origin, MANDATORY_FIRST, first=True)
    _place_window(calls, events, elapsed, origin, MANDATORY_SECOND, first=False)


def _place_window(calls, events, elapsed, origin, mark, *, first):
    # Neither team called before 6:59: charge home. Still short of two
    # before 2:59: charge the team that has not yet been charged.
    if elapsed + 1e-9 < origin + mark:
        return
    before = [item for item in events if item[1] < origin + mark - 1e-6]
    if any(item[1] >= origin + mark - 1e-6 for item in events):
        return
    if first:
        if before:
            return
        target = "home"
    elif len(before) >= 2:
        return
    else:
        charged = {item[0] for item in before}
        if charged == {"home"}:
            target = "away"
        elif "home" not in charged:
            target = "home"
        else:
            return
    if _take_timeout(calls[target], elapsed):
        events.append((target, elapsed))


def _take_timeout(calls, elapsed):
    if not _timeout_allowed(elapsed, calls):
        return False
    calls.append(float(elapsed))
    return True


def _charged_now(calls, elapsed):
    return any(abs(mark - elapsed) <= 1e-6 for mark in calls)


def _period_origin(elapsed):
    if elapsed < REG_MIN:
        period = int(elapsed // PERIOD_MIN) + 1
        return period, (period - 1) * PERIOD_MIN
    overtime = int((elapsed - REG_MIN) // OT_MIN)
    return 5 + overtime, REG_MIN + overtime * OT_MIN


def _call_probability(model, elapsed, lead):
    eta = (
        model.intercept
        + model.elapsed * (float(elapsed) / REG_MIN)
        + model.margin * abs(float(lead))
        + model.lead * float(lead)
    )
    return float(_sigmoid(eta))


def _timeout_allowed(elapsed, taken) -> bool:
    elapsed = float(elapsed)
    marks = [float(mark) for mark in taken]
    if elapsed < REG_MIN:
        regulation = [mark for mark in marks if mark < REG_MIN]
        if len(regulation) >= REGULATION_TIMEOUTS:
            return False
        fourth_start = 3 * PERIOD_MIN
        if elapsed >= fourth_start:
            fourth = [mark for mark in regulation if mark >= fourth_start]
            if len(fourth) >= FOURTH_PERIOD_TIMEOUTS:
                return False
            if elapsed >= LATE_FOURTH_ELAPSED:
                late = [mark for mark in fourth if mark >= LATE_FOURTH_ELAPSED]
                if len(late) >= LATE_FOURTH_TIMEOUTS:
                    return False
        return True
    overtime = int((elapsed - REG_MIN) // OT_MIN)
    start = REG_MIN + overtime * OT_MIN
    end = start + OT_MIN
    used = [mark for mark in marks if start <= mark < end]
    return len(used) < OVERTIME_TIMEOUTS


def _check_timeout_counts(model):
    counts = np.asarray(model.counts, dtype=int)
    probabilities = np.asarray(model.count_probabilities, dtype=float)
    if (
        counts.ndim != 1
        or counts.size == 0
        or probabilities.shape != counts.shape
        or (counts < 0).any()
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isclose(probabilities.sum(), 1.0)
    ):
        raise ValueError("timeout count distribution is invalid")


def simulate_rotations(
    process: RotationProcess,
    roster: pd.DataFrame,
    margin_path,
    rng: np.random.Generator,
    *,
    n: int = 1,
    timeouts=None,
    dt: float = 1.0,
    lineup_model=None,
) -> RotationDraw:
    """Draw minutes and segments for one team, conditional on the path.

    n repeats share the path and differ only in the hazards. Pass a new
    path for a different script. Positive margin means this team leads.
    An omitted timeout list on a feed-driven process is this team's own
    charged timeouts. It leaves out the opponent's whistle and the
    mandatory. Pass the union from shared_timeouts when both teams walk.
    """

    if not isinstance(process, RotationProcess):
        raise ValueError("process must be a RotationProcess")
    _check_process(process)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy Generator")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError("n must be a positive integer")
    step = _dt(dt)
    path = _played_path(margin_path, step)
    if lineup_model is not None:
        from game_rotations.lineup_sim import simulate_lineup_rotations

        return simulate_lineup_rotations(
            lineup_model,
            roster,
            path,
            rng,
            n=int(n),
            timeouts=None if timeouts is None else _timeouts(timeouts),
            dt=step,
            exits=process.exits,
            sample_timeouts=timeouts is None and process.feed_driven,
            timeout_model=process.timeout_model,
        )
    length = len(path) * step
    fixed_marks = None if timeouts is None else _timeouts(timeouts)
    (
        players,
        starter,
        foul_rate,
        scoring,
        injury_rate,
        ejection_rate,
        positions,
        sit_bias,
        opponent_foul_draw,
    ) = _roster(roster)
    if len(players) < 5:
        raise ValueError("every rotation needs at least five players")
    if injury_rate is None:
        injury_rate = np.full(len(players), process.exits.injury_rate)
    if ejection_rate is None:
        ejection_rate = np.full(len(players), process.exits.ejection_rate)
    if np.any(injury_rate + ejection_rate > 1):
        raise ValueError("injury and ejection rates must sum to at most 1")
    closeness = late_closeness(path, step, process.closing)
    close_late = (
        process.closing.late_minutes > 0
        and closeness >= process.closing.closeness_share
    )
    minutes = np.zeros((int(n), len(players)))
    fouls = np.zeros((int(n), len(players)))
    points = np.zeros((int(n), len(players)))
    reasons = []
    schedules = []
    for _ in range(int(n)):
        marks = (
            sample_timeout_times(process.timeout_model, path, rng, dt=step)
            if fixed_marks is None and process.feed_driven
            else (
                np.array([], dtype=float)
                if fixed_marks is None
                else fixed_marks
            )
        )
        if process.feed_driven or process.replacement.pairs:
            played, foul_count, scored, reason, schedule = _one_game_feed(
                process,
                players,
                starter,
                foul_rate,
                scoring,
                injury_rate,
                ejection_rate,
                positions,
                sit_bias,
                opponent_foul_draw,
                path,
                marks,
                step,
                close_late,
                rng,
            )
        else:
            played, foul_count, scored, reason, schedule = _one_game(
                process,
                players,
                starter,
                foul_rate,
                scoring,
                injury_rate,
                ejection_rate,
                path,
                marks,
                step,
                close_late,
                rng,
            )
        _require_minutes(played, length)
        _require_schedule(schedule, players)
        minutes[len(reasons)] = played
        fouls[len(reasons)] = foul_count
        points[len(reasons)] = scored
        reasons.append(tuple(reason))
        schedules.append(tuple(schedule))
    return RotationDraw(
        minutes=minutes,
        fouls=fouls,
        points=points,
        exit_reason=tuple(reasons),
        segments=tuple(schedules),
        late_closeness=closeness,
        n_ticks=len(path),
    )


def _one_game_feed(
    process,
    players,
    starter,
    foul_rate,
    scoring,
    injury_rate,
    ejection_rate,
    positions,
    sit_bias,
    opponent_foul_draw,
    path,
    timeouts,
    dt,
    close_late,
    rng,
):
    """Stateful feed-driven walk: a sit replaces one named outgoing player."""

    count = len(players)
    length = len(path) * dt
    kind, exit_at = _draw_exits(
        injury_rate,
        ejection_rate,
        process.exits,
        length,
        rng,
    )
    gone = np.zeros(count, dtype=bool)
    rest_until = np.full(count, -1.0)
    stint = np.zeros(count)
    fatigue = np.zeros(count)
    fouls = np.zeros(count)
    minutes = np.zeros(count)
    points = np.zeros(count)
    reason = [""] * count
    on = _compose(~gone, starter)
    on = _position_safe_start(on, ~gone, positions)
    pieces = []
    period_fouls = 0
    current_period = 0
    for tick, margin in enumerate(path):
        elapsed = tick * dt
        left = length - elapsed
        period = int(elapsed // PERIOD_MIN) + 1 if elapsed < REG_MIN else (
            5 + int((elapsed - REG_MIN) // OT_MIN)
        )
        if period != current_period:
            current_period = period
            period_fouls = 0
        due = on & ~gone & (elapsed >= exit_at)
        _mark(reason, _take_gone(gone, due), kind)
        on &= ~gone
        on = _fill_feed_lineup(
            on,
            gone,
            rest_until,
            elapsed,
            players,
            positions,
            process.replacement,
            starter,
            rng,
            outgoing=np.flatnonzero(due),
        )
        closing_now = close_late and elapsed >= length - process.closing.late_minutes
        if closing_now:
            rest_until[starter & ~gone] = -1.0
            on = _bring_back_starters(
                on,
                starter,
                gone,
                positions,
                players,
                process.replacement,
                rng,
            )
        # Either whistle stops the clock. The hazard is P(sit | stoppage).
        timeout = float(np.any((timeouts >= elapsed) & (timeouts < elapsed + dt)))
        ahead = fouls - FOUL_BUDGET * elapsed / REG_MIN
        absolute = abs(float(margin))
        eta = (
            process.stint.intercept
            + process.stint.stint_minutes * stint
            + process.stint.fatigue * fatigue
            + process.stint.timeout * timeout
            + process.stint.margin * absolute
            + process.stint.minutes_left * left
            + process.stint.starter_margin * starter * absolute
            + process.stint.foul_ahead * ahead
            + sit_bias
        )
        protected = starter if closing_now else np.zeros(count, dtype=bool)
        wants = np.flatnonzero(on & ~protected)
        uniforms = rng.random(count)
        wants = wants[uniforms[wants] < _sigmoid(eta[wants])]
        for outgoing in wants:
            candidates = (
                ~on
                & ~gone
                & (elapsed + 1e-9 >= rest_until)
            )
            incoming = _choose_incoming(
                outgoing,
                candidates,
                on,
                players,
                positions,
                process.replacement,
                rng,
            )
            if incoming is None:
                # He stays. Clearing the spot would leave four on the floor.
                continue
            on[outgoing] = False
            on[incoming] = True
            rest_until[outgoing] = elapsed + dt + REST_MINUTES
        _require_five(on, players, ~gone & (elapsed + 1e-9 >= rest_until))
        minutes[on] += dt
        fatigue[on] += dt
        stint = np.where(on, stint + dt, 0.0)
        bonus = float(period_fouls >= 5)
        multiplier = np.exp(
            process.foul_context.bonus * bonus
            + process.foul_context.opponent
            * (opponent_foul_draw - process.foul_context.opponent_center)
        )
        contextual_rate = np.clip(foul_rate * multiplier, 0.0, 2.0)
        new_fouls = rng.poisson(contextual_rate * dt) * on
        fouls += new_fouls
        period_fouls += int(new_fouls.sum())
        points += rng.poisson(scoring * dt) * on
        fouled_out = (fouls >= FOUL_OUT) & ~gone
        _mark(reason, _take_gone(gone, fouled_out), np.full(count, "foul_out"))
        pieces.append(_piece(tick, dt, on, players))
    schedule = _collapse(pieces)
    _require_schedule(schedule, players)
    _require_minutes(minutes, length)
    return minutes, fouls, points, reason, schedule


def _fill_feed_lineup(
    on,
    gone,
    rest_until,
    elapsed,
    players,
    positions,
    replacement,
    starter,
    rng,
    outgoing,
):
    """Fill back to five. End one rest window when that is the only way."""

    result = on.copy()
    missing = 5 - int(result.sum())
    sources = list(outgoing)
    while missing > 0:
        source = sources[0] if sources else None
        candidates = ~result & ~gone & (elapsed + 1e-9 >= rest_until)
        incoming = _choose_incoming(
            source, candidates, result, players, positions, replacement, rng
        )
        if incoming is None:
            resting = np.flatnonzero(~result & ~gone & (rest_until > elapsed))
            if resting.size:
                rank = starter[resting].astype(np.int8)
                rest_until[resting[np.argsort(rank, kind="stable")][0]] = -1.0
                continue
            incoming = _choose_incoming(
                source,
                candidates,
                result,
                players,
                positions,
                replacement,
                rng,
                allow_invalid_position=True,
            )
        if incoming is None:
            raise ValueError(
                "rotation is invalid: fewer than five available players"
            )
        if sources:
            sources.pop(0)
        result[incoming] = True
        missing -= 1
    return result


def _bring_back_starters(on, starter, gone, positions, players, replacement, rng):
    result = on.copy()
    for incoming in np.flatnonzero(starter & ~gone & ~result):
        outgoing_pool = np.flatnonzero(result & ~starter)
        changed = False
        for outgoing in outgoing_pool:
            proposed = result.copy()
            proposed[outgoing] = False
            proposed[incoming] = True
            if _valid_position_five(proposed, positions):
                result = proposed
                changed = True
                break
        if not changed:
            continue
    return result


def _choose_incoming(
    outgoing,
    candidates,
    on,
    players,
    positions,
    replacement,
    rng,
    allow_invalid_position=False,
):
    """Pick who enters, or nothing if that sit cannot keep a legal five.

    A historical pair comes first, then a position match, then the player
    the stayers have already brought in, then any eligible name that leaves
    five. None means the caller keeps the outgoing player on the floor.
    """

    current = int(np.asarray(on, dtype=bool).sum())
    leaving = outgoing is not None and bool(on[int(outgoing)])
    strict = []
    rescue = []
    for candidate in np.flatnonzero(candidates):
        proposed = on.copy()
        if leaving:
            proposed[int(outgoing)] = False
        proposed[int(candidate)] = True
        new_count = int(proposed.sum())
        # A substitution swaps, or fills a hole. It never opens one.
        if new_count > 5 or new_count < current:
            continue
        rescue.append(int(candidate))
        if new_count == 5 and not _valid_position_five(proposed, positions):
            continue
        strict.append(int(candidate))
    if strict:
        choices = strict
    elif allow_invalid_position:
        choices = rescue
    else:
        choices = []
    if not choices:
        return None
    weights = _incoming_weights(
        choices,
        outgoing,
        on,
        leaving,
        players,
        positions,
        replacement,
    )
    if not np.any(weights > 0):
        return int(choices[0])
    weights /= weights.sum()
    return int(rng.choice(np.asarray(choices, dtype=int), p=weights))


def _incoming_weights(
    choices, outgoing, on, leaving, players, positions, replacement
):
    pair_weights = {
        (_player_key(player_out), _player_key(player_in)): float(weight)
        for player_out, player_in, weight in replacement.pairs
    }
    position_weights = {
        (str(position_out).upper(), str(position_in).upper()): float(weight)
        for position_out, position_in, weight in replacement.positions
    }
    weights = np.zeros(len(choices), dtype=float)
    if outgoing is not None:
        out_key = _player_key(players[int(outgoing)])
        out_position = str(positions[int(outgoing)]).upper()
        for i, candidate in enumerate(choices):
            weights[i] = pair_weights.get(
                (out_key, _player_key(players[candidate])), 0.0
            )
        if np.any(weights > 0):
            return weights
        for i, candidate in enumerate(choices):
            weights[i] = position_weights.get(
                (out_position, str(positions[candidate]).upper()),
                0.0,
            )
            if weights[i] == 0 and _position_group(out_position) == _position_group(
                positions[candidate]
            ):
                weights[i] = 1.0
        if np.any(weights > 0):
            return weights
    # Pair rows are the only learned player-to-player fit. Weight a candidate
    # by how often the players who would stay have been replaced by him.
    stayers = np.flatnonzero(np.asarray(on, dtype=bool))
    if leaving:
        stayers = stayers[stayers != int(outgoing)]
    for i, candidate in enumerate(choices):
        key = _player_key(players[candidate])
        weights[i] = sum(
            pair_weights.get((_player_key(players[stayer]), key), 0.0)
            for stayer in stayers
        )
    return weights


def _position_safe_start(on, eligible, positions):
    if _valid_position_five(on, positions):
        return on
    result = on.copy()
    frontcourt = [
        index
        for index in np.flatnonzero(eligible & ~result)
        if _position_group(positions[index]) == "frontcourt"
    ]
    guards = [
        index
        for index in np.flatnonzero(result)
        if _position_group(positions[index]) == "guard"
    ]
    if frontcourt and guards:
        result[guards[-1]] = False
        result[frontcourt[0]] = True
    if not _valid_position_five(result, positions):
        raise ValueError("rotation cannot form a position-valid five")
    return result


def _valid_position_five(on, positions):
    selected = [positions[index] for index in np.flatnonzero(on)]
    if len(selected) != 5:
        return False
    known = [_position_group(value) for value in selected if str(value).strip()]
    return not (len(known) == 5 and set(known) == {"guard"})


def _position_group(value):
    text = str(value).strip().upper()
    if text in {"PG", "SG", "G", "GUARD"}:
        return "guard"
    if text:
        return "frontcourt"
    return "unknown"


def _one_game(
    process,
    players,
    starter,
    foul_rate,
    scoring,
    injury_rate,
    ejection_rate,
    path,
    timeouts,
    dt,
    close_late,
    rng,
):
    count = len(players)
    length = len(path) * dt
    kind, exit_at = _draw_exits(
        injury_rate,
        ejection_rate,
        process.exits,
        length,
        rng,
    )
    gone = np.zeros(count, dtype=bool)
    foul_sit = np.zeros(count, dtype=bool)
    blowout_out = np.zeros(count, dtype=bool)
    rest_until = np.full(count, -1.0)
    stint = np.zeros(count)
    fatigue = np.zeros(count)
    fouls = np.zeros(count)
    minutes = np.zeros(count)
    points = np.zeros(count)
    reason = [""] * count
    on = _compose(~gone, starter)
    pieces = []
    for tick, margin in enumerate(path):
        elapsed = tick * dt
        left = length - elapsed
        due = ~gone & (elapsed >= exit_at)
        _mark(reason, _take_gone(gone, due), kind)
        on &= ~gone
        pace = FOUL_BUDGET * elapsed / REG_MIN
        foul_sit &= fouls > pace
        closing_now = close_late and elapsed >= length - process.closing.late_minutes
        if closing_now:
            blowout_out[starter & ~gone] = False
            rest_until[starter & ~gone & ~foul_sit] = -1.0
        uniforms = rng.random((4, count))
        ahead = fouls - pace
        # Zero fouls is not foul trouble. The hazard starts only once the
        # count is ahead of the six-foul pace.
        leave_foul = (
            on
            & (ahead > 0)
            & (
                uniforms[0]
                < _sigmoid(process.foul.intercept + process.foul.ahead * ahead)
            )
        )
        foul_sit |= leave_foul & (fouls < FOUL_OUT)
        threshold = process.blowout.cushion + process.blowout.per_minute * left
        gap = abs(float(margin)) - threshold
        leave_blow = (
            on
            & starter
            & (uniforms[1] < _sigmoid(process.blowout.exit_steepness * gap))
        )
        if closing_now:
            leave_blow = np.zeros(count, dtype=bool)
        blowout_out |= leave_blow
        # Either whistle stops the clock. The hazard is P(sit | stoppage).
        timeout = float(np.any((timeouts >= elapsed) & (timeouts < elapsed + dt)))
        eta = (
            process.stint.intercept
            + process.stint.stint_minutes * stint
            + process.stint.fatigue * fatigue
            + process.stint.timeout * timeout
        )
        protected = starter if closing_now else np.zeros(count, dtype=bool)
        # A rotation sub is voluntary. Decline it when the bench cannot
        # keep five players eligible; a foul or a blowout is not optional.
        wants_rest = np.flatnonzero(
            on & ~protected & ~leave_foul & ~leave_blow & (uniforms[2] < _sigmoid(eta))
        )
        for index in wants_rest:
            rest_until[index] = elapsed + dt + REST_MINUTES
            still_eligible = (
                ~gone & ~foul_sit & ~blowout_out & (elapsed + 1e-9 >= rest_until)
            )
            if int(still_eligible.sum()) < 5:
                rest_until[index] = -1.0
        inside = abs(float(margin)) + BLOWOUT_HYSTERESIS < threshold
        come_back = (
            blowout_out & inside & (uniforms[3] < process.blowout.return_probability)
        )
        blowout_out &= ~come_back
        _release_until_five(
            gone, foul_sit, blowout_out, rest_until, starter, elapsed
        )
        eligible = ~gone & ~foul_sit & ~blowout_out & (elapsed + 1e-9 >= rest_until)
        on = _compose(eligible, starter)
        _require_five(on, players, eligible)
        minutes[on] += dt
        fatigue[on] += dt
        stint = np.where(on, stint + dt, 0.0)
        fouls += rng.poisson(foul_rate * dt) * on
        points += rng.poisson(scoring * dt) * on
        fouled_out = (fouls >= FOUL_OUT) & ~gone
        _mark(reason, _take_gone(gone, fouled_out), np.full(count, "foul_out"))
        pieces.append(_piece(tick, dt, on, players))
    schedule = _collapse(pieces)
    _require_schedule(schedule, players)
    _require_minutes(minutes, length)
    return minutes, fouls, points, reason, schedule


def _draw_exits(injury_rate, ejection_rate, exits, length, rng):
    draw = rng.random(len(injury_rate))
    clock = rng.random(len(injury_rate))
    ejected = draw < ejection_rate
    injured = ~ejected & (draw < ejection_rate + injury_rate)
    fraction = exits.exit_lo + (exits.exit_hi - exits.exit_lo) * clock
    # The stored fraction is of regulation. An overtime game can run past it,
    # and a fraction of 1 still means the end of regulation.
    exit_at = np.full(len(injury_rate), np.inf)
    exit_at[injured | ejected] = np.minimum(fraction[injured | ejected], 1.0) * REG_MIN
    exit_at = np.minimum(exit_at, length)
    kind = np.full(len(injury_rate), "", dtype=object)
    kind[injured] = "injury"
    kind[ejected] = "ejection"
    return kind, exit_at


def _take_gone(gone, newly):
    """Mark players gone.

    An injury, ejection, or sixth foul is not optional. Keeping that player
    on the floor would hide a roster that can no longer field five.
    """

    taken = np.zeros(len(gone), dtype=bool)
    for index in np.flatnonzero(np.asarray(newly, dtype=bool) & ~gone):
        if int((~gone).sum()) - 1 < 5:
            raise ValueError(
                "rotation is invalid: fewer than five available players"
            )
        gone[index] = True
        taken[index] = True
    return taken


def _release_until_five(gone, foul_sit, blowout_out, rest_until, starter, elapsed):
    """Bring sitters back when a blowout, foul, or rest would leave four.

    An injury, an ejection, and a sixth foul stay on ``gone``. Rest goes
    first, then a blowout, then foul trouble. A non-starter returns before
    a starter, so the blowout benching holds when the bench is deep enough.
    """

    def eligible_count():
        available = (
            ~gone
            & ~foul_sit
            & ~blowout_out
            & (elapsed + 1e-9 >= rest_until)
        )
        return int(available.sum())

    def ordered(mask):
        index = np.flatnonzero(mask)
        rank = starter[index].astype(np.int8)
        return index[np.argsort(rank, kind="stable")]

    for index in ordered(~gone & (rest_until > elapsed)):
        if eligible_count() >= 5:
            return
        rest_until[index] = -1.0
    for index in ordered(blowout_out & ~gone):
        if eligible_count() >= 5:
            return
        blowout_out[index] = False
    for index in ordered(foul_sit & ~gone):
        if eligible_count() >= 5:
            return
        foul_sit[index] = False


def _compose(eligible, starter):
    chosen = np.zeros(len(eligible), dtype=bool)
    starters = np.flatnonzero(eligible & starter)
    chosen[starters[:5]] = True
    holes = 5 - int(chosen.sum())
    if holes:
        others = np.flatnonzero(eligible & ~chosen)
        if len(others) < holes:
            raise ValueError(
                "rotation is invalid: fewer than five available players"
            )
        chosen[others[:holes]] = True
    if int(chosen.sum()) != 5:
        raise ValueError("rotation is invalid: fewer than five available players")
    return chosen


def _require_five(on, players, eligible):
    selected = np.flatnonzero(np.asarray(on, dtype=bool))
    keys = [_player_key(players[index]) for index in selected]
    allowed = np.asarray(eligible, dtype=bool)
    if len(keys) != 5 or len(set(keys)) != 5 or not np.all(allowed[selected]):
        raise ValueError(
            "rotation failed to keep five distinct players on the floor"
        )


def _require_schedule(schedule, players):
    roster = {_player_key(player) for player in players}
    for segment in schedule:
        keys = [_player_key(player) for player in segment["players"]]
        if (
            len(keys) != 5
            or len(set(keys)) != 5
            or any(key not in roster for key in keys)
        ):
            raise ValueError(
                "rotation failed to keep five distinct players on the floor"
            )


def _require_minutes(minutes, length):
    played = np.asarray(minutes, dtype=float)
    if np.any(played < -1e-6) or np.any(played > length + 1e-6):
        raise ValueError("player minutes fall outside the game")
    if abs(float(played.sum()) - 5.0 * float(length)) > 1e-6:
        raise ValueError("rotation failed to keep five players on the clock")


def _piece(tick, dt, on, players):
    elapsed = tick * dt
    if elapsed < REG_MIN:
        period = int(elapsed // PERIOD_MIN) + 1
        origin = (period - 1) * PERIOD_MIN
    else:
        overtime = int((elapsed - REG_MIN) // OT_MIN)
        period = 5 + overtime
        origin = REG_MIN + overtime * OT_MIN
    names = [players[index] for index in np.flatnonzero(on)]
    return {
        "period": period,
        "start_min": elapsed - origin,
        "end_min": elapsed + dt - origin,
        "players": names,
    }


def _collapse(pieces):
    merged = []
    for piece in pieces:
        previous = merged[-1] if merged else None
        if (
            previous
            and previous["period"] == piece["period"]
            and previous["players"] == piece["players"]
            and abs(previous["end_min"] - piece["start_min"]) < 1e-8
        ):
            previous["end_min"] = piece["end_min"]
        else:
            merged.append(dict(piece))
    return merged


def _mark(reason, mask, labels):
    for index in np.flatnonzero(mask):
        if reason[index] == "":
            reason[index] = str(labels[index])


def _fit_blowout(margin, minutes_left, labels):
    if len(labels) < 20:
        raise ValueError("blowout threshold needs at least twenty starter ticks")
    if not np.isfinite(margin).all() or not np.isfinite(minutes_left).all():
        raise ValueError("blowout covariates must be finite")
    best = None
    absolute = np.abs(margin)
    for cushion in np.arange(4.0, 26.0, 2.0):
        for per_minute in np.arange(0.2, 1.21, 0.1):
            gap = absolute - cushion - per_minute * minutes_left
            probability = np.clip(_sigmoid(FIT_STEEPNESS * gap), 1e-6, 1 - 1e-6)
            nll = -np.sum(
                labels * np.log(probability)
                + (1.0 - labels) * np.log(1.0 - probability)
            )
            if best is None or nll < best[0]:
                best = (float(nll), float(cushion), float(per_minute))
    return best[1], best[2]


def _fit_timeout_process(frame) -> TimeoutProcess:
    # timeout is any whistle. team_timeout is this team's charge. Old rows
    # that never recorded the caller fall back to the stoppage label.
    label_name = "timeout"
    work = frame
    if "team_timeout" in frame.columns and frame["team_timeout"].notna().any():
        known = frame.loc[frame["team_timeout"].notna()]
        if not known.empty:
            work = known
            label_name = "team_timeout"
    team_ticks = work.groupby(
        ["game_id", "team_id", "elapsed_minutes"], sort=False, as_index=False
    ).agg(timeout=(label_name, "max"), margin=("margin", "mean"))
    labels = _binary(team_ticks["timeout"], "timeout")
    elapsed = team_ticks["elapsed_minutes"].to_numpy(dtype=float) / REG_MIN
    signed = team_ticks["margin"].to_numpy(dtype=float)
    absolute = np.abs(signed)
    if labels.min() == labels.max():
        rate = (float(labels.sum()) + 0.5) / (len(labels) + 1.0)
        beta = np.array([np.log(rate / (1.0 - rate)), 0.0, 0.0, 0.0])
    else:
        beta = _logit_mle(
            np.column_stack(
                [np.ones(len(team_ticks)), elapsed, absolute, signed]
            ),
            labels.astype(float),
        )
    game_counts = (
        team_ticks.groupby(["game_id", "team_id"], sort=False)["timeout"]
        .sum()
        .round()
        .astype(int)
    )
    values, frequencies = np.unique(game_counts.to_numpy(), return_counts=True)
    probabilities = frequencies.astype(float) / frequencies.sum()
    return TimeoutProcess(
        intercept=float(beta[0]),
        elapsed=float(beta[1]),
        margin=float(beta[2]),
        counts=tuple(int(value) for value in values),
        count_probabilities=tuple(float(value) for value in probabilities),
        lead=float(beta[3]),
    )


def _fit_foul_context(frame) -> FoulContextProcess:
    if "foul_event" not in frame:
        return FoulContextProcess()
    events = pd.to_numeric(frame["foul_event"], errors="coerce").to_numpy(dtype=float)
    bonus = (
        pd.to_numeric(frame["bonus"], errors="coerce").to_numpy(dtype=float)
        if "bonus" in frame
        else np.zeros(len(frame))
    )
    opponent = (
        pd.to_numeric(frame["opponent_foul_draw"], errors="coerce").to_numpy(
            dtype=float
        )
        if "opponent_foul_draw" in frame
        else np.zeros(len(frame))
    )
    valid = np.isfinite(events) & np.isfinite(bonus) & np.isfinite(opponent)
    if not valid.any():
        return FoulContextProcess()
    labels = (events[valid] > 0).astype(float)
    center = float(np.mean(opponent[valid]))
    if labels.min() == labels.max():
        return FoulContextProcess(opponent_center=center)
    beta = _logit_mle(
        np.column_stack(
            [
                np.ones(int(valid.sum())),
                bonus[valid],
                opponent[valid] - center,
            ]
        ),
        labels,
    )
    return FoulContextProcess(
        bonus=float(beta[1]),
        opponent=float(beta[2]),
        opponent_center=center,
    )


def _fit_replacements(frame, sit) -> ReplacementModel:
    if "incoming_player_id" not in frame:
        return ReplacementModel()
    outgoing = frame.loc[np.asarray(sit, dtype=bool)].copy()
    incoming = outgoing["incoming_player_id"].fillna("").astype(str).str.strip()
    outgoing = outgoing.loc[incoming.ne("")].copy()
    if outgoing.empty:
        return ReplacementModel()
    outgoing["incoming_player_id"] = incoming.loc[outgoing.index]
    pair_counts = (
        outgoing.groupby(["player_id", "incoming_player_id"], sort=False)
        .size()
        .rename("weight")
        .reset_index()
    )
    pairs = tuple(
        (row.player_id, row.incoming_player_id, float(row.weight + 1.0))
        for row in pair_counts.itertuples(index=False)
    )
    positions = ()
    if {"position", "incoming_position"} <= set(outgoing.columns):
        known = outgoing.copy()
        known["position"] = known["position"].fillna("").astype(str).str.upper()
        known["incoming_position"] = (
            known["incoming_position"].fillna("").astype(str).str.upper()
        )
        known = known.loc[
            known["position"].str.strip().ne("")
            & known["incoming_position"].str.strip().ne("")
        ]
        counts = (
            known.groupby(["position", "incoming_position"], sort=False)
            .size()
            .rename("weight")
            .reset_index()
        )
        positions = tuple(
            (row.position, row.incoming_position, float(row.weight + 1.0))
            for row in counts.itertuples(index=False)
        )
    return ReplacementModel(pairs=pairs, positions=positions)


def _fit_exits(frame, injury, ejection) -> ExitMixture:
    grouped = (
        pd.DataFrame(
            {
                "game_id": frame["game_id"].to_numpy(),
                "team_id": frame["team_id"].to_numpy(),
                "player_id": frame["player_id"].to_numpy(),
                "injury_exit": injury,
                "ejection_exit": ejection,
                "elapsed_minutes": frame["elapsed_minutes"].to_numpy(),
            }
        )
        .groupby(["game_id", "team_id", "player_id"], sort=False)
        .agg(
            injury_exit=("injury_exit", "max"),
            ejection_exit=("ejection_exit", "max"),
        )
    )
    both = grouped["injury_exit"] & grouped["ejection_exit"]
    if bool(both.any()):
        raise ValueError("a player-game cannot be both an injury and an ejection")
    games = float(len(grouped))
    injury_rate = (float(grouped["injury_exit"].sum()) + EXIT_PRIOR_HITS) / (
        games + EXIT_PRIOR_GAMES
    )
    ejection_rate = (float(grouped["ejection_exit"].sum()) + EXIT_PRIOR_HITS) / (
        games + EXIT_PRIOR_GAMES
    )
    if injury_rate + ejection_rate > 1:
        scale = injury_rate + ejection_rate
        injury_rate /= scale
        ejection_rate /= scale
    exited = np.asarray(injury | ejection, dtype=bool)
    if int(exited.sum()) >= 5:
        fraction = np.clip(
            frame["elapsed_minutes"].to_numpy(dtype=float)[exited] / REG_MIN,
            0.0,
            1.0,
        )
        lo, hi = np.quantile(fraction, [0.1, 0.9])
    else:
        lo, hi = 0.15, 0.70
    return ExitMixture(float(injury_rate), float(ejection_rate), float(lo), float(hi))


def _logit_mle(features, labels) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError("hazard features must align with labels")
    if len(labels) <= features.shape[1]:
        raise ValueError("need more player-ticks than hazard coefficients")
    if not np.isfinite(features).all() or not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("hazard features and labels must be finite 0/1 outcomes")
    # Center the slopes so a timeout column that matches the label does not
    # send the intercept and the slope off in opposite directions.
    design = np.asarray(features, dtype=float)
    center = np.zeros(design.shape[1])
    scale = np.ones(design.shape[1])
    if design.shape[1] > 1:
        center[1:] = design[:, 1:].mean(axis=0)
        scale[1:] = design[:, 1:].std(axis=0)
        scale[scale < 1e-8] = 1.0
        design = design.copy()
        design[:, 1:] = (features[:, 1:] - center[1:]) / scale[1:]
    beta = np.zeros(design.shape[1])
    for _ in range(80):
        eta = design @ beta
        probability = _sigmoid(eta)
        weight = np.maximum(probability * (1.0 - probability), 1e-6)
        working = eta + (labels - probability) / weight
        weighted = design.T * weight
        hessian = weighted @ design
        hessian.flat[:: design.shape[1] + 1] += _RIDGE
        updated = np.linalg.solve(hessian, weighted @ working)
        if float(np.max(np.abs(updated - beta))) < 1e-8:
            beta = updated
            break
        beta = updated
    else:
        raise ValueError("hazard fit did not converge")
    raw = beta.copy()
    raw[1:] = beta[1:] / scale[1:]
    raw[0] = beta[0] - float(np.dot(beta[1:], center[1:] / scale[1:]))
    return raw


def _roster(roster):
    if not isinstance(roster, pd.DataFrame) or roster.empty:
        raise ValueError("roster must be a non-empty DataFrame")
    missing = [name for name in ("player_id", "is_starter") if name not in roster]
    if missing:
        raise ValueError(f"roster needs {missing}")
    players = roster["player_id"].tolist()
    keys = [_player_key(player) for player in players]
    if len(set(keys)) != len(keys):
        raise ValueError("roster lists the same player twice")
    starter = _binary(roster["is_starter"], "is_starter")
    if int(starter.sum()) > 5:
        raise ValueError("a roster cannot list more than five starters")
    if len(roster) < 5:
        raise ValueError("every rotation needs at least five players")
    # A pregame scratch is not an in-game exit. Drop him from the roster.
    if "available" in roster:
        listed = _binary(roster["available"], "available")
        if not bool(listed.all()):
            raise ValueError("mark a pregame scratch by dropping him from the roster")
    foul_rate = _rate(roster, "foul_rate", 0.04, len(roster))
    scoring = _rate(roster, "points_per_minute", 0.0, len(roster))
    injury = _rate(roster, "injury_rate", None, len(roster))
    ejection = _rate(roster, "ejection_rate", None, len(roster))
    positions = (
        roster["position"].fillna("").astype(str).to_numpy(dtype=object)
        if "position" in roster
        else np.full(len(roster), "", dtype=object)
    )
    sit_bias = _finite_vector(roster, "sit_bias", 0.0, len(roster))
    opponent_foul_draw = _finite_vector(
        roster, "opponent_foul_draw", 0.0, len(roster)
    )
    return (
        players,
        starter,
        foul_rate,
        scoring,
        injury,
        ejection,
        positions,
        sit_bias,
        opponent_foul_draw,
    )


def _finite_vector(roster, name, default, n):
    if name not in roster:
        return np.full(n, default, dtype=float)
    values = pd.to_numeric(roster[name], errors="coerce").to_numpy(dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def _rate(roster, name, default, n):
    if name not in roster:
        if default is None:
            return None
        return np.full(n, default)
    values = pd.to_numeric(roster[name], errors="coerce").to_numpy(dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    if name in {"injury_rate", "ejection_rate"} and (values > 1).any():
        raise ValueError(f"{name} must be between 0 and 1")
    return values


def _timeouts(timeouts):
    if timeouts is None:
        return np.array([], dtype=float)
    marks = np.asarray(timeouts, dtype=float).reshape(-1)
    if not np.isfinite(marks).all() or (marks < 0).any():
        raise ValueError("timeouts must be finite and nonnegative")
    return marks


def _path(margin_path):
    path = np.asarray(margin_path, dtype=float)
    if path.ndim != 1 or path.size == 0 or not np.isfinite(path).all():
        raise ValueError("margin path must be a finite one-dimensional series")
    return path


def _dt(dt):
    step = float(dt)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("dt must be a positive finite number")
    return step


def _duration_ok(length):
    overtime = (length - REG_MIN) / OT_MIN
    return length + 1e-8 >= REG_MIN and abs(overtime - round(overtime)) <= 1e-8


def _check_duration(length):
    if not _duration_ok(length):
        raise ValueError(
            "margin path must cover 48 minutes plus whole overtime periods"
        )


def _played_path(margin_path, step):
    path = _path(margin_path)
    if _duration_ok(len(path) * step):
        return path
    # Index 0 is the tip and the last index is the buzzer, so a regulation
    # game has 49 marks. Play the minutes between marks and use the margin
    # at the end of each minute.
    played = path[1:]
    if len(played) and _duration_ok(len(played) * step):
        return played
    raise ValueError(
        "margin path must cover 48 minutes plus whole overtime periods"
    )


def _check_process(process: RotationProcess):
    for name, value in (
        ("stint intercept", process.stint.intercept),
        ("stint slope", process.stint.stint_minutes),
        ("fatigue slope", process.stint.fatigue),
        ("timeout slope", process.stint.timeout),
        ("margin slope", process.stint.margin),
        ("minutes-left slope", process.stint.minutes_left),
        ("starter-margin slope", process.stint.starter_margin),
        ("foul-ahead slope", process.stint.foul_ahead),
        ("foul intercept", process.foul.intercept),
        ("foul slope", process.foul.ahead),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    _check_blowout(process.blowout)
    _check_exits(process.exits)
    _check_closing(process.closing)
    if not isinstance(process.replacement, ReplacementModel):
        raise ValueError("replacement model has the wrong type")
    for _, _, weight in (*process.replacement.pairs, *process.replacement.positions):
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("replacement weights must be positive and finite")
    if not isinstance(process.timeout_model, TimeoutProcess):
        raise ValueError("timeout model has the wrong type")
    for value in (
        process.timeout_model.intercept,
        process.timeout_model.elapsed,
        process.timeout_model.margin,
        process.timeout_model.lead,
    ):
        if not np.isfinite(value):
            raise ValueError("timeout coefficients must be finite")
    if not isinstance(process.foul_context, FoulContextProcess):
        raise ValueError("foul context has the wrong type")
    if not np.isfinite(
        [
            process.foul_context.bonus,
            process.foul_context.opponent,
            process.foul_context.opponent_center,
        ]
    ).all():
        raise ValueError("foul context coefficients must be finite")


def _check_blowout(rule: BlowoutRule):
    if not isinstance(rule, BlowoutRule):
        raise ValueError("blowout rule has the wrong type")
    if (
        not np.isfinite(rule.cushion)
        or not np.isfinite(rule.per_minute)
        or not np.isfinite(rule.exit_steepness)
        or rule.exit_steepness <= 0
        or not 0 <= rule.return_probability <= 1
    ):
        raise ValueError("blowout rule has an invalid threshold or return rate")


def _check_exits(exits: ExitMixture):
    if not isinstance(exits, ExitMixture):
        raise ValueError("exit mixture has the wrong type")
    if (
        not 0 <= exits.injury_rate <= 1
        or not 0 <= exits.ejection_rate <= 1
        or exits.injury_rate + exits.ejection_rate > 1
        or not 0 <= exits.exit_lo <= exits.exit_hi <= 1
    ):
        raise ValueError(
            "exit mixture rates must be probabilities that sum to at most 1"
        )


def _check_closing(rule: ClosingRule):
    if not isinstance(rule, ClosingRule):
        raise ValueError("closing rule has the wrong type")
    if (
        not np.isfinite(rule.late_minutes)
        or rule.late_minutes < 0
        or not np.isfinite(rule.close_margin)
        or rule.close_margin < 0
        or not 0 <= rule.closeness_share <= 1
    ):
        raise ValueError(
            "closing rule needs a nonnegative window and a share in [0, 1]"
        )


def _table(frame, columns, name):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a non-empty DataFrame")
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"{name} need column {missing[0]}")
    return frame.copy()


def _sigmoid(values):
    raw = np.asarray(values, dtype=float)
    flat = np.atleast_1d(raw)
    out = np.empty(flat.shape, dtype=float)
    positive = flat >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-flat[positive]))
    exponential = np.exp(flat[~positive])
    out[~positive] = exponential / (1.0 + exponential)
    if raw.shape == ():
        return float(out[0])
    return out.reshape(raw.shape)
