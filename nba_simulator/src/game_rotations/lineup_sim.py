"""Sequential, lineup-aware rotation draws on a shared Layer 1 clock.

The margin path is an input. This module does not draw a score. A substitution
that cannot leave five available players is rejected and the current five stays.
A roster that cannot field five at all is an error, not a four-man lineup.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from game_rotations.checks import _binary, _player_key
from game_rotations.foul_return import _logit, _sigmoid, return_to_court_probability
from game_rotations.lineup_fit import game_state, player_profile
from game_rotations.lineup_margin import margin_substitution_probability
from game_rotations.lineup_types import (
    CLOSING_WINDOW,
    FOUL_OUT,
    PERIOD_FOUL_LINE,
    REST_MINUTES,
    LineupModel,
)

logger = logging.getLogger("game_rotations.lineup")


def personal_foul_mean(foul_rate: float, dt: float) -> float:
    """Expected personal fouls on one tick. This is not a sit probability."""

    rate = float(foul_rate)
    step = float(dt)
    if not np.isfinite(rate) or rate < 0 or not np.isfinite(step) or step <= 0:
        raise ValueError("foul rate and dt must be finite and nonnegative")
    return rate * step


def fouled_out(fouls: float) -> bool:
    """Six personal fouls disqualify a player for the rest of the game."""

    return float(fouls) >= FOUL_OUT


def foul_trouble_sit_probability(
    fouls: float,
    period: int,
    sit_rate: float,
    *,
    above_weight: float = 0.0,
) -> float:
    """Coach's response to the current foul count.

    ``above_weight`` is the log-odds shift per foul past the period line.
    A weight of zero leaves the sit rate unchanged, so the line is not a
    switch. A sit rate of zero keeps him on the floor. Six fouls are a
    disqualification, not a sit.
    """

    rate = float(sit_rate)
    weight = float(above_weight)
    if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError("foul sit rate must be a probability")
    if not np.isfinite(weight):
        raise ValueError("foul-line weight must be finite")
    if fouled_out(fouls) or rate == 0.0:
        return 0.0
    if rate == 1.0 and weight == 0.0:
        return 1.0
    above = float(fouls) - PERIOD_FOUL_LINE.get(int(period), 5)
    return _sigmoid(_logit(rate) + weight * above)


def substitution_probability(
    model: LineupModel,
    state: str,
    *,
    timeout: bool = False,
    margin: float | None = None,
    minutes_left: float | None = None,
) -> float:
    """Per-tick chance of a voluntary substitution.

    With a fitted margin curve, and with historical regime off, the chance is
    the spline of absolute margin and time remaining. A caller that only names
    a state still reads the reporting-bin rates. Those rates are also the
    path when ``historical_regime`` is on. A curve that was not fit falls
    back to the flat regulation or overtime rate, so a short sample cannot
    invent a jump at a bin edge.
    """

    _model(model)
    use_curve = (
        not model.historical_regime
        and model.margin_curve.fitted
        and margin is not None
        and minutes_left is not None
        and np.isfinite(margin)
        and np.isfinite(minutes_left)
    )
    if use_curve:
        rate = margin_substitution_probability(
            model.margin_curve, abs(float(margin)), float(minutes_left)
        )
    elif model.historical_regime or margin is None:
        rates = {name: float(value) for name, value, _ticks in model.state_sub_rates}
        if state == "overtime":
            rate = float(model.ot_sub_rate)
        elif state in rates:
            rate = rates[state]
        else:
            rate = float(model.reg_sub_rate)
    elif state == "overtime":
        rate = float(model.ot_sub_rate)
    else:
        rate = float(model.reg_sub_rate)
    if timeout:
        rate = min(1.0, rate * float(model.timeout_sub_lift))
    if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError("substitution probability is outside [0, 1]")
    return float(rate)


def lineup_compatibility(model, team_id, players, positions=None) -> float:
    """Higher when this five has shared minutes.

    Five players of one position are penalized only when that five has never
    been used. A historical five-guard lineup keeps its minutes.
    """

    _model(model)
    keys = _five_or_raise(players)
    team = _player_key(team_id)
    minutes = 0.0
    for lineup in model.lineups:
        if lineup.team_id == team and lineup.players == keys:
            minutes = float(lineup.minutes)
            break
    score = math.log1p(minutes)
    if minutes <= 0 and positions:
        groups = [_position_group(positions.get(player, "")) for player in keys]
        known = [group for group in groups if group]
        if len(known) == 5 and len(set(known)) == 1:
            score *= 0.25
    return float(score)


def rank_substitution_actions(
    model: LineupModel,
    *,
    team_id: str,
    on_court,
    available,
    state: str,
) -> list[tuple[tuple[str, ...], tuple[str, ...], float]]:
    """Legal bundles, best score first.

    Stored bundles for this team and state come first in the score. Unseen
    groups are included only when the model allows them, and they carry only
    the lineup-compatibility term.
    """

    _model(model)
    team = _player_key(team_id)
    on = tuple(sorted({_player_key(player) for player in on_court}, key=_player_key))
    if len(on) != 5:
        raise ValueError("on_court must be five distinct players")
    bench = tuple(
        sorted(
            {
                _player_key(player)
                for player in available
                if _player_key(player) not in set(on)
            },
            key=_player_key,
        )
    )
    counts: dict[tuple, float] = defaultdict(float)
    for bundle in model.bundles:
        if bundle.team_id != team:
            continue
        if model.historical_regime and bundle.state != state:
            continue
        counts[(bundle.outgoing, bundle.incoming)] += float(bundle.count)
    actions = []
    for size in (1, 2, 3):
        if size > len(bench):
            continue
        for outgoing in combinations(on, size):
            for incoming in combinations(bench, size):
                count = counts.get((outgoing, incoming), 0.0)
                if count <= 0 and not model.allow_unseen_lineups:
                    continue
                resulting = tuple(
                    sorted((set(on) - set(outgoing)) | set(incoming), key=_player_key)
                )
                if len(resulting) != 5:
                    continue
                score = math.log(count + 0.5) + 0.25 * lineup_compatibility(
                    model, team, resulting
                )
                actions.append((outgoing, incoming, float(score)))
    actions.sort(key=lambda item: (-item[2], item[0], item[1]))
    return actions


def simulate_lineup_rotations(
    model,
    roster: pd.DataFrame,
    margin_path,
    rng: np.random.Generator,
    *,
    n: int = 1,
    timeouts=None,
    dt: float = 1.0,
    exits=None,
    team_id=None,
    sample_timeouts: bool = False,
    timeout_model=None,
    foul_return=None,
):
    """Draw minutes and collapsed five-man segments on ``margin_path``."""

    from game_rotations.process import (
        ExitMixture,
        RotationDraw,
        _collapse,
        _draw_exits,
        _piece,
        _played_path,
        _require_minutes,
        _require_schedule,
        sample_timeout_times,
    )

    _model(model)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy Generator")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError("n must be a positive integer")
    step = float(dt)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("dt must be a positive finite number")
    path = _played_path(margin_path, step)
    (
        players,
        starter,
        foul_rate,
        scoring,
        injury,
        ejection,
        sit_rate,
        opening_fouls,
        positions,
    ) = _roster_arrays(roster, exits)
    if len(players) < 5:
        raise ValueError("rotation is invalid: fewer than five available players")
    if int(starter.sum()) != 5:
        raise ValueError("lineup simulation needs exactly five starters")
    team = _team(roster, team_id)
    fixed = None if timeouts is None else np.asarray(timeouts, dtype=float).reshape(-1)
    if fixed is not None and (not np.isfinite(fixed).all() or (fixed < 0).any()):
        raise ValueError("timeouts must be finite and nonnegative")
    if exits is None:
        exits = ExitMixture(0.0, 0.0, 0.0, 0.0)
    length = len(path) * step
    minutes = np.zeros((int(n), len(players)))
    fouls = np.zeros((int(n), len(players)))
    points = np.zeros((int(n), len(players)))
    reasons = []
    schedules = []
    for _rep in range(int(n)):
        marks = fixed
        if marks is None and sample_timeouts:
            if timeout_model is None:
                raise ValueError("sampling timeouts needs a timeout model")
            marks = sample_timeout_times(timeout_model, path, rng, dt=step)
        elif marks is None:
            marks = np.array([], dtype=float)
        played, foul_count, scored, reason, schedule = _one_game(
            model,
            players,
            starter,
            foul_rate,
            scoring,
            injury,
            ejection,
            sit_rate,
            opening_fouls,
            path,
            marks,
            step,
            exits,
            team,
            rng,
            _piece,
            foul_return,
            positions,
        )
        schedule = _collapse(schedule)
        _require_minutes(played, length)
        _require_schedule(schedule, players)
        minutes[len(reasons)] = played
        fouls[len(reasons)] = foul_count
        points[len(reasons)] = scored
        reasons.append(tuple(reason))
        schedules.append(tuple(schedule))
    window = path[-min(len(path), int(CLOSING_WINDOW)) :]
    closeness = float(np.mean(np.abs(window) <= model.margin_bins.close))
    return RotationDraw(
        minutes=minutes,
        fouls=fouls,
        points=points,
        exit_reason=tuple(reasons),
        segments=tuple(schedules),
        late_closeness=closeness,
        n_ticks=len(path),
    )


def _one_game(
    model,
    players,
    starter,
    foul_rate,
    scoring,
    injury,
    ejection,
    sit_rate,
    opening_fouls,
    path,
    timeouts,
    dt,
    exits,
    team,
    rng,
    piece_of,
    foul_return,
    positions,
):
    from game_rotations.process import _draw_exits

    count = len(players)
    length = len(path) * dt
    kind, exit_at = _draw_exits(injury, ejection, exits, length, rng)
    gone = np.zeros(count, dtype=bool)
    hold = np.zeros(count, dtype=bool)
    bring_back = np.zeros(count, dtype=bool)
    # Foul count already decided. A return draw is not re-rolled until he fouls again.
    decided_at = np.full(count, -1.0)
    replaced_by = np.full(count, -1, dtype=int)
    rest_until = np.full(count, -1.0)
    fouls = np.array(opening_fouls, dtype=float, copy=True)
    minutes = np.zeros(count)
    points = np.zeros(count)
    reason = [""] * count
    on = starter.copy()
    profiles = {
        _player_key(player): player_profile(model, team, player) for player in players
    }
    closing_done = False
    pieces = []
    for tick, margin in enumerate(path):
        elapsed = tick * dt
        _remove_permanent(
            on, gone, reason, kind, exit_at, fouls, elapsed, players, profiles, hold
        )
        _release_holds(
            on, hold, bring_back, replaced_by, fouls, gone, elapsed, players, profiles
        )
        _apply_foul_trouble(
            on,
            hold,
            bring_back,
            replaced_by,
            fouls,
            gone,
            sit_rate,
            elapsed,
            length - elapsed,
            float(margin),
            starter,
            positions,
            players,
            profiles,
            foul_return,
            decided_at,
            rng,
        )
        state = game_state(
            float(margin),
            length - elapsed,
            _period(elapsed),
            model.margin_bins,
            True,
        )
        timeout = bool(np.any((timeouts >= elapsed) & (timeouts < elapsed + dt)))
        minutes_left = length - elapsed
        if _enter_closing(model, state, minutes_left, elapsed) and not closing_done:
            closing_done = True
            probability = _closing_probability(model, float(margin), state)
            if rng.random() < probability:
                _apply_closing(
                    on, gone, hold, players, profiles, model, team, rest_until, elapsed
                )
        elif rng.random() < substitution_probability(
            model,
            state,
            timeout=timeout,
            margin=float(margin),
            minutes_left=minutes_left,
        ):
            _apply_bundle(
                on,
                gone,
                hold,
                players,
                model,
                team,
                state,
                rest_until,
                elapsed,
                rng,
            )
        _require_on(on, gone, players)
        minutes[on] += dt
        added = rng.poisson(np.array([personal_foul_mean(rate, dt) for rate in foul_rate]))
        fouls += added * on
        points += rng.poisson(scoring * dt) * on
        piece = piece_of(tick, dt, on, players)
        piece["players"] = sorted(piece["players"], key=_player_key)
        pieces.append(piece)
    return minutes, fouls, points, reason, pieces


def _remove_permanent(on, gone, reason, kind, exit_at, fouls, elapsed, players, profiles, hold):
    due = ~gone & (elapsed + 1e-9 >= exit_at)
    due |= ~gone & np.array([fouled_out(value) for value in fouls])
    for index in np.flatnonzero(due):
        if int((~gone).sum()) - 1 < 5:
            _fail("fewer than five available players")
        gone[index] = True
        hold[index] = False
        on[index] = False
        if reason[index] == "":
            if fouled_out(fouls[index]) and kind[index] == "":
                reason[index] = "foul_out"
            elif kind[index]:
                reason[index] = str(kind[index])
            elif fouled_out(fouls[index]):
                reason[index] = "foul_out"
    if int(on.sum()) < 5:
        _fill(on, gone, hold, players, profiles, elapsed=0.0, rest_until=None)


def _release_holds(on, hold, bring_back, replaced_by, fouls, gone, elapsed, players, profiles):
    """Send back the players whose return draw already succeeded.

    Falling back under a six-foul pace does not release him. Six fouls are
    handled with the disqualification, so this loop leaves those players out.
    """

    for index in np.flatnonzero(hold & bring_back & ~gone):
        if fouled_out(fouls[index]):
            continue
        hold[index] = False
        bring_back[index] = False
        replacement = int(replaced_by[index])
        replaced_by[index] = -1
        if replacement >= 0 and on[replacement] and not gone[index]:
            on[replacement] = False
            on[index] = True
        elif not gone[index] and int(on.sum()) < 5:
            on[index] = True
    if int(on.sum()) < 5:
        _fill(on, gone, hold, players, profiles, elapsed, None)


def _apply_foul_trouble(
    on,
    hold,
    bring_back,
    replaced_by,
    fouls,
    gone,
    sit_rate,
    elapsed,
    time_remaining,
    margin,
    starter,
    positions,
    players,
    profiles,
    foul_return,
    decided_at,
    rng,
):
    period = _period(elapsed)
    weight = 0.0 if foul_return is None else float(foul_return.sit_above_weight)
    available = int((~on & ~gone & ~hold).sum())
    for index in np.flatnonzero(on & ~gone & ~hold):
        if fouls[index] <= decided_at[index]:
            continue
        probability = foul_trouble_sit_probability(
            fouls[index], period, sit_rate[index], above_weight=weight
        )
        if probability <= 0 or rng.random() >= probability:
            continue
        decided_at[index] = fouls[index]
        profile = profiles.get(_player_key(players[index]))
        role = profile.role if profile is not None else (
            "starting" if starter[index] else "rotation_bench"
        )
        chance = return_to_court_probability(
            foul_return,
            personal_fouls=fouls[index],
            period=period,
            margin=margin,
            time_remaining=time_remaining,
            role=role,
            replacements=max(available - 1, 0),
            position="" if positions is None else positions[index],
        )
        hold[index] = True
        bring_back[index] = rng.random() < chance
        on[index] = False
        added = _fill(on, gone, hold, players, profiles, elapsed, None)
        if added:
            replaced_by[index] = int(added[-1])
        available = int((~on & ~gone & ~hold).sum())


def _enter_closing(model, state, minutes_left, elapsed) -> bool:
    """One closing decision per game, in the last six minutes of regulation."""

    if model.historical_regime:
        return state == "closing"
    return _period(elapsed) <= 4 and float(minutes_left) <= CLOSING_WINDOW


def _closing_probability(model, margin, _state) -> float:
    """How often the closing five comes in.

    Historical regime keeps the old on/off label. Otherwise the probability
    holds inside the reporting close cut and falls linearly through the
    competitive band, so nine points and ten points are one step apart
    rather than two regimes.
    """

    apply = float(model.closing_apply)
    if model.historical_regime:
        return apply
    absolute = abs(float(margin))
    close = float(model.margin_bins.close)
    moderate = float(model.margin_bins.moderate)
    if absolute <= close:
        return apply
    if absolute >= moderate or moderate <= close:
        return 0.0
    return apply * (moderate - absolute) / (moderate - close)


def _apply_closing(on, gone, hold, players, profiles, model, team, rest_until, elapsed):
    eligible = [
        _player_key(players[index])
        for index in range(len(players))
        if not gone[index] and not hold[index]
    ]
    chosen = _preferred_five(model, team, eligible, profiles)
    if chosen is None:
        return
    desired = set(chosen)
    current = {_player_key(players[index]) for index in np.flatnonzero(on)}
    if desired == current:
        return
    if len(current - desired) > 5:
        return
    for index in range(len(players)):
        key = _player_key(players[index])
        if key in desired and not gone[index] and not hold[index]:
            on[index] = True
            rest_until[index] = -1.0
        elif on[index] and key not in desired:
            on[index] = False
            rest_until[index] = elapsed + REST_MINUTES


def _apply_bundle(on, gone, hold, players, model, team, state, rest_until, elapsed, rng):
    current = [_player_key(players[index]) for index in np.flatnonzero(on)]
    available = [
        _player_key(players[index])
        for index in range(len(players))
        if not gone[index] and not hold[index] and elapsed + 1e-9 >= rest_until[index]
    ]
    if len(current) != 5:
        return
    actions = rank_substitution_actions(
        model,
        team_id=team,
        on_court=current,
        available=available,
        state=state,
    )
    if not actions:
        return
    scores = np.array([score for _out, _inn, score in actions], dtype=float)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    pick = int(rng.choice(len(actions), p=weights))
    outgoing, incoming, _score = actions[pick]
    indexes = {_player_key(player): index for index, player in enumerate(players)}
    if any(player not in indexes for player in (*outgoing, *incoming)):
        return
    for player in outgoing:
        on[indexes[player]] = False
        rest_until[indexes[player]] = elapsed + REST_MINUTES
    for player in incoming:
        on[indexes[player]] = True
        rest_until[indexes[player]] = -1.0


def _preferred_five(model, team, eligible, profiles) -> tuple[str, ...] | None:
    if len(eligible) < 5:
        return None
    pool = eligible
    if len(pool) > 12:
        pool = sorted(
            pool,
            key=lambda player: -_closing_rate(profiles.get(player), model),
        )[:12]
    best = None
    best_score = -1e18
    for combo in combinations(sorted(pool, key=_player_key), 5):
        score = sum(_closing_rate(profiles.get(player), model) for player in combo)
        score += math.log1p(_closing_minutes(model, team, combo))
        if score > best_score:
            best_score = score
            best = combo
    return best


def _closing_rate(profile, model) -> float:
    if profile is not None:
        return float(profile.closing_rate)
    rates = [row.closing_rate for row in model.players]
    if not rates:
        return 0.0
    return float(np.mean(rates))


def _closing_minutes(model, team, players) -> float:
    key = tuple(sorted(players, key=_player_key))
    for lineup in model.lineups:
        if lineup.team_id == team and lineup.players == key:
            return float(lineup.closing_minutes)
    return 0.0


def _fill(on, gone, hold, players, profiles, elapsed, rest_until) -> list[int]:
    added = []
    while int(on.sum()) < 5:
        candidates = []
        for index in range(len(players)):
            if on[index] or gone[index] or hold[index]:
                continue
            if rest_until is not None and elapsed + 1e-9 < rest_until[index]:
                continue
            profile = profiles.get(_player_key(players[index]))
            minutes = 0.0 if profile is None else float(profile.minutes_mean)
            candidates.append((-minutes, index))
        if not candidates:
            _fail("fewer than five available players")
        candidates.sort()
        chosen = int(candidates[0][1])
        on[chosen] = True
        added.append(chosen)
    if int(on.sum()) > 5:
        _fail("lineup grew past five players")
    return added


def _require_on(on, gone, players) -> None:
    selected = np.flatnonzero(on)
    keys = [_player_key(players[index]) for index in selected]
    if len(keys) != 5 or len(set(keys)) != 5 or np.any(gone[selected]):
        _fail("failed to keep five distinct available players")


def _fail(reason: str) -> None:
    logger.error("Rotation simulation failed: %s", reason)
    raise ValueError(f"rotation is invalid: {reason}")


def _roster_arrays(roster, exits):
    if not isinstance(roster, pd.DataFrame) or roster.empty:
        raise ValueError("roster must be a non-empty DataFrame")
    if "player_id" not in roster or "is_starter" not in roster:
        raise ValueError("roster needs player_id and is_starter")
    players = [_player_key(player) for player in roster["player_id"]]
    if len(set(players)) != len(players):
        raise ValueError("roster lists the same player twice")
    starter = _binary(roster["is_starter"], "is_starter")
    count = len(players)
    foul_rate = _column(roster, "foul_rate", 0.0, count)
    scoring = _column(roster, "points_per_minute", 0.0, count)
    injury = _column(
        roster,
        "injury_rate",
        0.0 if exits is None else float(exits.injury_rate),
        count,
    )
    ejection = _column(
        roster,
        "ejection_rate",
        0.0 if exits is None else float(exits.ejection_rate),
        count,
    )
    sit_rate = _column(roster, "foul_sit_rate", 0.0, count)
    opening = _column(roster, "opening_fouls", 0.0, count)
    if "position" in roster.columns:
        positions = roster["position"].astype(str).to_numpy()
    else:
        positions = np.array([""] * count, dtype=object)
    if np.any(injury + ejection > 1):
        raise ValueError("injury and ejection rates must sum to at most 1")
    if np.any((sit_rate < 0) | (sit_rate > 1)):
        raise ValueError("foul sit rate must be a probability")
    return (
        players,
        starter,
        foul_rate,
        scoring,
        injury,
        ejection,
        sit_rate,
        opening,
        positions,
    )


def _column(roster, name, default, count) -> np.ndarray:
    if name not in roster:
        return np.full(count, default, dtype=float)
    values = pd.to_numeric(roster[name], errors="coerce").to_numpy(dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return values


def _team(roster, team_id) -> str:
    if team_id is not None:
        return _player_key(team_id)
    if "team_id" in roster.columns:
        keys = {_player_key(value) for value in roster["team_id"]}
        if len(keys) == 1:
            return next(iter(keys))
    raise ValueError("lineup simulation needs one team_id")


def _period(elapsed: float) -> int:
    if elapsed < 48.0:
        return int(elapsed // 12.0) + 1
    return 5 + int((elapsed - 48.0) // 5.0)


def _five_or_raise(players) -> tuple[str, ...]:
    keys = tuple(sorted({_player_key(player) for player in players}, key=_player_key))
    if len(keys) != 5 or len(list(players)) != 5:
        raise ValueError("lineup needs five distinct players")
    return keys


def _position_group(value) -> str:
    text = str(value).strip().upper()
    if text in {"PG", "SG", "G", "GUARD"}:
        return "guard"
    if text in {"SF", "PF", "C", "F", "FORWARD", "CENTER"}:
        return "frontcourt"
    return ""


def _model(model) -> None:
    if not isinstance(model, LineupModel):
        raise ValueError("model must be a LineupModel")
