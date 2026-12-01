"""Possession counts given tempo, then durations, then an exact clock.

Default reconciliation, and the open decision this stage closes:

    Count | tempo, then durations | count and tempo, then rescale to fill the clock.

The caller supplies latent tempo. This module does not sample that shock and
does not estimate ``sigma_game`` or ``sigma_eps``. Both are unfitted priors
(defaults 0.025 and 0.02) and are printed on every count draw.

Regulation is 4 x 720 seconds = 2880 seconds, stored as 288000 centiseconds
so each team-period sums to 72000 and each team sums to 288000 exactly.
A possession is placed in one period and cannot cross a boundary. The last
possession of a period is the clock-expiry possession: it ends at 0. A raw
duration longer than the time remaining is cut to that remainder. Possessions
that start with strictly less than ``end_period_cutoff_s`` (default 36,
matching the duration model) are not extended past the buzzer.
"""

from __future__ import annotations

import numpy as np

from l1env.config import PERIOD_SECONDS, REGULATION_PERIODS
from l1env.possession_state_config import (
    LINE_SOURCES,
    SIGMA_EPS_DEFAULT,
    SIGMA_GAME_DEFAULT,
    PossessionStateConfig,
)

PERIOD_CENTISECONDS = int(round(PERIOD_SECONDS * 100.0))
REGULATION_CENTISECONDS = PERIOD_CENTISECONDS * REGULATION_PERIODS

# Relative error |mc - analytic| / |analytic| on the sum of the two teams'
# rounded counts. Population sd (ddof=0). The band covers Monte Carlo error
# at 4000 draws plus integer rounding. It is not a fitted tolerance.
MOMENT_DRAWS = 4000
MOMENT_REL_TOL_MEAN = 0.01
MOMENT_REL_TOL_SD = 0.05

_ALLOWED_SOURCES = set(LINE_SOURCES)


def _print_unfitted_priors(sigma_game: float, sigma_eps: float) -> None:
    print(
        "UNFITTED prior (not estimated from data): "
        f"sigma_game={float(sigma_game):.3f} sigma_eps={float(sigma_eps):.3f} "
        f"(defaults sigma_game={SIGMA_GAME_DEFAULT:.3f} sigma_eps={SIGMA_EPS_DEFAULT:.3f})"
    )


def analytic_possession_total_moments(
    mean_possessions,
    tempo: float,
    sigma_game: float,
    sigma_eps: float,
) -> tuple[float, float]:
    """Mean and sd of home + away counts for a fixed tempo.

    Conditional on tempo, each team is lognormal:
    ``log count = log(mean) + tempo * sigma_game + eps``, ``eps ~ N(0, sigma_eps)``,
    independent across teams. The shared tempo is not a random shock here, so
    the team variances add. Moments are for the continuous lognormal, before
    rounding and before the 70/130 clip.
    """
    means = _pair_means(mean_possessions)
    mu = np.log(means) + float(tempo) * float(sigma_game)
    variance_driver = float(sigma_eps) ** 2
    team_mean = np.exp(mu + 0.5 * variance_driver)
    team_var = np.square(team_mean) * (np.exp(variance_driver) - 1.0)
    return float(team_mean.sum()), float(np.sqrt(team_var.sum()))


def sample_possession_counts(
    mean_possessions,
    tempo,
    sigma_game: float,
    n_draws: int,
    seed,
    *,
    sigma_eps: float = SIGMA_EPS_DEFAULT,
    count_min: int = 70,
    count_max: int = 130,
) -> np.ndarray:
    """Rounded home/away possession counts, shape ``(n_draws, 2)``.

    ``tempo * sigma_game`` is added to both teams' log means, so the shared
    tempo moves them in the same direction. ``eps`` is independent
    ``N(0, sigma_eps)`` noise. The count is ``round(exp(log mean + shift + eps))``,
    clipped to ``[count_min, count_max]`` (70 to 130 possessions per team).

    Tempo is an input. This function does not draw it. ``sigma_game`` and
    ``sigma_eps`` are unfitted; the defaults are printed, not estimated.
    """
    if sigma_game < 0 or sigma_eps < 0:
        raise ValueError("sigma_game and sigma_eps must be non-negative")
    if count_min > count_max:
        raise ValueError("possession clip range is empty")
    n_draws = int(n_draws)
    if n_draws < 1:
        raise ValueError("n_draws must be positive")
    means = _pair_means(mean_possessions)
    shift = _tempo_shift(tempo, n_draws, float(sigma_game))
    _print_unfitted_priors(sigma_game, sigma_eps)
    eps = np.random.default_rng(seed).normal(0.0, float(sigma_eps), size=(n_draws, 2))
    latent = np.exp(np.log(means) + shift + eps)
    counts = np.rint(latent).astype(np.int64)
    return np.clip(counts, int(count_min), int(count_max))


def check_possession_total_moments(
    mean_possessions,
    tempo: float,
    sigma_game: float,
    sigma_eps: float,
    n_draws: int,
    seed,
    rel_tol_mean: float = MOMENT_REL_TOL_MEAN,
    rel_tol_sd: float = MOMENT_REL_TOL_SD,
) -> dict:
    """Monte Carlo mean and sd of home+away counts against the lognormal.

    The sampler rounds and clips. The analytic moments do not. ``rel_tol_mean``
    0.01 and ``rel_tol_sd`` 0.05 are the documented band for 4000 draws of the
    default unfitted noise, away from the 70/130 walls. The comparison uses
    the population sd (``ddof=0``).
    """
    counts = sample_possession_counts(
        mean_possessions,
        tempo,
        sigma_game,
        n_draws,
        seed,
        sigma_eps=sigma_eps,
    )
    totals = counts.sum(axis=1).astype(float)
    mc_mean = float(totals.mean())
    mc_sd = float(totals.std(ddof=0))
    analytic_mean, analytic_sd = analytic_possession_total_moments(
        mean_possessions, tempo, sigma_game, sigma_eps
    )
    rel_mean = abs(mc_mean - analytic_mean) / abs(analytic_mean)
    rel_sd = abs(mc_sd - analytic_sd) / abs(analytic_sd)
    sample_min = int(counts.min())
    sample_max = int(counts.max())
    print(
        "possession total moments "
        f"n={int(n_draws)} tempo={float(tempo)} means={_pair_means(mean_possessions).tolist()} "
        f"sigma_game={float(sigma_game)} sigma_eps={float(sigma_eps)} "
        f"mc_mean={mc_mean:.6f} analytic_mean={analytic_mean:.6f} rel_mean={rel_mean:.6e} "
        f"mc_sd={mc_sd:.6f} analytic_sd={analytic_sd:.6f} rel_sd={rel_sd:.6e} "
        f"tol_mean={rel_tol_mean} tol_sd={rel_tol_sd} "
        f"sample_min={sample_min} sample_max={sample_max} ddof=0"
    )
    report = {
        "n_draws": int(n_draws),
        "mc_mean": mc_mean,
        "mc_sd": mc_sd,
        "analytic_mean": analytic_mean,
        "analytic_sd": analytic_sd,
        "rel_mean": rel_mean,
        "rel_sd": rel_sd,
        "sample_min": sample_min,
        "sample_max": sample_max,
    }
    if sample_min <= 70 or sample_max >= 130:
        raise AssertionError(
            f"draws hit the possession clip [{sample_min}, {sample_max}]; "
            "the unclipped lognormal moments are not the right target"
        )
    if rel_mean >= rel_tol_mean or rel_sd >= rel_tol_sd:
        raise AssertionError(
            "possession total moments missed the lognormal "
            f"(rel_mean={rel_mean:.6e}, rel_sd={rel_sd:.6e}, "
            f"mc_mean={mc_mean:.6f}, analytic_mean={analytic_mean:.6f}, "
            f"mc_sd={mc_sd:.6f}, analytic_sd={analytic_sd:.6f})"
        )
    return report


def draw_durations(
    count,
    tempo,
    period_seconds,
    seed,
    *,
    tempo_scale: float = SIGMA_GAME_DEFAULT,
    sigma: float = SIGMA_EPS_DEFAULT,
) -> np.ndarray:
    """Positive raw durations (seconds) for ``count`` possessions in one period.

    The base mean is ``period_seconds / count``. Tempo shifts the log mean
    with a minus sign, so a higher tempo draws shorter possessions. Draws are
    independent. They are not rescaled here; ``reconcile_clock`` fills the clock.
    ``tempo_scale`` and ``sigma`` are unfitted.
    """
    count = int(count)
    if count < 1:
        raise ValueError("count must be positive")
    period_seconds = float(period_seconds)
    if period_seconds <= 0:
        raise ValueError("period_seconds must be positive")
    if tempo_scale < 0 or sigma < 0:
        raise ValueError("tempo_scale and sigma must be non-negative")
    if not np.isfinite(tempo):
        raise ValueError("tempo must be finite")
    base = period_seconds / count
    eps = np.random.default_rng(seed).normal(0.0, float(sigma), size=count)
    raw = base * np.exp(-float(tempo) * float(tempo_scale) + eps)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        raise RuntimeError("duration draw was not positive")
    return raw


def reconcile_clock(
    durations_by_period,
    period_centiseconds: int = PERIOD_CENTISECONDS,
    end_period_cutoff_s: float = 36.0,
) -> np.ndarray:
    """Rescale each period's durations to exactly ``period_centiseconds``.

    Input durations are seconds, one array per period, in order. The result
    is one int64 centisecond vector in that same order. Each period sums to
    the period length, so the concatenated clock is exact.

    Short periods are stretched until the clock is full. Extra time goes to
    possessions that start with at least ``end_period_cutoff_s`` seconds
    left. Possessions that start with strictly less than that keep their raw
    length instead of being extended past the buzzer. Long periods keep raw
    lengths until a possession would cross 0 or would start inside that
    window; the rest of the period is then split across the possessions still
    to be placed, which cuts an overlong raw draw down to the centiseconds
    remaining. The next period is a separate array and starts at a full period.
    """
    period_centiseconds = int(period_centiseconds)
    if period_centiseconds <= 0:
        raise ValueError("period_centiseconds must be positive")
    periods = list(durations_by_period)
    if not periods:
        raise ValueError("durations_by_period is empty")
    pieces = [
        _reconcile_period(raw, period_centiseconds, end_period_cutoff_s) for raw in periods
    ]
    return np.concatenate(pieces)


def check_clock_expiry_cut(
    period_centiseconds: int = PERIOD_CENTISECONDS,
    end_period_cutoff_s: float = 36.0,
) -> dict:
    """An overlong last possession is cut, and the next period starts full.

    Period 1 is 100s, 100s, and a 1000s raw draw. The first two keep 10000
    centiseconds each. The third is longer than the 52000 centiseconds left,
    so it is cut to that remainder. Period 2 is its own 720-second clock.
    """
    out = reconcile_clock(
        [np.array([100.0, 100.0, 1000.0]), np.array([720.0])],
        period_centiseconds=period_centiseconds,
        end_period_cutoff_s=end_period_cutoff_s,
    )
    period1 = np.asarray(out[:3], dtype=np.int64)
    period2 = np.asarray(out[3:], dtype=np.int64)
    raw_last_cs = 100_000
    remaining = int(period_centiseconds) - 20_000
    report = {
        "period1": period1,
        "period2": period2,
        "cut_to": int(period1[-1]),
        "raw_last_cs": raw_last_cs,
        "remaining": remaining,
        "period1_sum": int(period1.sum()),
        "period2_sum": int(period2.sum()),
    }
    if report["cut_to"] != remaining:
        raise AssertionError(
            f"clock-expiry possession is {report['cut_to']} cs, remaining was {remaining}"
        )
    if report["cut_to"] >= raw_last_cs:
        raise AssertionError("overlong possession was not cut to the time remaining")
    if report["period1_sum"] != int(period_centiseconds) or report["period2_sum"] != int(period_centiseconds):
        raise AssertionError(
            f"periods sum to {report['period1_sum']} and {report['period2_sum']}, "
            f"expected {period_centiseconds} each; the next period did not start fresh"
        )
    return report


def check_clock_filled(
    durations_cs,
    period,
    *,
    n_periods: int = REGULATION_PERIODS,
    period_centiseconds: int = PERIOD_CENTISECONDS,
) -> dict:
    """Each listed period sums to the period length in integer centiseconds."""
    durations_cs = np.asarray(durations_cs)
    period = np.asarray(period)
    if durations_cs.dtype.kind not in "iu":
        raise AssertionError(f"durations must be integer centiseconds, got {durations_cs.dtype}")
    period_sums: dict[int, int] = {}
    for index in range(1, int(n_periods) + 1):
        total = int(durations_cs[period == index].sum())
        period_sums[index] = total
        if total != int(period_centiseconds):
            raise AssertionError(
                f"period {index} sums to {total} centiseconds, expected {int(period_centiseconds)}"
            )
    grand = int(durations_cs.sum())
    expected = int(period_centiseconds) * int(n_periods)
    if grand != expected:
        raise AssertionError(f"clock sums to {grand} centiseconds, expected {expected}")
    return {"period_sums": period_sums, "total": grand}


def check_no_period_crossing(
    durations_cs,
    period,
    *,
    n_periods: int = REGULATION_PERIODS,
    period_centiseconds: int = PERIOD_CENTISECONDS,
) -> dict:
    """No possession runs past the end of the period it is indexed in."""
    durations_cs = np.asarray(durations_cs)
    period = np.asarray(period)
    for index in range(1, int(n_periods) + 1):
        running = 0
        for length in durations_cs[period == index]:
            length = int(length)
            if length <= 0:
                raise AssertionError("non-positive duration inside a period")
            if running + length > int(period_centiseconds):
                raise AssertionError(f"possession crosses the period boundary in period {index}")
            running += length
    return {"ok": True}


def check_regulation_sample(sample: dict, period_centiseconds: int = PERIOD_CENTISECONDS) -> dict:
    """Both teams fill 4 x 72000 centiseconds and stay inside their periods."""
    report: dict = {}
    for side in ("home", "away"):
        mask = np.asarray(sample["side"]) == side
        durations = np.asarray(sample["durations_cs"])[mask]
        period = np.asarray(sample["period"])[mask]
        filled = check_clock_filled(durations, period, period_centiseconds=period_centiseconds)
        check_no_period_crossing(durations, period, period_centiseconds=period_centiseconds)
        if int(sample[f"{side}_possessions"]) != int(mask.sum()):
            raise AssertionError(f"{side} possession count does not match durations")
        report[f"{side}_sum"] = filled["total"]
        report[f"{side}_period_sums"] = filled["period_sums"]
    return report


def sample_regulation(
    mean_home,
    mean_away,
    tempo,
    seed,
    config: PossessionStateConfig | None = None,
    *,
    line_source: str | None = None,
) -> dict:
    """One joint regulation draw for both teams.

    Counts are drawn given ``tempo``, split as evenly as possible across the
    four periods (the earliest periods absorb the remainder), durations are
    drawn given that period count and the same tempo, and each period is
    rescaled to 72000 centiseconds. Keys: ``home_possessions``,
    ``away_possessions``, ``durations_cs``, ``period`` (1-4), ``side``, and
    ``line_source`` (passthrough; this function does not look up a line).
    """
    config = config or PossessionStateConfig()
    if line_source is not None and line_source not in _ALLOWED_SOURCES:
        raise ValueError(f"line_source must be one of {list(LINE_SOURCES)}")
    tempo = float(tempo)
    if not np.isfinite(tempo):
        raise ValueError("tempo must be finite")
    counts = sample_possession_counts(
        np.array([mean_home, mean_away], dtype=float),
        tempo,
        config.sigma_game,
        n_draws=1,
        seed=seed,
        sigma_eps=config.sigma_eps,
        count_min=config.min_possessions,
        count_max=config.max_possessions,
    )[0]
    home_n = int(counts[0])
    away_n = int(counts[1])
    splits = {
        "home": split_period_counts(home_n),
        "away": split_period_counts(away_n),
    }
    child_seeds = np.random.default_rng(seed).integers(
        0, np.iinfo(np.int32).max, size=(2, REGULATION_PERIODS)
    )
    durations: list[np.ndarray] = []
    periods: list[np.ndarray] = []
    sides: list[np.ndarray] = []
    for side_index, side in enumerate(("home", "away")):
        for period_index, n_poss in enumerate(splits[side]):
            raw = draw_durations(
                int(n_poss),
                tempo,
                PERIOD_SECONDS,
                seed=int(child_seeds[side_index, period_index]),
                tempo_scale=config.duration_tempo_scale,
                sigma=config.duration_sigma,
            )
            filled = reconcile_clock(
                [raw],
                period_centiseconds=PERIOD_CENTISECONDS,
                end_period_cutoff_s=config.end_period_cutoff_s,
            )
            if filled.shape[0] != int(n_poss) or int(filled.sum()) != PERIOD_CENTISECONDS:
                raise RuntimeError(
                    f"{side} period {period_index + 1} reconciled to "
                    f"{filled.shape[0]} possessions summing to {int(filled.sum())}"
                )
            durations.append(filled)
            periods.append(np.full(filled.shape[0], period_index + 1, dtype=np.int64))
            sides.append(np.full(filled.shape[0], side, dtype=object))
    return {
        "home_possessions": home_n,
        "away_possessions": away_n,
        "durations_cs": np.concatenate(durations),
        "period": np.concatenate(periods),
        "side": np.concatenate(sides),
        "line_source": line_source,
    }


def split_period_counts(count: int, n_periods: int = REGULATION_PERIODS) -> np.ndarray:
    """Spread ``count`` across periods. Earlier periods get the remainder."""
    count = int(count)
    n_periods = int(n_periods)
    if count < n_periods:
        raise ValueError(f"need at least {n_periods} possessions to fill regulation, got {count}")
    base, extra = divmod(count, n_periods)
    out = np.full(n_periods, base, dtype=np.int64)
    out[:extra] += 1
    return out


def _pair_means(mean_possessions) -> np.ndarray:
    means = np.asarray(mean_possessions, dtype=float)
    if means.ndim == 0:
        means = np.array([float(means), float(means)], dtype=float)
    if means.size != 2 or not np.all(np.isfinite(means)) or np.any(means <= 0):
        raise ValueError("mean_possessions must be a positive scalar or a home/away pair")
    return means.reshape(2)


def _tempo_shift(tempo, n_draws: int, sigma_game: float) -> np.ndarray:
    tempo_arr = np.asarray(tempo, dtype=float)
    if tempo_arr.ndim == 0:
        if not np.isfinite(tempo_arr):
            raise ValueError("tempo must be finite")
        return np.full((n_draws, 1), float(tempo_arr) * sigma_game)
    if tempo_arr.shape != (n_draws,):
        raise ValueError("tempo must be a scalar or one value per draw")
    if not np.all(np.isfinite(tempo_arr)):
        raise ValueError("tempo must be finite")
    return tempo_arr.reshape(n_draws, 1) * sigma_game


def _reconcile_period(raw_s, period_cs: int, end_period_cutoff_s: float) -> np.ndarray:
    raw = np.asarray(raw_s, dtype=np.float64)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("each period needs a non-empty 1-d duration vector")
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        raise ValueError("durations must be positive and finite")
    raw_cs = np.maximum(1, np.rint(raw * 100.0).astype(np.int64))
    if period_cs < int(raw_cs.size):
        raise ValueError("period is shorter than one centisecond per possession")
    cutoff_cs = int(round(float(end_period_cutoff_s) * 100.0))
    if cutoff_cs < 0:
        raise ValueError("end_period_cutoff_s must be non-negative")
    total = int(raw_cs.sum())
    if total > period_cs:
        return _place_cutting_overflow(raw_cs, period_cs, cutoff_cs)
    if total == period_cs:
        return raw_cs.copy()
    return _fill_clock(raw_cs, period_cs, cutoff_cs)


def _place_cutting_overflow(raw_cs: np.ndarray, period_cs: int, cutoff_cs: int) -> np.ndarray:
    n = int(raw_cs.size)
    out = np.empty(n, dtype=np.int64)
    remaining = int(period_cs)
    index = 0
    while index < n:
        left = n - index
        raw = int(raw_cs[index])
        starts_in_window = remaining < cutoff_cs
        if left == 1 or starts_in_window or raw > remaining - (left - 1):
            out[index:] = _integer_allocate(raw_cs[index:], remaining)
            return out
        out[index] = raw
        remaining -= raw
        index += 1
    raise RuntimeError("overflow placement ended before the clock was filled")


def _fill_clock(raw_cs: np.ndarray, period_cs: int, cutoff_cs: int) -> np.ndarray:
    """Add the missing centiseconds without extending end-of-period possessions.

    A possession is inside the window when the centiseconds remaining at its
    start are strictly less than ``cutoff_cs``. Those possessions stay at
    their raw length. Spare time moves to possessions that start outside it.
    """
    raw_cs = np.asarray(raw_cs, dtype=np.int64)
    n = int(raw_cs.size)
    deficit = int(period_cs) - int(raw_cs.sum())
    if deficit < 0:
        raise ValueError("fill_clock called on a period that is already long")
    if deficit == 0:
        return raw_cs.copy()
    extra = np.zeros(n, dtype=np.int64)
    blocked = np.zeros(n, dtype=bool)
    pool = deficit
    for _ in range(n + 2):
        alloc = raw_cs + extra
        starts = int(period_cs) - (np.cumsum(alloc) - alloc)
        in_window = starts < cutoff_cs
        revoke = in_window & (extra > 0)
        if np.any(revoke):
            pool += int(extra[revoke].sum())
            extra[revoke] = 0
            blocked[revoke] = True
            continue
        blocked = blocked | in_window
        if pool == 0:
            if int(alloc.sum()) != int(period_cs):
                raise RuntimeError(f"filled period sums to {int(alloc.sum())}, expected {period_cs}")
            return alloc
        eligible = ~blocked
        if not np.any(eligible):
            return _integer_allocate(raw_cs, period_cs)
        extra[eligible] = extra[eligible] + _distribute_extra(raw_cs[eligible].astype(float), pool)
        pool = 0
    raise RuntimeError("clock fill did not converge")


def _integer_allocate(weights: np.ndarray, total: int) -> np.ndarray:
    """Positive integers proportional to ``weights`` that sum to ``total``.

    The last entry is the clock-expiry possession: it is whatever centiseconds
    remain, so the period ends at 0.
    """
    weights = np.asarray(weights, dtype=np.float64)
    n = int(weights.size)
    total = int(total)
    if n == 0 or np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("allocation weights must be positive")
    if total < n:
        raise ValueError(f"need at least {n} centiseconds for {n} possessions, got {total}")
    if n == 1:
        return np.array([total], dtype=np.int64)
    scaled = weights * (total / float(weights.sum()))
    base = np.floor(scaled).astype(np.int64)
    frac = scaled - base
    base = np.maximum(base, 1)
    diff = total - int(base.sum())
    if diff > 0:
        order = np.argsort(-frac, kind="mergesort")
        for step in range(diff):
            base[int(order[step % n])] += 1
    elif diff < 0:
        order = np.argsort(frac, kind="mergesort")
        step = 0
        while diff < 0:
            j = int(order[step % n])
            if base[j] > 1:
                base[j] -= 1
                diff += 1
            step += 1
            if step > n * (total + 2):
                raise ValueError("integer allocation could not fit the period")
    base[-1] = total - int(base[:-1].sum())
    if int(base[-1]) < 1:
        need = 1 - int(base[-1])
        for j in np.argsort(-base[:-1], kind="mergesort"):
            spare = int(base[j] - 1)
            if spare <= 0:
                continue
            take = min(spare, need)
            base[j] -= take
            need -= take
            if need == 0:
                break
        if need != 0:
            raise ValueError("clock-expiry possession could not be given a centisecond")
        base[-1] = 1
    if int(base.sum()) != total or np.any(base < 1):
        raise RuntimeError("allocation does not fill the period")
    return base.astype(np.int64, copy=False)


def _distribute_extra(weights: np.ndarray, total: int) -> np.ndarray:
    """Non-negative integers proportional to ``weights`` summing to ``total``."""
    weights = np.asarray(weights, dtype=np.float64)
    n = int(weights.size)
    total = int(total)
    if n == 0:
        raise ValueError("no possessions can take the spare time")
    if total < 0:
        raise ValueError("spare time is negative")
    if total == 0:
        return np.zeros(n, dtype=np.int64)
    if n == 1:
        return np.array([total], dtype=np.int64)
    scaled = weights * (total / float(weights.sum()))
    base = np.floor(scaled).astype(np.int64)
    left = total - int(base.sum())
    order = np.argsort(-(scaled - base), kind="mergesort")
    for step in range(left):
        base[int(order[step])] += 1
    if int(base.sum()) != total or np.any(base < 0):
        raise RuntimeError("spare-time allocation failed")
    return base
