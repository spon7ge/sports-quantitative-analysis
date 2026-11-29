from __future__ import annotations

import numpy as np
import pandas as pd
from game_enviroment.constants import OT_MIN, REG_MIN, SPREAD_EDGES
from game_enviroment.pace import predict_dev
from game_enviroment.pbp_script import (
    BONUS_THRESHOLD,
    late_checkpoints,
    margin_bucket,
    ot_path_probability,
)


def _col(df, name, default=0.0):
    if name not in df:
        return np.full(len(df), default)
    return (
        pd.to_numeric(df[name], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(default)
        .to_numpy(float)
    )


def fit_ot(df):
    overtime = df.n_ot.ge(1).astype(float)
    overall = float(overtime.mean())
    probabilities = []

    for low, high in zip(SPREAD_EDGES[:-1], SPREAD_EDGES[1:]):
        bucket = df.home_spread.abs().ge(low) & df.home_spread.abs().lt(high)
        probabilities.append(
            float((overtime[bucket].sum() + 50 * overall) / (bucket.sum() + 50))
        )

    return {
        "p_ot_overall": overall,
        "p_ot_by_spread_bucket": probabilities,
        "p_more_given_ot": float(df.n_ot.ge(2).sum() / max(1, overtime.sum())),
    }


def _ot_probability(table, spread):
    spread = np.asarray(spread, dtype=float)
    buckets = np.clip(
        np.searchsorted(SPREAD_EDGES, np.abs(spread), side="right") - 1,
        0,
        3,
    )
    return np.where(
        np.isfinite(spread),
        np.asarray(table["p_ot_by_spread_bucket"])[buckets],
        table["p_ot_overall"],
    )


def fit_split(df):
    counts = (
        (df.home_poss - df.away_poss)
        .round()
        .astype(int)
        .value_counts(normalize=True)
        .sort_index()
    )
    return {
        "values": counts.index.tolist(),
        "probs": counts.tolist(),
    }


def fit_scoring(df):
    poss = np.r_[
        df.home_poss.to_numpy(),
        df.away_poss.to_numpy(),
    ]
    pts = np.r_[
        df.home_pts.to_numpy(),
        df.away_pts.to_numpy(),
    ]
    off = np.r_[
        _col(df, "lineup_off_rating_h"),
        _col(df, "lineup_off_rating_a"),
    ]
    defense = np.r_[
        _col(df, "lineup_def_rating_a"),
        _col(df, "lineup_def_rating_h"),
    ]
    home = np.r_[np.ones(len(df)), np.zeros(len(df))]
    keep = (
        np.isfinite(poss)
        & (poss > 0)
        & np.isfinite(pts)
        & np.isfinite(off)
        & np.isfinite(defense)
    )
    if not keep.any():
        raise ValueError("scoring fit needs games with possessions")
    poss, pts = poss[keep], pts[keep]
    off, defense, home = off[keep], defense[keep], home[keep]
    # A one-possession game should not count as much as a 100-possession game.
    off_center = float(np.average(off, weights=poss))
    def_center = float(np.average(defense, weights=poss))
    off_c = off - off_center
    def_c = defense - def_center
    # A constant rating is the training-mean fallback. Leaving it in the
    # least squares problem splits the intercept arbitrarily.
    if np.nanstd(off_c) < 1e-8:
        off_c = np.zeros_like(off)
    if np.nanstd(def_c) < 1e-8:
        def_c = np.zeros_like(defense)

    weight = np.sqrt(poss)
    x = np.column_stack(
        [
            np.ones(len(poss)),
            off_c,
            def_c,
            home,
        ]
    )
    beta = np.linalg.lstsq(
        x * weight[:, None], (pts / poss) * weight, rcond=None
    )[0]
    if np.nanstd(off) < 1e-8:
        beta[1] = 0.0
    if np.nanstd(defense) < 1e-8:
        beta[2] = 0.0
    return {
        "beta": beta.tolist(),
        "off_center": off_center,
        "def_center": def_center,
        "market_weight": 0.5,
    }


def _ppp(scoring, off, defense, home):
    b = scoring["beta"]
    return np.maximum(
        0.05,
        b[0]
        + b[1] * (off - scoring["off_center"])
        + b[2] * (defense - scoring["def_center"])
        + b[3] * home,
    )


def _score_means(scoring, df, home_poss, away_poss):
    h = home_poss * _ppp(
        scoring,
        _col(df, "lineup_off_rating_h"),
        _col(df, "lineup_def_rating_a"),
        1,
    )
    a = away_poss * _ppp(
        scoring,
        _col(df, "lineup_off_rating_a"),
        _col(df, "lineup_def_rating_h"),
        0,
    )
    total, margin = h + a, h - a
    market_total = _col(df, "total", np.nan)
    market_margin = -_col(df, "home_spread", np.nan)
    weight = scoring["market_weight"]

    total = (1 - weight) * total + weight * np.where(
        np.isfinite(market_total), market_total, total
    )
    margin = (1 - weight) * margin + weight * np.where(
        np.isfinite(market_margin), market_margin, margin
    )
    return (total + margin) / 2.0, (total - margin) / 2.0


# Minutes from the opening tip. 42 is six minutes left in regulation and 46
# is two minutes left. The quarter marks are where the penalty resets.
CHECKPOINT_MINUTES = (12.0, 24.0, 36.0, 42.0, 46.0, 48.0)
_SEGMENTS = (
    (0.0, 12.0, 1),
    (12.0, 24.0, 2),
    (24.0, 36.0, 3),
    (36.0, 42.0, 4),
    (42.0, 46.0, 4),
    (46.0, 48.0, 4),
)


def margin_paths(final, game_minutes, h1=None, regulation=None, knots=None):
    """Margin at each minute mark, from the tip through the final buzzer.

    Index 0 is the opening tip and index 48 is the end of regulation, so a
    regulation game has 49 marks. The last index is the published final
    margin. With a halftime and a regulation margin, the path runs from a
    tie to halftime, then to the end of regulation, then through overtime.
    Knots are the simulated marks, including six minutes and two minutes, so
    a comeback is not drawn as a straight line. Without those splits the
    path stays at the final margin for the whole game. Positive means the
    home team leads.
    """

    final = np.asarray(final, dtype=float).reshape(-1)
    minutes = np.asarray(game_minutes, dtype=float).reshape(-1)
    if final.shape != minutes.shape:
        raise ValueError("final margin and game length must align")
    if knots is not None:
        return _knot_paths(final, minutes, knots)
    flat = h1 is None
    if h1 is None:
        h1 = final
        regulation = final
    else:
        h1 = np.asarray(h1, dtype=float).reshape(-1)
        regulation = np.asarray(regulation, dtype=float).reshape(-1)
        if h1.shape != final.shape or regulation.shape != final.shape:
            raise ValueError("half margins must align with the final margin")
    paths = []
    for start, middle, end, length in zip(h1, regulation, final, minutes):
        ticks = int(np.rint(length))
        if ticks < REG_MIN or (ticks - REG_MIN) % OT_MIN != 0:
            raise ValueError(
                "game length must be 48 minutes plus whole overtime periods"
            )
        if not np.isfinite([start, middle, end]).all():
            raise ValueError("margins must be finite")
        # One sample at every minute mark, including minute 0 and minute 48.
        path = np.empty(ticks + 1, dtype=float)
        if flat:
            path[:] = end
            paths.append(path)
            continue
        for tick in range(ticks + 1):
            if tick <= 24:
                path[tick] = (tick / 24.0) * start
            elif tick <= REG_MIN:
                path[tick] = start + ((tick - 24) / 24.0) * (middle - start)
            else:
                span = ticks - REG_MIN
                path[tick] = middle + ((tick - REG_MIN) / span) * (end - middle)
        path[-1] = end
        paths.append(path)
    return paths


def _knot_paths(final, minutes, knots):
    knots = np.asarray(knots, dtype=float)
    if knots.ndim != 2 or knots.shape != (len(final), len(CHECKPOINT_MINUTES)):
        raise ValueError("checkpoint margins must cover the six regulation marks")
    if not np.isfinite(knots).all():
        raise ValueError("checkpoint margins must be finite")
    marks = np.array((0.0, *CHECKPOINT_MINUTES), dtype=float)
    paths = []
    for end, length, knot in zip(final, minutes, knots):
        ticks = int(np.rint(length))
        if ticks < REG_MIN or (ticks - REG_MIN) % OT_MIN != 0:
            raise ValueError(
                "game length must be 48 minutes plus whole overtime periods"
            )
        if not np.isfinite(end):
            raise ValueError("margins must be finite")
        path = np.empty(ticks + 1, dtype=float)
        values = np.concatenate([[0.0], knot])
        for tick in range(min(ticks, int(REG_MIN)) + 1):
            path[tick] = float(np.interp(tick, marks, values))
        if ticks > int(REG_MIN):
            span = ticks - REG_MIN
            for tick in range(int(REG_MIN) + 1, ticks + 1):
                path[tick] = knot[-1] + ((tick - REG_MIN) / span) * (end - knot[-1])
        path[-1] = end
        paths.append(path)
    return paths


def _margin_sigma(ot_path):
    """Spread of final margins, from the training bucket counts.

    The second moment of the absolute-margin buckets is the variance of a
    signed margin when that distribution is symmetric around zero. It is the
    width used to average the overtime lookup. Counts are missing on older
    models, and those keep the point lookup.
    """

    counts = np.asarray(ot_path.get("final_n") or [], dtype=float)
    edges = np.asarray(ot_path["edges"], dtype=float)
    if (
        counts.ndim != 1
        or counts.size != len(edges) - 1
        or not np.isfinite(counts).all()
        or counts.sum() <= 0
    ):
        return None
    mids = []
    for low, high in zip(edges[:-1], edges[1:]):
        if np.isfinite(high):
            mids.append(0.5 * (low + high))
        else:
            width = edges[-2] - edges[-3] if len(edges) >= 3 else float(low)
            mids.append(float(low) + 0.5 * float(width))
    weights = counts / counts.sum()
    variance = float(np.sum(weights * np.square(mids)))
    if not np.isfinite(variance) or variance <= 1e-8:
        return None
    return float(np.sqrt(variance))


def _average_ot_probability(ot_path, margin_6, margin_2, margin):
    """Expected overtime rate around the mean margin.

    The lookup is a step function of the margin. The cell that contains the
    expected margin is not the average cell. A pick'em lands in the tied
    bucket, where overtime is most common, while most of those games finish
    a few points away from zero.
    """

    margin = np.asarray(margin, dtype=float)
    margin_6 = np.asarray(margin_6, dtype=float)
    margin_2 = np.asarray(margin_2, dtype=float)
    sigma = _margin_sigma(ot_path)
    if sigma is None:
        return ot_path_probability(ot_path, margin_6, margin_2, margin)
    offsets = np.linspace(-4.0, 4.0, 41)
    weights = np.exp(-0.5 * np.square(offsets))
    weights /= weights.sum()
    # np.where evaluates both sides, so the divisor cannot be the raw margin.
    safe = np.where(np.abs(margin) > 1e-6, margin, 1.0)
    scale_6 = np.where(np.abs(margin) > 1e-6, margin_6 / safe, 42.0 / REG_MIN)
    scale_2 = np.where(np.abs(margin) > 1e-6, margin_2 / safe, 46.0 / REG_MIN)
    total = np.zeros(np.shape(margin), dtype=float)
    for offset, weight in zip(offsets, weights, strict=True):
        delta = float(offset) * sigma
        total = total + weight * ot_path_probability(
            ot_path,
            margin_6 + delta * scale_6,
            margin_2 + delta * scale_2,
            margin + delta,
        )
    return total


def _expected_possessions(model, df):
    pace = np.maximum(
        1.0,
        df.lg_poss.to_numpy() + predict_dev(model["model"], df),
    )
    more = model["ot"]["p_more_given_ot"]
    extra = sum(more**k for k in range(5))
    if "pace_state" in model and "ot_path" in model and _uses_trip_lengths(
        model["pace_state"]
    ):
        return _expected_path_possessions(model, df, pace)
    if "pace_state" in model and "ot_path" in model:
        spread = _col(df, "home_spread", np.nan)
        market_margin = np.where(np.isfinite(spread), -spread, 0.0)
        opening = np.where(np.isfinite(spread), 0.5 * np.abs(spread), 0.0)
        h1_mult, h2_mult = _half_multipliers(
            model["pace_state"], opening, 0.5 * market_margin
        )
        margin_6, margin_2 = late_checkpoints(0.5 * market_margin, market_margin)
        expected_ot = (
            _average_ot_probability(
                model["ot_path"], margin_6, margin_2, market_margin
            )
            * extra
        )
        possessions = (
            pace * 0.5 * (h1_mult + h2_mult) + pace * (OT_MIN / REG_MIN) * expected_ot
        )
    else:
        expected_ot = (
            _ot_probability(
                model["ot"],
                _col(df, "home_spread", np.nan),
            )
            * extra
        )
        possessions = pace * (REG_MIN + OT_MIN * expected_ot) / REG_MIN
    gap = np.dot(model["split"]["values"], model["split"]["probs"])
    return possessions + gap / 2.0, possessions - gap / 2.0


def _paired_t(residual, shape, rng):
    nu = residual["nu"]
    scale = residual["scale"]
    rho = residual["rho"]
    z1, z2 = rng.standard_normal(shape), rng.standard_normal(shape)
    denominator = np.sqrt(rng.chisquare(nu, size=shape) / nu)

    return (
        scale * z1 / denominator,
        scale * (rho * z1 + np.sqrt(1 - rho**2) * z2) / denominator,
    )


def _draw(model, df, n, rng):
    shape = (n, len(df))
    residual = model["residual_t"]
    pace = np.maximum(
        1.0,
        df.lg_poss.to_numpy()
        + predict_dev(model["model"], df)
        + residual["scale"] * rng.standard_t(residual["nu"], size=shape),
    )
    if "pace_state" in model:
        return _draw_state(model, df, rng, pace)

    overtime = model["ot"]
    n_ot = (
        rng.random(shape) < _ot_probability(overtime, _col(df, "home_spread", np.nan))
    ).astype(int)
    for k in range(1, 5):
        n_ot += (
            (n_ot == k) & (rng.random(shape) < overtime["p_more_given_ot"])
        ).astype(int)

    minutes = REG_MIN + OT_MIN * n_ot
    possessions = pace * minutes / REG_MIN
    gap = rng.choice(
        model["split"]["values"],
        size=shape,
        p=model["split"]["probs"],
    )
    home_poss = np.maximum(1.0, possessions + gap / 2)
    away_poss = np.maximum(1.0, possessions - gap / 2)

    h, a = _score_means(model["scoring"], df, home_poss, away_poss)
    eh, ea = _paired_t(model["scoring"]["residual"], shape, rng)
    h, a = np.maximum(0.0, h + eh), np.maximum(0.0, a + ea)

    return {
        "home_poss": home_poss,
        "away_poss": away_poss,
        "pace": ((home_poss + away_poss) * REG_MIN / (2 * minutes)),
        "home_pts": h,
        "away_pts": a,
        "game_total": h + a,
        "margin": h - a,
        "n_ot": n_ot,
        "game_minutes": minutes,
    }


def _half_multipliers(state, h1_margin, h2_margin):
    multiplier = np.asarray(state["multiplier"], dtype=float)
    edges = state["edges"]
    return (
        multiplier[0, margin_bucket(h1_margin, edges)],
        multiplier[1, margin_bucket(h2_margin, edges)],
    )


def _uses_trip_lengths(state):
    return _any_length(state.get("lead_seconds")) and _any_length(
        state.get("trail_seconds")
    )


def _any_length(values):
    if not values:
        return False
    flat = np.asarray(values, dtype=object).reshape(-1)
    return any(value is not None for value in flat)


def _foul_commit_scales(df):
    """How fast each defense fouls, relative to one league rate.

    The home defense's fouls put the away offense in the penalty, and those
    fouls scale with how many free throws the away team draws. Equal draws
    keep the league rate. A missing draw on either side keeps it too.
    """

    n = len(df)
    home = _optional_draw(df, "foul_draw_h", n)
    away = _optional_draw(df, "foul_draw_a", n)
    both = np.isfinite(home) & np.isfinite(away) & (home > 0) & (away > 0)
    center = 0.5 * (home + away)
    home_scale = np.ones(n)
    away_scale = np.ones(n)
    # Home commits the fouls that the away offense draws.
    home_scale[both] = np.clip(away[both] / center[both], 0.25, 4.0)
    away_scale[both] = np.clip(home[both] / center[both], 0.25, 4.0)
    return home_scale, away_scale


def _optional_draw(df, name, n):
    if name not in df:
        return np.full(n, np.nan)
    return (
        pd.to_numeric(df[name], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(float)
    )


def _bonus_settings(model):
    bonus = model.get("bonus_state") or {}
    ratio = float(bonus.get("length_ratio", 1.0))
    scoring = float(bonus.get("scoring_ratio", 1.0))
    rate = float(bonus.get("foul_rate", 0.0))
    threshold = int(bonus.get("threshold", BONUS_THRESHOLD))
    if ratio <= 0 or scoring <= 0 or rate < 0 or threshold <= 0:
        raise ValueError(
            "penalty ratios must be positive and the foul rate cannot be negative"
        )
    return {
        "length_ratio": ratio,
        "scoring_ratio": scoring,
        "foul_rate": rate,
        "threshold": threshold,
    }


def _length_table(state):
    seconds = np.asarray(state.get("seconds"), dtype=float)
    n_buckets = len(state["edges"]) - 1
    if seconds.shape != (2, n_buckets):
        raise ValueError(
            "pace seconds must have one row per half and one column per margin"
        )
    if not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("trip lengths must be positive")
    neutral = float(state["neutral"])
    if not np.isfinite(neutral) or neutral <= 0:
        raise ValueError("neutral pace must be positive")
    return seconds, _filled_lengths(state.get("lead_seconds"), n_buckets), _filled_lengths(
        state.get("trail_seconds"), n_buckets
    ), 60.0 / neutral


def _filled_lengths(values, n_buckets):
    if values is None:
        raise ValueError("lead and trail trip lengths must cover every margin bucket")
    rows = np.asarray(values, dtype=object)
    if rows.ndim == 1:
        if len(rows) != n_buckets:
            raise ValueError(
                "lead and trail trip lengths must cover every margin bucket"
            )
        # Older fits stored one row and used it in every quarter.
        rows = np.vstack([rows, rows])
    if rows.shape != (2, n_buckets):
        raise ValueError("lead and trail trip lengths must cover every margin bucket")
    filled = np.empty((2, n_buckets), dtype=float)
    for half in range(2):
        for index in range(n_buckets):
            value = rows[half, index]
            filled[half, index] = np.nan if value is None else float(value)
    return filled


def _state_trips(edges, seconds, lead, trail, margin, half):
    """Leader holds `lead` seconds. Trailer uses `trail`. A tie uses the half."""

    bucket = margin_bucket(margin, edges)
    tied = seconds[half, 0]
    pooled = seconds[half, bucket]
    lead_trip = np.where(np.isfinite(lead[half, bucket]), lead[half, bucket], pooled)
    trail_trip = np.where(np.isfinite(trail[half, bucket]), trail[half, bucket], pooled)
    home = np.where(margin >= 0.0, lead_trip, trail_trip)
    away = np.where(margin >= 0.0, trail_trip, lead_trip)
    return np.where(bucket == 0, tied, home), np.where(bucket == 0, tied, away)


def _bonus_fraction(start, added, threshold):
    """Share of the tick after the defense reaches the penalty.

    Fouls are treated as spread evenly across the tick. A tick that begins
    already in the penalty stays there. The next quarter starts the count over.
    """

    end = np.asarray(start, dtype=float) + np.asarray(added, dtype=float)
    added_safe = np.maximum(np.asarray(added, dtype=float), 0.0)
    crossed = np.where(
        added_safe <= 1e-12,
        0.0,
        (end - threshold) / np.maximum(added_safe, 1e-12),
    )
    fraction = np.clip(crossed, 0.0, 1.0)
    return np.where(np.asarray(start, dtype=float) >= threshold, 1.0, fraction)


def _ppp_pair(model, df):
    scoring = model["scoring"]
    return (
        _ppp(
            scoring,
            _col(df, "lineup_off_rating_h"),
            _col(df, "lineup_def_rating_a"),
            1,
        ),
        _ppp(
            scoring,
            _col(df, "lineup_off_rating_a"),
            _col(df, "lineup_def_rating_h"),
            0,
        ),
    )


def _simulate_regulation(model, df, pace, rng, *, noise, gap):
    """Play regulation as six clock segments.

    Each segment spends the clock on one leader trip and one trailer trip, so
    the trailer can speed up while the leader holds the ball. The penalty
    lengthens the trip of the team attacking the fouling defense and changes
    what that trip scores. A team that draws more free throws sends the
    defense into the penalty sooner than the league foul rate would.
    """

    state = model["pace_state"]
    seconds, lead, trail, reference = _length_table(state)
    bonus = _bonus_settings(model)
    home_scale, away_scale = _foul_commit_scales(df)
    ppp_home, ppp_away = _ppp_pair(model, df)
    shape = pace.shape
    margin = np.zeros(shape)
    home_poss = np.zeros(shape)
    away_poss = np.zeros(shape)
    home_pts = np.zeros(shape)
    away_pts = np.zeros(shape)
    home_mean = np.zeros(shape)
    away_mean = np.zeros(shape)
    home_fouls = np.zeros(shape)
    away_fouls = np.zeros(shape)
    knots = np.zeros(shape + (len(_SEGMENTS),))
    quarter = None
    for index, (start, end, period) in enumerate(_SEGMENTS):
        if period != quarter:
            home_fouls = np.zeros(shape)
            away_fouls = np.zeros(shape)
            quarter = period
        half = 0 if period <= 2 else 1
        home_trip, away_trip = _state_trips(
            state["edges"], seconds, lead, trail, margin, half
        )
        mean_trip = 0.5 * (home_trip + away_trip)
        if not np.isfinite(mean_trip).all() or np.any(mean_trip <= 0):
            raise ValueError("trip length must be positive")
        base = pace * ((end - start) / REG_MIN) * (reference / mean_trip)
        home_mean_fouls = bonus["foul_rate"] * home_scale * np.maximum(base, 0.0)
        away_mean_fouls = bonus["foul_rate"] * away_scale * np.maximum(base, 0.0)
        if noise:
            home_new = rng.poisson(home_mean_fouls)
            away_new = rng.poisson(away_mean_fouls)
        else:
            home_new = home_mean_fouls
            away_new = away_mean_fouls
        # The defense's fouls put the offense in the penalty.
        home_fraction = _bonus_fraction(away_fouls, away_new, bonus["threshold"])
        away_fraction = _bonus_fraction(home_fouls, home_new, bonus["threshold"])
        home_trip = home_trip * (
            1.0 + (bonus["length_ratio"] - 1.0) * home_fraction
        )
        away_trip = away_trip * (
            1.0 + (bonus["length_ratio"] - 1.0) * away_fraction
        )
        mean_trip = 0.5 * (home_trip + away_trip)
        poss = pace * ((end - start) / REG_MIN) * (reference / mean_trip)
        # The split is one second-half total. Period 3 opens at minute 24;
        # the segment that starts at 36 is already the fourth quarter.
        if period == 3 and start == 24.0:
            poss_home = np.maximum(0.0, poss + gap / 2.0)
            poss_away = np.maximum(0.0, poss - gap / 2.0)
        else:
            poss_home = poss
            poss_away = poss
        score_home = ppp_home * poss_home * (
            1.0 + (bonus["scoring_ratio"] - 1.0) * home_fraction
        )
        score_away = ppp_away * poss_away * (
            1.0 + (bonus["scoring_ratio"] - 1.0) * away_fraction
        )
        # The market blend needs this tick's penalty scoring in the mean.
        # Otherwise every bonus trip looks like a shock and is added on top
        # of a market total that already prices a normal free-throw rate.
        home_mean = home_mean + score_home
        away_mean = away_mean + score_away
        if noise:
            shock_home, shock_away = _paired_t(model["scoring"]["residual"], shape, rng)
            score_home = score_home + shock_home * np.sqrt(
                np.maximum(poss_home, 0.0) / np.maximum(pace, 1e-6)
            )
            score_away = score_away + shock_away * np.sqrt(
                np.maximum(poss_away, 0.0) / np.maximum(pace, 1e-6)
            )
        score_home = np.maximum(0.0, score_home)
        score_away = np.maximum(0.0, score_away)
        home_pts = home_pts + score_home
        away_pts = away_pts + score_away
        home_poss = home_poss + poss_home
        away_poss = away_poss + poss_away
        home_fouls = home_fouls + home_new
        away_fouls = away_fouls + away_new
        margin = home_pts - away_pts
        knots[..., index] = margin
    return {
        "home_poss": home_poss,
        "away_poss": away_poss,
        "home_pts": home_pts,
        "away_pts": away_pts,
        "home_mean": home_mean,
        "away_mean": away_mean,
        "knots": knots,
        "margin_6": knots[..., 3],
        "margin_2": knots[..., 4],
        "regulation": knots[..., 5],
    }


def _expected_path_possessions(model, df, pace):
    pace_row = np.asarray(pace, dtype=float).reshape(1, -1)
    gap_mean = float(np.dot(model["split"]["values"], model["split"]["probs"]))
    regulation = _simulate_regulation(
        model,
        df,
        pace_row,
        None,
        noise=False,
        gap=np.full(pace_row.shape, gap_mean),
    )
    probability = _average_ot_probability(
        model["ot_path"],
        regulation["margin_6"],
        regulation["margin_2"],
        regulation["regulation"],
    )
    more = model["ot"]["p_more_given_ot"]
    extra = sum(more**k for k in range(5))
    overtime = pace_row * (OT_MIN / REG_MIN) * probability * extra
    return (regulation["home_poss"] + overtime)[0], (regulation["away_poss"] + overtime)[0]


def _align_margin(margin, raw, published, minute):
    """Spread the market blend from the opening tip across regulation.

    ``published - raw`` is a change in level. Multiplying the path by
    ``published / raw`` flips it when the blend crosses zero, and it is
    unbounded when the raw margin is near zero. A mark at ``minute`` takes
    that fraction of the blend. ``minute`` is one clock mark or the shared
    checkpoints.
    """

    margin = np.asarray(margin, dtype=float)
    delta = np.asarray(published, dtype=float) - np.asarray(raw, dtype=float)
    elapsed = np.asarray(minute, dtype=float) / REG_MIN
    if elapsed.ndim == 0:
        return margin + delta * elapsed
    return margin + delta[..., None] * elapsed


def _draw_path(model, df, rng, pace):
    """Regulation as a few ticks, then overtime from the ticks that were close.

    A comeback and a wire-to-wire lead can finish on the same margin and still
    have different margins at 6:00 and 2:00, so they do not share an overtime
    probability. The published minute path follows those ticks.
    """

    shape = pace.shape
    gap = rng.choice(model["split"]["values"], size=shape, p=model["split"]["probs"])
    regulation = _simulate_regulation(model, df, pace, rng, noise=True, gap=gap)
    margin_6 = regulation["margin_6"]
    margin_2 = regulation["margin_2"]
    raw_regulation = regulation["regulation"]
    probability = ot_path_probability(
        model["ot_path"], margin_6, margin_2, raw_regulation
    )
    overtime = model["ot"]
    n_ot = (rng.random(shape) < probability).astype(int)
    for step in range(1, 5):
        n_ot += (
            (n_ot == step) & (rng.random(shape) < overtime["p_more_given_ot"])
        ).astype(int)

    ot_shared = pace * (OT_MIN / REG_MIN) * n_ot
    ppp_home, ppp_away = _ppp_pair(model, df)
    shock_home, shock_away = _paired_t(model["scoring"]["residual"], shape, rng)
    scale = np.sqrt(np.maximum(ot_shared, 0.0) / np.maximum(pace, 1e-6))
    ot_home = np.maximum(0.0, ppp_home * ot_shared + shock_home * scale)
    ot_away = np.maximum(0.0, ppp_away * ot_shared + shock_away * scale)
    home_poss = regulation["home_poss"] + ot_shared
    away_poss = regulation["away_poss"] + ot_shared
    raw_home = regulation["home_pts"] + ot_home
    raw_away = regulation["away_pts"] + ot_away
    scoring = model["scoring"]
    mean_home = regulation["home_mean"] + ppp_home * ot_shared
    mean_away = regulation["away_mean"] + ppp_away * ot_shared
    weight = float(scoring["market_weight"])
    spread = _col(df, "home_spread", np.nan)
    market_total = _col(df, "total", np.nan)
    market_margin = -spread
    total = (raw_home + raw_away) + weight * np.where(
        np.isfinite(market_total),
        market_total - (mean_home + mean_away),
        0.0,
    )
    margin = (raw_home - raw_away) + weight * np.where(
        np.isfinite(market_margin),
        market_margin - (mean_home - mean_away),
        0.0,
    )
    home = np.maximum(0.0, (total + margin) / 2.0)
    away = np.maximum(0.0, (total - margin) / 2.0)
    minutes = REG_MIN + OT_MIN * n_ot
    published = home - away
    raw_margin = raw_home - raw_away
    scaled = _align_margin(
        regulation["knots"], raw_margin, published, CHECKPOINT_MINUTES
    )
    # Minute 48 is the published final only when the game ended in regulation.
    # Overtime is drawn from this knot to the final score.
    scaled[..., -1] = np.where(n_ot == 0, published, scaled[..., -1])
    return {
        "home_poss": home_poss,
        "away_poss": away_poss,
        "pace": (home_poss + away_poss) * REG_MIN / (2 * minutes),
        "home_pts": home,
        "away_pts": away,
        "game_total": home + away,
        "margin": published,
        "h1_margin": scaled[..., 1],
        "regulation_margin": scaled[..., -1],
        "margin_6": margin_6,
        "margin_2": margin_2,
        "raw_regulation": raw_regulation,
        "checkpoint_margin": scaled,
        "n_ot": n_ot,
        "game_minutes": minutes,
    }


def _draw_state(model, df, rng, pace):
    """Split the game at half, then let the lead change the second-half pace.

    When the model stored separate lead and trail trip lengths, the clock is
    played as a path instead of one pooled multiplier. Overtime uses the
    simulated margin at 6:00 and 2:00 and the regulation score. The
    final-score table was counted on completed games; regulation is the score
    known before overtime points exist.
    """

    if "ot_path" not in model:
        raise ValueError("pace_state requires ot_path")
    if _uses_trip_lengths(model["pace_state"]):
        return _draw_path(model, df, rng, pace)

    shape = pace.shape
    spread = _col(df, "home_spread", np.nan)
    opening = np.where(np.isfinite(spread), 0.5 * np.abs(spread), 0.0)
    h1_mult, _ = _half_multipliers(model["pace_state"], opening, opening)
    h1_shared = pace * 0.5 * h1_mult
    gap = rng.choice(model["split"]["values"], size=shape, p=model["split"]["probs"])
    scoring = model["scoring"]
    ppp_home = _ppp(
        scoring,
        _col(df, "lineup_off_rating_h"),
        _col(df, "lineup_def_rating_a"),
        1,
    )
    ppp_away = _ppp(
        scoring,
        _col(df, "lineup_off_rating_a"),
        _col(df, "lineup_def_rating_h"),
        0,
    )

    def _score(poss_home, poss_away):
        shock_home, shock_away = _paired_t(scoring["residual"], shape, rng)
        scale = np.sqrt(
            np.maximum(0.5 * (poss_home + poss_away), 0.0) / np.maximum(pace, 1e-6)
        )
        return (
            np.maximum(0.0, ppp_home * poss_home + shock_home * scale),
            np.maximum(0.0, ppp_away * poss_away + shock_away * scale),
        )

    h1_home, h1_away = _score(h1_shared, h1_shared)
    _, h2_mult = _half_multipliers(model["pace_state"], opening, h1_home - h1_away)
    h2_shared = pace * 0.5 * h2_mult
    home_h2 = np.maximum(0.0, h2_shared + gap / 2.0)
    away_h2 = np.maximum(0.0, h2_shared - gap / 2.0)
    h2_home, h2_away = _score(home_h2, away_h2)
    regulation = (h1_home + h2_home) - (h1_away + h2_away)
    margin_6, margin_2 = late_checkpoints(h1_home - h1_away, regulation)
    # The lookup's third argument is the regulation margin, not a post-OT score.
    probability = ot_path_probability(model["ot_path"], margin_6, margin_2, regulation)
    overtime = model["ot"]
    n_ot = (rng.random(shape) < probability).astype(int)
    for k in range(1, 5):
        n_ot += (
            (n_ot == k) & (rng.random(shape) < overtime["p_more_given_ot"])
        ).astype(int)

    ot_shared = pace * (OT_MIN / REG_MIN) * n_ot
    ot_home, ot_away = _score(ot_shared, ot_shared)
    home_poss = h1_shared + home_h2 + ot_shared
    away_poss = h1_shared + away_h2 + ot_shared
    raw_home = h1_home + h2_home + ot_home
    raw_away = h1_away + h2_away + ot_away
    mean_home = ppp_home * home_poss
    mean_away = ppp_away * away_poss
    weight = float(scoring["market_weight"])
    market_total = _col(df, "total", np.nan)
    market_margin = -spread
    total = (raw_home + raw_away) + weight * np.where(
        np.isfinite(market_total),
        market_total - (mean_home + mean_away),
        0.0,
    )
    margin = (raw_home - raw_away) + weight * np.where(
        np.isfinite(market_margin),
        market_margin - (mean_home - mean_away),
        0.0,
    )
    home = np.maximum(0.0, (total + margin) / 2.0)
    away = np.maximum(0.0, (total - margin) / 2.0)
    minutes = REG_MIN + OT_MIN * n_ot
    published = home - away
    raw_margin = raw_home - raw_away
    h1_margin = _align_margin(h1_home - h1_away, raw_margin, published, REG_MIN / 2.0)
    regulation_margin = _align_margin(regulation, raw_margin, published, REG_MIN)
    regulation_margin = np.where(n_ot == 0, published, regulation_margin)
    return {
        "home_poss": home_poss,
        "away_poss": away_poss,
        "pace": (home_poss + away_poss) * REG_MIN / (2 * minutes),
        "home_pts": home,
        "away_pts": away,
        "game_total": home + away,
        "margin": published,
        "h1_margin": h1_margin,
        "regulation_margin": regulation_margin,
        "n_ot": n_ot,
        "game_minutes": minutes,
    }
