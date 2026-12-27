"""Pace, three-point share and make-rate shifts by lead and quarter.

Fit on 2020-21 through 2025-26 possessions before the last two minutes of
regulation. Each team is compared with its own expected scoring in that
matchup (walk-forward offense plus opponent defense, minus the league), so
the table is not a stand-in for team quality. Effects are centered so the
possession-weighted average is zero. Last two minutes stay with EndGamePolicy.
"""

import math
from typing import NamedTuple

# Offense margin bins: <=-15, -14:-8, -7:-3, -2:2, 3:7, 8:14, >=15.
# Columns are quarters 1-4. Pace is a possession-duration multiplier.
_PACE = (
    (1.0072, 0.9871, 0.9792, 0.9748),
    (1.0195, 0.9963, 0.9893, 0.9991),
    (1.0199, 0.9929, 0.9982, 1.0522),
    (0.9749, 0.9904, 0.9989, 1.1065),
    (0.9336, 0.9813, 1.0006, 1.1280),
    (0.9285, 0.9724, 1.0013, 1.1166),
    (0.8825, 0.9488, 0.9789, 1.0636),
)
_THREE = (
    (0.0064, -0.0051, 0.0006, 0.0100),
    (-0.0087, -0.0129, -0.0056, 0.0062),
    (-0.0065, -0.0048, -0.0077, 0.0008),
    (-0.0039, -0.0066, -0.0025, -0.0097),
    (0.0068, -0.0010, 0.0029, -0.0109),
    (0.0218, 0.0063, 0.0062, -0.0111),
    (0.0535, 0.0241, 0.0156, 0.0194),
)
_MAKE = (
    (-0.0264, 0.0048, 0.0064, 0.0059),
    (-0.0015, 0.0004, 0.0055, -0.0001),
    (0.0026, 0.0009, 0.0031, -0.0051),
    (0.0042, -0.0053, 0.0037, -0.0132),
    (0.0095, -0.0017, -0.0014, -0.0127),
    (-0.0080, -0.0035, -0.0010, -0.0077),
    (-0.0152, -0.0060, 0.0052, -0.0083),
)
# League field-goal make rate on the fit sample, used to turn a make-rate
# delta into a logit shift.
_LEAGUE_MAKE = 0.4714
_MAKE_SLOPE = _LEAGUE_MAKE * (1.0 - _LEAGUE_MAKE)


class ScoreTimeEffect(NamedTuple):
    pace: float
    three: float
    make: float

    @property
    def make_logit(self):
        return 0.0 if self.make == 0.0 else self.make / _MAKE_SLOPE


IDENTITY = ScoreTimeEffect(1.0, 0.0, 0.0)


def lead_bin(margin):
    """Index of the offense-margin bin used by the fitted tables."""
    lead = int(margin)
    if lead <= -15:
        return 0
    if lead <= -8:
        return 1
    if lead <= -3:
        return 2
    if lead <= 2:
        return 3
    if lead <= 7:
        return 4
    if lead <= 14:
        return 5
    return 6


def lookup(margin, quarter, seconds_left=None):
    """Effect for this lead and quarter. Identity in the last two minutes."""
    if seconds_left is not None and float(seconds_left) <= 120:
        return IDENTITY
    q = 4 if int(quarter) >= 4 else max(1, int(quarter))
    row = lead_bin(margin)
    col = q - 1
    return ScoreTimeEffect(_PACE[row][col], _THREE[row][col], _MAKE[row][col])


def apply_to_rates(rates, shots, points, effect):
    """Copy of rates with three-point share and make rates moved by `effect`."""
    if effect.three == 0.0 and effect.make == 0.0:
        return rates
    out = dict(rates)
    if effect.three:
        shot_mass = sum(max(out[shot], 0.0) for shot in shots)
        threes = [shot for shot in shots if points[shot] == 3]
        twos = [shot for shot in shots if points[shot] == 2]
        three_mass = sum(max(out[shot], 0.0) for shot in threes)
        two_mass = shot_mass - three_mass
        if shot_mass > 0 and three_mass > 0 and two_mass > 0:
            share = three_mass / shot_mass
            target = min(0.90, max(0.05, share + effect.three))
            three_scale = (target * shot_mass) / three_mass
            two_scale = ((1.0 - target) * shot_mass) / two_mass
            for shot in threes:
                out[shot] *= three_scale
            for shot in twos:
                out[shot] *= two_scale
    if effect.make:
        shift = effect.make_logit
        for shot in shots:
            key = f"{shot}_pct"
            p = min(max(out[key], 1e-6), 1.0 - 1e-6)
            x = math.log(p) - math.log1p(-p) + shift
            out[key] = 1.0 / (1.0 + math.exp(-min(max(x, -60.0), 60.0)))
    return out
