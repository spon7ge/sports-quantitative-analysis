"""In-game pulls for one team. Stage 3 applies them on the simulated path.

These rules override the score-blind rotation template when Stage 3 applies
them. This module does not edit a schedule, does not run the possession loop,
and does not multiply template minutes after the draw.

Blowout defaults are the declared garbage-time constants in
``minutes_gbm.config`` (20 points, or 15 points with 300 seconds left). Those
numbers were declared, not refit. A historical fitter is not required to run
the rules. ``blowout.py`` still labels garbage time in the fourth quarter only;
this pull rule follows the Stage 2 contract and fires for period >= 4, which
includes overtime.

``margin`` is this team's score minus the opponent's. Positive means this team
is leading. Only then does the blowout rule pull this team's starters who are
on the court. Trailing starters stay. Foul trouble pulls that player on either
side of the score.

Blowout is applied first, then foul trouble. A player who matches both is
returned once. The result is sorted unique player ids.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minutes_gbm.config import GARBAGE_LATE_MARGIN, GARBAGE_LATE_SECONDS, GARBAGE_MARGIN


@dataclass(frozen=True)
class InGameSubConfig:
    """Declared pull thresholds. Blowout numbers match the garbage constants and were not refit.

    Foul-trouble counts are also declared, not estimated: 5 personal fouls, or
    4 in periods 1, 2, and 3. The NBA disqualifies a player at 6.
    """

    blowout_margin: float = float(GARBAGE_MARGIN)
    blowout_late_margin: float = float(GARBAGE_LATE_MARGIN)
    blowout_late_seconds: float = float(GARBAGE_LATE_SECONDS)
    foul_trouble_pf: int = 5
    foul_trouble_early_pf: int = 4
    foul_trouble_early_periods: tuple[int, ...] = (1, 2, 3)

    def __post_init__(self) -> None:
        if min(self.blowout_margin, self.blowout_late_margin, self.blowout_late_seconds) < 0:
            raise ValueError("blowout thresholds must be nonnegative")
        if self.foul_trouble_pf < 1 or self.foul_trouble_early_pf < 1:
            raise ValueError("foul thresholds must be positive")
        if any(not _is_int(period) or int(period) < 1 for period in self.foul_trouble_early_periods):
            raise ValueError("foul-trouble periods must be positive integers")
        object.__setattr__(self, "foul_trouble_early_periods", tuple(int(period) for period in self.foul_trouble_early_periods))


def players_to_pull(
    on_court,
    starters,
    margin,
    seconds_remaining,
    period,
    personal_fouls,
    config: InGameSubConfig | None = None,
) -> list[int]:
    """Players to take off the court under the blowout and foul-trouble rules.

    Stage 3 calls this on the simulated path. A match overrides the score-blind
    template for those players. The template itself stays score-blind, and this
    function does not scale its minutes.
    """
    settings = config if config is not None else InGameSubConfig()
    if not isinstance(settings, InGameSubConfig):
        raise TypeError("config must be InGameSubConfig")
    period_n = _require_int(period, "period")
    if period_n < 1:
        raise ValueError(f"period must be positive, got {period_n}")
    seconds = _require_real(seconds_remaining, "seconds_remaining")
    if seconds < 0:
        raise ValueError(f"seconds_remaining must be nonnegative, got {seconds}")
    margin_n = _require_real(margin, "margin")
    on_ids = _id_list(on_court, "on_court")
    starter_ids = set(_id_list(starters, "starters"))
    fouls = _foul_map(personal_fouls)

    pulled: list[int] = []
    if _blowout(period_n, margin_n, seconds, settings) and margin_n > 0:
        pulled.extend(player for player in on_ids if player in starter_ids)
    early_periods = settings.foul_trouble_early_periods
    for player in on_ids:
        count = fouls.get(player, 0)
        early = period_n in early_periods and count >= settings.foul_trouble_early_pf
        if count >= settings.foul_trouble_pf or early:
            pulled.append(player)
    return sorted(set(pulled))


def _blowout(period: int, margin: float, seconds_remaining: float, config: InGameSubConfig) -> bool:
    if period < 4:
        return False
    size = abs(margin)
    if size >= config.blowout_margin:
        return True
    return seconds_remaining <= config.blowout_late_seconds and size >= config.blowout_late_margin


def _foul_map(personal_fouls) -> dict[int, int]:
    if personal_fouls is None:
        raise ValueError("personal_fouls is required")
    fouls: dict[int, int] = {}
    for player, count in personal_fouls.items():
        player_id = _require_int(player, "personal_fouls player id")
        foul_count = _require_int(count, "personal_fouls")
        if foul_count < 0:
            raise ValueError(f"personal fouls must be nonnegative, got {foul_count} for player {player_id}")
        fouls[player_id] = foul_count
    return fouls


def _id_list(values, name: str) -> list[int]:
    if values is None:
        raise ValueError(f"{name} is required")
    return [_require_int(value, name) for value in values]


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _require_int(value, name: str) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _require_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number
