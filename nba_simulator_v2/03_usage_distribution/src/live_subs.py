"""In-game pulls for one team.

Copied to match ``02_player_rotation/minutes_gbm/ingame_subs.py``. This
module does not import that layer. The template is not scaled after the fact:
a pulled player leaves the court, and realized minutes are whatever the
clock then records.

``margin`` is this team's score minus the opponent's. Positive means leading.
Blowout pulls this team's starters who are on the court only when the team is
leading. Trailing starters stay. Foul trouble pulls that player on either
side of the score. Blowout is applied first, then foul trouble. A player who
matches both is returned once.
"""

from __future__ import annotations

import numpy as np

from src.live_config import LiveSimConfig


def players_to_pull(
    on_court,
    starters,
    margin,
    seconds_remaining,
    period,
    personal_fouls,
    config: LiveSimConfig | None = None,
) -> list[int]:
    """Players to take off under the blowout and foul-trouble rules."""

    settings = config if config is not None else LiveSimConfig()
    if not isinstance(settings, LiveSimConfig):
        raise TypeError("config must be LiveSimConfig")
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


def replace_pulled(
    on_court,
    roster,
    pulled,
    unavailable: set[int] | None = None,
) -> list[int]:
    """Swap pulled ids for the next roster player who is off the court.

    Previously removed players stay in ``unavailable`` so a blowout cannot
    rotate the same starter straight back in. If nobody is left, the pulled
    player stays and the lineup remains five.
    """

    on_ids = [int(player) for player in on_court]
    roster_ids = [int(player) for player in roster]
    pulled_set = {int(player) for player in pulled}
    blocked = {int(player) for player in (unavailable or set())}
    if not pulled_set:
        return on_ids
    on_set = set(on_ids)
    candidates = [
        player
        for player in roster_ids
        if player not in on_set and player not in blocked and player not in pulled_set
    ]
    new: list[int] = []
    cursor = 0
    for player in on_ids:
        if player in pulled_set and cursor < len(candidates):
            new.append(candidates[cursor])
            cursor += 1
        else:
            new.append(player)
    if len(new) != len(on_ids):
        raise RuntimeError("replacement changed the lineup length")
    return new


def _blowout(period: int, margin: float, seconds_remaining: float, config: LiveSimConfig) -> bool:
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
            raise ValueError(
                f"personal fouls must be nonnegative, got {foul_count} for player {player_id}"
            )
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
