"""Score-blind regulation rotation.

The live loop puts this lineup on the floor, then blowout and foul trouble
can take players off. Minutes are the clock while a player is one of the
five. They are not a factor applied to a finished box score.

``STARTER_MINUTE_PRIOR`` is declared. It is not estimated from games. When
the caller passes weights, those weights are the shares.
"""

from __future__ import annotations

import numpy as np

STARTER_MINUTE_PRIOR = 32.0
REGULATION_PLAYER_MINUTES = 240
_PERIODS = 4
_MINUTES_PER_PERIOD = 12
_MAX_MINUTES = 48


def default_minute_weights(
    roster: list[int],
    starters: list[int],
    *,
    starter_minutes: float = STARTER_MINUTE_PRIOR,
) -> dict[int, float]:
    """Starters at the declared prior. The rest of the roster splits what is left."""

    if not np.isfinite(starter_minutes) or not 0 < float(starter_minutes) <= _MAX_MINUTES:
        raise ValueError("starter minute prior must be in (0, 48]")
    bench = [player for player in roster if player not in set(starters)]
    if not bench:
        return {player: float(_MAX_MINUTES) for player in starters}
    rest = REGULATION_PLAYER_MINUTES - float(starter_minutes) * len(starters)
    if rest < 0:
        raise ValueError("starter minute prior leaves no time for the bench")
    each = rest / len(bench)
    weights = {player: float(starter_minutes) for player in starters}
    weights.update({player: each for player in bench})
    return weights


def build_regulation_schedule(
    roster: list[int],
    starters: list[int],
    weights: dict | None,
) -> tuple[np.ndarray, dict[int, int]]:
    """Lineups of shape ``(4, 12, 5)`` and integer minutes per player.

    Indices point into ``roster``. The minutes sum to 240 and no player is
    given more than 48. The announced five open the game and take the closing
    minutes when their weights, and the bench weights, leave room for both.
    The middle is filled by whoever has the most minutes left. A player whose
    weight is 0 does not play.
    """

    ids = _roster(roster)
    starter_ids = _starters(starters, ids)
    shares = _weights(ids, starter_ids, weights)
    minutes = _integer_minutes(ids, shares)
    budget = np.array([minutes[player] for player in ids], dtype=np.int32)
    starter_index = {ids.index(player) for player in starter_ids}
    opening, closing = _bookends(budget, starter_index)
    starter_line = np.array(sorted(starter_index), dtype=np.int32)
    slots = np.empty((_PERIODS * _MINUTES_PER_PERIOD, 5), dtype=np.int32)
    if opening:
        slots[:opening] = starter_line
        budget[starter_line] -= opening
    middle_end = _MAX_MINUTES - closing
    for minute in range(opening, middle_end):
        chosen = _pick_most_remaining(budget)
        budget[chosen] -= 1
        slots[minute] = chosen
    if closing:
        slots[middle_end:] = starter_line
        budget[starter_line] -= closing
    if int(budget.sum()) != 0:
        raise RuntimeError("rotation did not use every assigned minute")
    return slots.reshape(_PERIODS, _MINUTES_PER_PERIOD, 5), minutes


def _roster(roster: list[int]) -> list[int]:
    if isinstance(roster, (str, bytes)) or roster is None:
        raise ValueError("roster must be a list of player ids")
    ids = [_require_int(player, "roster") for player in roster]
    if len(ids) < 5:
        raise ValueError("roster needs at least five players")
    if len(ids) != len(set(ids)):
        raise ValueError("roster has duplicate ids")
    return ids


def _starters(starters: list[int], roster: list[int]) -> list[int]:
    ids = [_require_int(player, "starters") for player in starters]
    if len(ids) != 5 or len(set(ids)) != 5:
        raise ValueError("starters must be five distinct players")
    missing = [player for player in ids if player not in set(roster)]
    if missing:
        raise ValueError(f"starters not on the roster: {missing}")
    return ids


def _weights(roster: list[int], starters: list[int], weights: dict | None) -> dict[int, float]:
    if weights is None:
        return default_minute_weights(roster, starters)
    if not isinstance(weights, dict):
        raise TypeError("minute weights must be a dict of player id to minutes")
    roster_ids = set(roster)
    shares = {player: 0.0 for player in roster}
    for player, value in weights.items():
        player_id = _require_int(player, "minute weights player id")
        if player_id not in roster_ids:
            raise ValueError(f"minute weight player {player_id} is not on the roster")
        number = _require_real(value)
        if number < 0:
            raise ValueError(f"minute weight for {player_id} must be nonnegative")
        shares[player_id] = number
    if sum(shares.values()) <= 0:
        raise ValueError("minute weights must include a positive value")
    return shares


def _integer_minutes(roster: list[int], weights: dict[int, float]) -> dict[int, int]:
    raw = np.array([weights[player] for player in roster], dtype=float)
    positive = raw > 0
    if int(positive.sum()) < 5:
        need = 5 - int(positive.sum())
        fill = np.flatnonzero(~positive)[:need]
        raw[fill] = float(raw[positive].mean()) if np.any(positive) else 1.0
    scaled = raw / raw.sum() * REGULATION_PLAYER_MINUTES
    for _ in range(len(roster) + 1):
        capped = scaled > _MAX_MINUTES
        if not np.any(capped):
            break
        overflow = float((scaled[capped] - _MAX_MINUTES).sum())
        scaled[capped] = _MAX_MINUTES
        room = scaled < _MAX_MINUTES
        if not np.any(room) or float(scaled[room].sum()) <= 0:
            raise RuntimeError("cannot place 240 player-minutes on this roster")
        scaled[room] += overflow * scaled[room] / scaled[room].sum()
    minutes = np.floor(scaled + 1e-9).astype(int)
    leftover = REGULATION_PLAYER_MINUTES - int(minutes.sum())
    order = np.argsort(-(scaled - minutes))
    for index in order:
        if leftover == 0:
            break
        if minutes[index] < _MAX_MINUTES:
            minutes[index] += 1
            leftover -= 1
    if leftover or int(minutes.sum()) != REGULATION_PLAYER_MINUTES or np.any(minutes > _MAX_MINUTES):
        raise RuntimeError("minute targets do not sum to 240")
    return {player: int(minutes[index]) for index, player in enumerate(roster)}


def _bookends(budget: np.ndarray, starter_index: set[int]) -> tuple[int, int]:
    """Opening and closing minutes the announced five can take without stranding the bench.

    A full first quarter plus a 6-minute close is the first pair that fits.
    Each bench minute still has to land in the middle, so a long bench
    assignment shortens the bookends. Five-man rosters play the whole game.
    """

    starter_idx = np.array(sorted(starter_index), dtype=int)
    bench = np.array([index for index in range(len(budget)) if index not in starter_index], dtype=int)
    if bench.size == 0 or int(budget[bench].max()) == 0:
        return _MAX_MINUTES, 0
    min_starter = int(budget[starter_idx].min())
    max_bench = int(budget[bench].max())
    for opening in range(12, -1, -1):
        for closing in range(6, -1, -1):
            if opening + closing > min_starter:
                continue
            middle = _MAX_MINUTES - opening - closing
            starter_left = min_starter - opening - closing
            if max_bench <= middle and starter_left <= middle:
                return opening, closing
    return 0, 0


def _pick_most_remaining(budget: np.ndarray) -> np.ndarray:
    order = np.lexsort((np.arange(len(budget)), -budget))
    chosen = order[:5]
    if np.any(budget[chosen] <= 0):
        raise RuntimeError("fewer than five players have minutes left")
    return chosen.astype(np.int32)


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _require_real(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"minute weight must be a real number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"minute weight must be finite, got {value!r}")
    return number
