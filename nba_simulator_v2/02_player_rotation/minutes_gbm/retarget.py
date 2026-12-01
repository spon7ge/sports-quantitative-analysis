"""Edit a planned template schedule so each player's minutes match the quantile model.

The template keeps what it is good at: who plays with whom and when the
substitutions happen. The quantile model sets how many minutes each player gets.
A drawn minute vector is scaled to the schedule's player-seconds, then the
schedule is edited by one-for-one swaps. A player above his target is replaced
by one below his, on the side of the segment that touches the incoming player's
own stint, so new minutes extend existing stints where possible.

Import this module inside the Layer 3 folder: it reuses `src.simulate` for the
schedule invariants and the derived spells.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from minutes_gbm.config import COACH_ROTATION_SIZE, MODEL_VERSION
from minutes_gbm.evaluate import Q_COLUMNS
from src.simulate import lineup_changes, schedule_spells, validate_schedule

KNOTS = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])
TOLERANCE_CS = 100
MAX_MOVES = 2000


def quantile_draw(quantiles: np.ndarray, u: np.ndarray, cap: float = 48.0) -> np.ndarray:
    """Inverse CDF through the five quantiles, with linear tails to 0 and 100 percent."""
    quantiles = np.asarray(quantiles, dtype=float)
    low = np.maximum(0.0, quantiles[:, 0] - (quantiles[:, 1] - quantiles[:, 0]) * (0.10 / 0.15))
    high = np.minimum(cap, quantiles[:, 4] + (quantiles[:, 4] - quantiles[:, 3]) * (0.10 / 0.15))
    grid = np.maximum.accumulate(np.column_stack([low, quantiles, np.maximum(high, quantiles[:, 4])]), axis=1)
    grid = np.clip(grid, 0.0, cap)
    return np.array([np.interp(value, KNOTS, row) for value, row in zip(np.asarray(u, dtype=float), grid, strict=True)])


def coach_rotation(
    minutes: dict[int, float],
    starters,
    size: int = COACH_ROTATION_SIZE,
) -> dict[int, float]:
    """Zero everyone outside the starters and the highest remaining targets.

    The box-score median is 10 players at 5 or more minutes, and that count
    barely moves with the pregame spread. A starter is kept even when a bench
    player has a higher target. Ties on the bench keep the smaller player id.
    A list of `size` or fewer players is returned unchanged.
    """
    if size < 5:
        raise ValueError(f"rotation size must cover the five starters, got {size}")
    starter_ids = [int(player) for player in starters]
    if len(starter_ids) != 5 or len(set(starter_ids)) != 5:
        raise ValueError(
            f"starters must be exactly five distinct player ids, got {starter_ids}"
        )
    cleaned: dict[int, float] = {}
    for player, value in minutes.items():
        player_id = int(player)
        amount = float(value)
        if not np.isfinite(amount):
            raise ValueError(f"minutes for player {player_id} are not finite")
        cleaned[player_id] = max(0.0, amount)
    missing = [player for player in starter_ids if player not in cleaned]
    if missing:
        raise ValueError(f"starters missing from the minute targets: {missing}")
    if len(cleaned) <= size:
        return cleaned
    bench = sorted(
        (player for player in cleaned if player not in set(starter_ids)),
        key=lambda player: (-cleaned[player], player),
    )
    keep = set(starter_ids) | set(bench[: size - 5])
    return {player: cleaned[player] if player in keep else 0.0 for player in cleaned}


def team_targets(minutes: dict[int, float], total_seconds: float, cap_seconds: float) -> dict[int, int]:
    """Scale minutes so the team sums to `total_seconds` of player time, no one above the cap. Centiseconds."""
    players = sorted(minutes)
    raw = np.array([max(0.0, minutes[p]) * 60.0 for p in players])
    if len(players) * cap_seconds < total_seconds:
        raise ValueError(f"{len(players)} players cannot fill {total_seconds} player-seconds at a cap of {cap_seconds}")
    if raw.sum() <= 0:
        raw = np.ones_like(raw)
    low, high = 0.0, total_seconds / raw[raw > 0].min() + 1.0
    for _ in range(100):
        scale = (low + high) / 2
        if np.minimum(cap_seconds, scale * raw).sum() < total_seconds:
            low = scale
        else:
            high = scale
    seconds = np.minimum(cap_seconds, high * raw)
    cs = seconds * 100
    whole = np.floor(cs).astype(np.int64)
    short = int(round(total_seconds * 100)) - int(whole.sum())
    order = np.argsort(-(cs - whole))
    whole[order[:short]] += 1
    return {player: int(value) for player, value in zip(players, whole, strict=True)}


def _seconds_cs(segments) -> dict[int, int]:
    out: dict[int, int] = {}
    for _period, start, end, lineup in segments:
        for player in lineup:
            out[player] = out.get(player, 0) + (end - start)
    return out


def _best_slot(segments, incoming: int, gap: dict[int, int]):
    """Segment, outgoing player, and side for moving time to `incoming`, or None."""
    best, best_key = None, None
    for index, (period, start, end, lineup) in enumerate(segments):
        if incoming in lineup:
            continue
        surplus = [player for player in lineup if gap.get(player, 0) < -TOLERANCE_CS]
        if not surplus:
            continue
        outgoing = min(surplus, key=lambda player: (gap[player], player))
        before = index > 0 and segments[index - 1][0] == period and incoming in segments[index - 1][3]
        after = index + 1 < len(segments) and segments[index + 1][0] == period and incoming in segments[index + 1][3]
        key = (before or after, -gap[outgoing], end - start, -index)
        if best_key is None or key > best_key:
            best_key = key
            best = (index, outgoing, "start" if before else "end" if after else "start")
    return best


def _forced_slot(segments, incoming: int, gap: dict[int, int]):
    """No surplus player shares a segment with an incoming gap: swap out the on-court player closest to surplus."""
    for index, (_period, _start, _end, lineup) in sorted(enumerate(segments), key=lambda item: -(item[1][2] - item[1][1])):
        if incoming not in lineup:
            outgoing = min(lineup, key=lambda player: (gap.get(player, 0), player))
            return index, outgoing, "start"
    return None


def _swap(segments, index: int, outgoing: int, incoming: int, amount: int, side: str) -> None:
    period, start, end, lineup = segments[index]
    swapped = frozenset((set(lineup) - {outgoing}) | {incoming})
    amount = min(amount, end - start)
    if amount == end - start:
        segments[index] = (period, start, end, swapped)
    elif side == "start":
        segments[index : index + 1] = [(period, start, start + amount, swapped), (period, start + amount, end, lineup)]
    else:
        segments[index : index + 1] = [(period, start, end - amount, lineup), (period, end - amount, end, swapped)]


def _merge(segments):
    merged = []
    for segment in segments:
        if merged and merged[-1][0] == segment[0] and merged[-1][3] == segment[3] and merged[-1][2] == segment[1]:
            merged[-1] = (segment[0], merged[-1][1], segment[2], segment[3])
        else:
            merged.append(segment)
    return merged


def retarget_segments(segments, targets: dict[int, int]) -> tuple[list[tuple[int, int, int, tuple[int, ...]]], float]:
    """Swap players inside the schedule until seconds match `targets` (centiseconds). Returns segments and max residual seconds."""
    work = [(int(p), int(s), int(e), frozenset(int(x) for x in lineup)) for p, s, e, lineup in sorted(segments, key=lambda seg: (seg[0], seg[1]))]
    current = _seconds_cs(work)
    players = set(targets) | set(current)
    for _ in range(MAX_MOVES):
        gap = {player: targets.get(player, 0) - current.get(player, 0) for player in players}
        deficits = sorted((player for player in players if gap[player] > TOLERANCE_CS), key=lambda player: (-gap[player], player))
        if not deficits:
            break
        slot, incoming = None, None
        for incoming in deficits:
            slot = _best_slot(work, incoming, gap)
            if slot is not None:
                break
        if slot is None:
            incoming = deficits[0]
            slot = _forced_slot(work, incoming, gap)
            if slot is None:
                break
            amount = gap[incoming]
        else:
            amount = min(gap[incoming], -gap[slot[1]])
        index, outgoing, side = slot
        moved = min(amount, work[index][2] - work[index][1])
        _swap(work, index, outgoing, incoming, moved, side)
        current[incoming] = current.get(incoming, 0) + moved
        current[outgoing] -= moved
    gap = {player: targets.get(player, 0) - current.get(player, 0) for player in players}
    residual = max(abs(value) for value in gap.values()) / 100.0 if gap else 0.0
    return [(p, s, e, tuple(sorted(lineup))) for p, s, e, lineup in _merge(work)], residual


def retarget_rotation(record: dict, quantile_rows: pd.DataFrame, random_state=None, mode: str = "draw") -> dict:
    """A copy of a supported `simulate_rotation` record whose minutes follow the quantile model.

    `quantile_rows` has player_id and q10..q90 for every available player.
    `mode="draw"` samples each player's minutes; `mode="median"` uses q50.
    """
    if record.get("status") != "supported":
        return record
    if mode not in {"draw", "median"}:
        raise ValueError(f"mode must be 'draw' or 'median', got {mode!r}")
    available = sorted(int(player) for player in record["available_player_ids"])
    table = quantile_rows.drop_duplicates("player_id").set_index("player_id")
    missing = [player for player in available if player not in table.index]
    if missing:
        raise ValueError(f"no minutes quantiles for available players {missing}")
    segments = [(int(s["period"]), int(round(s["start_s"] * 100)), int(round(s["end_s"] * 100)), tuple(int(x) for x in s["lineup"])) for s in record["segments"]]
    game_seconds = sum(end - start for _p, start, end, _l in segments) / 100.0
    rng = np.random.default_rng(random_state)
    u = rng.uniform(size=len(available)) if mode == "draw" else np.full(len(available), 0.5)
    drawn = quantile_draw(table.loc[available, list(Q_COLUMNS)].to_numpy(dtype=float), u, cap=game_seconds / 60.0)
    drawn_map = dict(zip(available, (float(value) for value in drawn), strict=True))
    if "starting_five" not in record:
        raise ValueError("rotation record has no starting_five")
    kept = coach_rotation(drawn_map, record["starting_five"])
    targets = team_targets(
        kept, total_seconds=5 * game_seconds, cap_seconds=game_seconds
    )
    edited, residual = retarget_segments(segments, targets)
    validate_schedule(edited, available, int(record.get("n_overtime_periods") or 0))
    seconds = _seconds_cs(edited)
    out = copy.deepcopy(record)
    out["segments"] = [{"period": p, "start_s": s / 100, "end_s": e / 100, "duration_s": (e - s) / 100, "lineup": list(lineup)} for p, s, e, lineup in edited]
    out["lineup_changes"] = lineup_changes(edited)
    out["spells"] = schedule_spells(edited)
    out["minutes"] = {player: seconds.get(player, 0) / 6000 for player in available}
    out["closing_lineup"] = list(edited[-1][3])
    out["minutes_source"] = {
        "model_version": MODEL_VERSION,
        "mode": mode,
        "random_state": random_state,
        "coach_rotation_size": COACH_ROTATION_SIZE,
        "coach_cut": sorted(
            player
            for player, value in kept.items()
            if value == 0.0 and drawn_map[player] > 0.0
        ),
        "target_minutes": {player: targets[player] / 6000 for player in available},
        "template_minutes": dict(record.get("minutes") or {}),
        "max_abs_residual_s": residual,
    }
    return out
