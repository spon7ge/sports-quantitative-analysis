"""Price a simulated counting stat against a two-way line, then build a card.

The expected profit uses the offered American payout, so the vig stays in the
number. A pick survives the simulation's sampling variance when the lower 95%
bound of that profit is still positive. The card takes at most one pick from
each game and each player, and it records whether the other picks' expected
profit covers a total loss of any one of them.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

Z_95 = 1.96
_SIDES = frozenset({"over", "under"})
_GENERATION = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})


def is_upcoming(start, clock) -> bool:
    """True when the tip is strictly later than the clock.

    The same instant written in another offset is not upcoming. A timestamp
    with no zone is read as UTC, matching the slate clock.
    """
    return _instant(start) > _instant(clock)


def _instant(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(f"tip time is missing: {value!r}")
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp


def strip_generation(normalized_name: str) -> str:
    """Drop a trailing Jr/Sr/II/III/IV/V from an already normalized name.

    Rotowire often omits the suffix the box score keeps. The caller still has
    to reject the result when two players on the team share that stem.
    """
    parts = str(normalized_name).split()
    while parts and parts[-1] in _GENERATION:
        parts.pop()
    if not parts:
        raise ValueError(f"name has no letters once the suffix is removed: {normalized_name!r}")
    return " ".join(parts)


def american_decimal(price: float) -> float:
    price = float(price)
    if price == 0 or not math.isfinite(price):
        raise ValueError(f"american price must be a nonzero number, got {price}")
    if price < 0:
        return 1.0 + 100.0 / abs(price)
    return 1.0 + price / 100.0


def raw_implied(price: float) -> float:
    price = float(price)
    if price < 0:
        return abs(price) / (abs(price) + 100.0)
    return 100.0 / (price + 100.0)


def _side(side: str) -> str:
    label = str(side).lower()
    if label not in _SIDES:
        raise ValueError(f"side must be over or under, got {side}")
    return label


def quote_side(values, line: float, american: float, side: str) -> dict:
    """Expected profit of staking $1, and whether a short sample could explain it.

    A push returns the stake. ``ev_lower_95`` is the normal lower bound on the
    mean payoff. The pick survives when that bound is still above zero.
    """
    label = _side(side)
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or len(sample) == 0:
        raise ValueError("values must be a non-empty one-dimensional sample")
    decimal = american_decimal(american)
    profit = decimal - 1.0
    if label == "over":
        win = sample > line
        lose = sample < line
    else:
        win = sample < line
        lose = sample > line
    payoff = np.where(win, profit, np.where(lose, -1.0, 0.0))
    n = int(len(payoff))
    mean = float(payoff.mean())
    scale = float(payoff.std(ddof=1)) if n > 1 else 0.0
    lower = mean - Z_95 * scale / math.sqrt(n)
    successes = int(win.sum())
    return {
        "p_side": float(win.mean()),
        "p_push": float((~win & ~lose).mean()),
        "p_lose": float(lose.mean()),
        "decimal": decimal,
        "ev_per_dollar": mean,
        "ev_lower_95": lower,
        "successes": successes,
        "n_draws": n,
        "survives_sampling": bool(lower > 0 and successes > 0),
    }


def _devig(over_price: float, under_price: float) -> tuple[float, float]:
    over = raw_implied(over_price)
    under = raw_implied(under_price)
    total = over + under
    return over / total, under / total


def price_main_lines(offers: pd.DataFrame, samples: dict) -> pd.DataFrame:
    """Price both sides of the line closest to a 50/50 vig-free split.

    ``offers`` has book, game, player_id, stat, line, side, and american.
    ``samples`` maps (game, player_id, stat) to the simulated counting stat.
    A line with only one side is left off, because the vig cannot be split.
    """
    required = {"book", "game", "player_id", "stat", "line", "side", "american"}
    missing = required - set(offers.columns)
    if missing:
        raise ValueError(f"offers are missing columns: {sorted(missing)}")
    rows = []
    grouped = offers.groupby(["book", "game", "player_id", "stat", "line"], sort=False)
    chosen: dict[tuple, tuple] = {}
    for key, group in grouped:
        sides = {str(row.side).lower(): float(row.american) for row in group.itertuples(index=False)}
        if set(sides) != _SIDES:
            continue
        fair_over, fair_under = _devig(sides["over"], sides["under"])
        balance = abs(fair_over - 0.5)
        identity = key[:4]
        current = chosen.get(identity)
        if current is None or balance < current[0]:
            chosen[identity] = (balance, key, sides, fair_over, fair_under)
    for _balance, key, sides, fair_over, fair_under in chosen.values():
        book, game, player_id, stat, line = key
        sample = samples.get((game, int(player_id), stat))
        if sample is None:
            continue
        fair = {"over": fair_over, "under": fair_under}
        for side, american in sides.items():
            quote = quote_side(sample, float(line), american, side)
            rows.append(
                {
                    "book": book,
                    "game": game,
                    "player_id": int(player_id),
                    "stat": stat,
                    "line": float(line),
                    "side": side,
                    "american": american,
                    "fair_probability": fair[side],
                    **quote,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["book", "game", "player_id", "stat", "line", "side", "american", "fair_probability", "ev_per_dollar", "ev_lower_95", "survives_sampling"])
    return pd.DataFrame(rows)


def covers_one_loss(expected_profit: np.ndarray) -> bool:
    """True when every other unit stake's expected profit covers one total loss."""
    values = np.asarray(expected_profit, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        return False
    return float(values.sum() - values.max()) >= 1.0


def diversify(quotes: pd.DataFrame, *, max_picks: int = 8) -> tuple[pd.DataFrame, bool]:
    """Highest surviving picks with one player and one game each.

    Picks are added, best expected profit first, until the card covers one
    total loss or ``max_picks`` is reached. The boolean is that cover.
    """
    if not isinstance(max_picks, int) or isinstance(max_picks, bool) or max_picks < 1:
        raise ValueError("max_picks must be a positive integer")
    required = {"game", "player_id", "ev_per_dollar", "survives_sampling"}
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"quotes are missing columns: {sorted(missing)}")
    eligible = quotes[quotes["survives_sampling"].astype(bool)].copy()
    if eligible.empty:
        return eligible, False
    eligible = eligible.sort_values(
        ["ev_per_dollar", "game", "player_id"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    chosen_index = []
    games: set = set()
    players: set = set()
    for index, row in eligible.iterrows():
        if len(chosen_index) >= max_picks:
            break
        game = row["game"]
        player = int(row["player_id"])
        if game in games or player in players:
            continue
        chosen_index.append(index)
        games.add(game)
        players.add(player)
        if covers_one_loss(eligible.loc[chosen_index, "ev_per_dollar"].to_numpy(dtype=float)):
            break
    card = eligible.loc[chosen_index].reset_index(drop=True)
    return card, covers_one_loss(card["ev_per_dollar"].to_numpy(dtype=float))
