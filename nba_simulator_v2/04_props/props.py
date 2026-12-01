"""Turn joint simulated player-stat draws into prop probabilities.

Draws are an input. This module does not simulate, does not import Stage 3,
does not read a sportsbook, and does not place a bet. A lean is a paper flag.

The Monte Carlo standard error is the binomial standard error of the over
indicator, ``sqrt(p_over * (1 - p_over) / n)``. It treats every non-over
(push or under) as a single failure. That ignores the multinomial covariance
among over, push, and under. That binomial SE is the declared default.

``mc_se`` is a required keyword of ``price_prop``. A required keyword-only
argument cannot follow arguments that have defaults, so it is listed before
the optional prices.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from config import devig_method as CONFIG_DEVIG_METHOD
from config import edge_threshold as CONFIG_EDGE_THRESHOLD
from config import k as CONFIG_K

_ODDS_TYPE_ERROR = "American odds must be a number with absolute value at least 100"

BASE_STATS = (
    "PTS",
    "FGM",
    "FGA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
    "MIN",
)

# Combo names are derived from the same draw row. They are never resampled.
COMBO_STATS = {
    "PRA": ("PTS", "REB", "AST"),
    "P+R": ("PTS", "REB"),
    "P+A": ("PTS", "AST"),
    "R+A": ("REB", "AST"),
}

DRAW_COLUMNS = ("game_id", "draw_id", "player_id", "team_id", *BASE_STATS)

QUOTE_COLUMNS = (
    "game_id",
    "player_id",
    "stat",
    "line",
    "over_american",
    "under_american",
    "book",
    "snapshot_ts",
)

OUTPUT_COLUMNS = (
    *QUOTE_COLUMNS,
    "p_over",
    "p_push",
    "p_under",
    "mc_se",
    "break_even_over",
    "p_implied_over",
    "p_implied_under",
    "one_sided",
    "edge_over",
    "edge_under",
    "lean_over",
    "lean_under",
    "seed",
    "n_draws",
)


def prop_probabilities(draws, player_id, stat, line, *, seed=None) -> dict:
    """Over, push, and under rates for one player and one line.

    ``P(over) = mean(stat > line)``, ``P(push) = mean(stat == line)``, and
    ``P(under) = mean(stat < line)``. Push mass is nonzero only when ``line``
    is a whole number, including ``10.0``. A half-point line such as ``10.5``
    has ``p_push == 0``. An exact tie on a half-point line raises, because
    those three rates would otherwise stop summing to 1.

    ``seed`` is recorded and is not used to redraw. It stays ``None`` unless
    a wrapper passes one through. ``n < 2`` raises: a binomial SE needs a
    sample variance.
    """
    _require_draws(draws)
    recorded_seed = _as_seed(seed)
    numeric_line = _as_line(line)
    player = draws.loc[draws["player_id"] == player_id]
    if player.empty:
        raise ValueError(f"player_id {player_id} is not in the draws")
    values = _stat_values(player, stat)
    n_draws = int(values.shape[0])
    if n_draws < 2:
        raise ValueError(
            f"n_draws must be at least 2 to compute a Monte Carlo SE, got {n_draws}"
        )

    n_over = int(np.count_nonzero(values > numeric_line))
    n_under = int(np.count_nonzero(values < numeric_line))
    n_equal = int(np.count_nonzero(values == numeric_line))
    if _is_whole_number(numeric_line):
        n_push = n_equal
    else:
        if n_equal:
            raise ValueError(
                "a half-point line cannot push, "
                "but at least one draw landed on the line"
            )
        n_push = 0
    if n_over + n_push + n_under != n_draws:
        raise ValueError("over, push, and under do not partition the draws")

    p_over = n_over / n_draws
    p_push = n_push / n_draws
    p_under = n_under / n_draws
    total = p_over + p_push + p_under
    if abs(total - 1.0) > 1e-12:
        raise AssertionError("prop probabilities must sum to 1")

    return {
        "p_over": p_over,
        "p_push": p_push,
        "p_under": p_under,
        "mc_se": _binomial_se(p_over, n_draws),
        "n_draws": n_draws,
        "seed": recorded_seed,
    }


def break_even_over(p_over, p_push) -> float:
    """``P(over) / (1 - P(push))``. Raises when ``p_push`` is 1."""
    over = _as_probability(p_over, "p_over")
    push = _as_probability(p_push, "p_push")
    if over + push > 1.0 + 1e-12:
        raise ValueError("p_over + p_push cannot exceed 1")
    return _conditional_rate(over, push)


def price_prop(
    p_model_over,
    p_model_push,
    *,
    mc_se,
    over_american=None,
    under_american=None,
    edge_threshold=CONFIG_EDGE_THRESHOLD,
    k=CONFIG_K,
) -> dict:
    """Compare model probabilities with quoted American prices.

    Both sides present: proportional de-vig, ``p_i = raw_i / (raw_over + raw_under)``.
    One side present: that side's raw implied probability, with no invented
    other price and no de-vig. Neither side: implied probabilities are
    ``None`` and both leans are false.

    Over edge is ``break_even_over(p_model_over, p_model_push) - p_implied_over``
    when the over is quoted. Under edge uses the same ratio for the under
    probability. ``lean_over`` is true only when the over edge clears
    ``max(edge_threshold, k * mc_se)``.
    The same strict gate applies to the under. A lean does not place a bet.
    """
    over = _as_probability(p_model_over, "p_model_over")
    push = _as_probability(p_model_push, "p_model_push")
    if over + push > 1.0 + 1e-12:
        raise ValueError("p_model_over + p_model_push cannot exceed 1")
    under = 1.0 - over - push
    if under < 0.0:
        under = 0.0

    se = _as_nonnegative(mc_se, "mc_se")
    threshold = _as_nonnegative(edge_threshold, "edge_threshold")
    gate_k = _as_nonnegative(k, "k")

    has_over = not _is_missing_price(over_american)
    has_under = not _is_missing_price(under_american)
    p_implied_over = None
    p_implied_under = None
    method = None
    one_sided = False

    if has_over and has_under:
        if CONFIG_DEVIG_METHOD != "proportional":
            raise ValueError(
                f"devig_method must be 'proportional', got {CONFIG_DEVIG_METHOD!r}"
            )
        raw_over = _raw_implied(over_american)
        raw_under = _raw_implied(under_american)
        p_implied_over, p_implied_under = _proportional(raw_over, raw_under)
        method = "proportional"
    elif has_over or has_under:
        one_sided = True
        if has_over:
            p_implied_over = _raw_implied(over_american)
        if has_under:
            p_implied_under = _raw_implied(under_american)

    edge_over = _side_edge(over, push, p_implied_over)
    edge_under = _side_edge(under, push, p_implied_under)
    return {
        "devig_method": method,
        "p_implied_over": p_implied_over,
        "p_implied_under": p_implied_under,
        "one_sided": one_sided,
        "edge_over": edge_over,
        "edge_under": edge_under,
        "lean_over": _lean(edge_over, threshold, gate_k, se),
        "lean_under": _lean(edge_under, threshold, gate_k, se),
    }


def evaluate_props(
    draws,
    quotes: pd.DataFrame,
    *,
    seed: int,
    edge_threshold: float = CONFIG_EDGE_THRESHOLD,
    k: float = CONFIG_K,
) -> pd.DataFrame:
    """One row per quote. Draws are filtered to that quote's ``game_id``.

    Rows inside a game stay aligned on ``draw_id``. ``seed`` is passed through
    and does not redraw. ``over_american`` and ``under_american`` may be null.
    """
    _require_draws(draws)
    _require_quotes(quotes)
    recorded_seed = _as_seed(seed)
    if recorded_seed is None:
        raise ValueError("seed must be an int")
    if quotes.empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

    rows = []
    for record in quotes.itertuples(index=False):
        game_draws = draws.loc[draws["game_id"] == record.game_id]
        if game_draws.empty:
            raise ValueError(f"no draws for game_id {record.game_id}")
        probabilities = prop_probabilities(
            game_draws,
            record.player_id,
            record.stat,
            record.line,
            seed=recorded_seed,
        )
        priced = price_prop(
            probabilities["p_over"],
            probabilities["p_push"],
            mc_se=probabilities["mc_se"],
            over_american=record.over_american,
            under_american=record.under_american,
            edge_threshold=edge_threshold,
            k=k,
        )
        rows.append(
            {
                "game_id": record.game_id,
                "player_id": record.player_id,
                "stat": record.stat,
                "line": record.line,
                "over_american": record.over_american,
                "under_american": record.under_american,
                "book": record.book,
                "snapshot_ts": record.snapshot_ts,
                "p_over": probabilities["p_over"],
                "p_push": probabilities["p_push"],
                "p_under": probabilities["p_under"],
                "mc_se": probabilities["mc_se"],
                "break_even_over": break_even_over(
                    probabilities["p_over"], probabilities["p_push"]
                ),
                "p_implied_over": priced["p_implied_over"],
                "p_implied_under": priced["p_implied_under"],
                "one_sided": priced["one_sided"],
                "edge_over": priced["edge_over"],
                "edge_under": priced["edge_under"],
                "lean_over": priced["lean_over"],
                "lean_under": priced["lean_under"],
                "seed": recorded_seed,
                "n_draws": probabilities["n_draws"],
            }
        )
    return pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))


def joint_correlation(draws, left: tuple[int, str], right: tuple[int, str]) -> float:
    """Pearson correlation of two ``(player_id, stat)`` series across draws.

    Series are aligned on ``(game_id, draw_id)`` so a shared ``draw_id`` stays
    one game. Combo stat names are computed from those same rows. Independent
    resampling would break this pairing.
    """
    _require_draws(draws)
    if len(left) != 2 or len(right) != 2:
        raise ValueError("left and right must be (player_id, stat) pairs")
    left_series = _indexed_stat(draws, left[0], left[1])
    right_series = _indexed_stat(draws, right[0], right[1])
    aligned = pd.concat(
        [left_series.rename("left"), right_series.rename("right")],
        axis=1,
        join="inner",
    )
    if len(aligned) < 2:
        raise ValueError("correlation needs at least two aligned draws")
    return _pearson(aligned["left"].to_numpy(), aligned["right"].to_numpy())


def mc_se_ratio(p, n, n_big) -> float:
    """``SE(p, n) / SE(p, n_big)`` from the binomial formula.

    SE at ``4n`` is half the SE at ``n``, because the SE scales with
    ``1/sqrt(n)``. This is the formula, not a resample.
    """
    se_n = _binomial_se(p, n)
    se_big = _binomial_se(p, n_big)
    if se_n == 0.0 or se_big == 0.0:
        raise ValueError("SE ratio is undefined when the binomial SE is 0")
    return se_n / se_big


def _require_draws(draws) -> None:
    if not isinstance(draws, pd.DataFrame):
        raise TypeError("draws must be a DataFrame")
    missing = [column for column in DRAW_COLUMNS if column not in draws.columns]
    if missing:
        raise ValueError(f"draws are missing columns: {missing}")
    if draws.duplicated(["game_id", "draw_id", "player_id"]).any():
        raise ValueError(
            "draws must contain one row per game_id, draw_id, and player_id"
        )


def _require_quotes(quotes) -> None:
    if not isinstance(quotes, pd.DataFrame):
        raise TypeError("quotes must be a DataFrame")
    missing = [column for column in QUOTE_COLUMNS if column not in quotes.columns]
    if missing:
        raise ValueError(f"quotes are missing columns: {missing}")


def _stat_values(frame: pd.DataFrame, stat: str) -> np.ndarray:
    if not isinstance(stat, str):
        raise ValueError(f"unknown stat {stat!r}")
    if stat in COMBO_STATS:
        columns = COMBO_STATS[stat]
        data = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
        if data.isna().any().any():
            raise ValueError(f"stat {stat} has missing values")
        return data.sum(axis=1).to_numpy(dtype=float)
    if stat not in BASE_STATS:
        raise ValueError(f"unknown stat {stat!r}")
    data = pd.to_numeric(frame[stat], errors="coerce")
    if data.isna().any():
        raise ValueError(f"stat {stat} has missing values")
    return data.to_numpy(dtype=float)


def _indexed_stat(draws: pd.DataFrame, player_id, stat: str) -> pd.Series:
    player = draws.loc[draws["player_id"] == player_id]
    if player.empty:
        raise ValueError(f"player_id {player_id} is not in the draws")
    values = _stat_values(player, stat)
    index = pd.MultiIndex.from_frame(player[["game_id", "draw_id"]])
    return pd.Series(values, index=index, dtype=float)


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    sum_xx = float(np.dot(x, x))
    sum_yy = float(np.dot(y, y))
    denominator = math.sqrt(sum_xx * sum_yy)
    if denominator == 0.0 or not math.isfinite(denominator):
        raise ValueError("correlation is undefined when either series is constant")
    value = float(np.dot(x, y) / denominator)
    if not math.isfinite(value):
        raise ValueError("correlation is undefined")
    return value


def _binomial_se(p, n) -> float:
    """Binomial SE ``sqrt(p * (1 - p) / n)`` of one rate.

    For an over rate this ignores multinomial covariance with push and under.
    """
    probability = _as_probability(p, "p")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be an integer")
    count = int(n)
    if count < 1:
        raise ValueError("n must be positive")
    return math.sqrt(probability * (1.0 - probability) / count)


def _conditional_rate(p_side: float, p_push: float) -> float:
    if p_push == 1.0:
        raise ValueError("break-even over is undefined when p_push is 1")
    return p_side / (1.0 - p_push)


def _side_edge(p_side: float, p_push: float, p_implied) -> float | None:
    if p_implied is None:
        return None
    return _conditional_rate(p_side, p_push) - p_implied


def _lean(edge, edge_threshold: float, k: float, mc_se: float) -> bool:
    if edge is None:
        return False
    return bool(edge > max(edge_threshold, k * mc_se))


def _proportional(raw_over: float, raw_under: float) -> tuple[float, float]:
    total = raw_over + raw_under
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("raw implied probabilities must be positive")
    return raw_over / total, raw_under / total


def _raw_implied(odds) -> float:
    number = _as_american(odds)
    if number < 0:
        decimal = 1.0 + 100.0 / abs(number)
    else:
        decimal = 1.0 + number / 100.0
    return 1.0 / decimal


def _as_american(odds) -> float:
    message = "American odds must be finite and have absolute value at least 100"
    if isinstance(odds, bool):
        raise ValueError(message)
    try:
        number = float(odds)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number) or number == 0.0 or abs(number) < 100:
        raise ValueError(message)
    return number


def _is_missing_price(value) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, list, tuple, dict, set)):
        raise ValueError(_ODDS_TYPE_ERROR)
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(_ODDS_TYPE_ERROR) from exc
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    raise ValueError(_ODDS_TYPE_ERROR)


def _as_line(line) -> float:
    if isinstance(line, bool) or line is None:
        raise ValueError("line must be a finite number")
    try:
        value = float(line)
    except (TypeError, ValueError) as exc:
        raise ValueError("line must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError("line must be a finite number")
    return value


def _is_whole_number(line: float) -> bool:
    return float(line).is_integer()


def _as_seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an int or None")
    return int(seed)


def _as_probability(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a probability in [0, 1]")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a probability in [0, 1]") from exc
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must be a probability in [0, 1]")
    return number


def _as_nonnegative(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number
