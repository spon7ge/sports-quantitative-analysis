"""One sportsbook portfolio sized across every simulated game on a slate."""

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from contract_pricing_engine.contract_pricing import ContractPricingEngine
from market_discrepancy_engine.models import DiscrepancyReport
from src.scrapers.arbitrage import canonical_team
from src.scrapers.snapshot_io import read_snapshot, snapshot_paths

from .portfolio_optimization import (
    PortfolioOptimizationEngine,
    PortfolioOptimizationResult,
)

_QUOTE_COLUMNS = [
    "game",
    "book",
    "selection",
    "fetched_at",
    "market_decimal",
    "expected_value",
]


def tip_times(
    props_root: str | Path, slate_date: str
) -> dict[frozenset[str], pd.Timestamp]:
    """Scheduled UTC tip per matchup from the slate date's Pinnacle team boards.

    Keys are canonical team ids. Every board of the day is read because a game
    leaves the board once it starts; a newer board wins when a tip time moves.
    """
    directory = Path(props_root) / "pinnacle" / "nba"
    tips = {}
    for path in snapshot_paths(directory, f"pinnacle_nba_{slate_date}_??????_team"):
        for game in read_snapshot(path).get("games") or []:
            teams = frozenset(
                canonical_team(team, "nba") for team in game.get("participants") or []
            )
            if len(teams) == 2 and None not in teams and game.get("start_time"):
                tips[teams] = pd.Timestamp(game["start_time"])
    return tips


def best_quotes(
    reports: Mapping[str, DiscrepancyReport],
    books: Iterable[str],
    max_candidates: int | None = None,
) -> pd.DataFrame:
    """Positive-EV quotes from each game's report, best book per game and selection.

    A selection such as the home moneyline is a different bet in each game, so
    games never compete for it. Ties on EV go to the newest quote, then book.
    The highest-EV ``max_candidates`` quotes across the slate are kept.
    """
    allowed = {book.casefold() for book in books}
    if not allowed:
        raise ValueError("books must name at least one sportsbook")
    frames = [
        report.individual_mispricing.assign(game=game)
        for game, report in reports.items()
    ]
    quotes = pd.concat([pd.DataFrame(columns=_QUOTE_COLUMNS), *frames])
    extra = [column for column in quotes.columns if column not in _QUOTE_COLUMNS]
    quotes = quotes[[*_QUOTE_COLUMNS, *extra]]
    eligible = quotes["book"].astype(str).str.casefold().isin(allowed) & pd.to_numeric(
        quotes["expected_value"]
    ).gt(0)
    picked = (
        quotes.loc[eligible]
        .sort_values(
            ["expected_value", "fetched_at", "book"], ascending=[False, False, True]
        )
        .drop_duplicates(["game", "selection"])
    )
    if max_candidates is not None:
        picked = picked.head(max_candidates)
    return picked.reset_index(drop=True)


def net_returns(
    candidates: pd.DataFrame, pricers: Mapping[str, ContractPricingEngine]
) -> pd.DataFrame:
    """Profit per unit staked in each simulation, one column per candidate.

    Each column settles on its own game's draws, and row k pairs draw k of
    every game. That joint sample treats games as independent only when each
    game was simulated with its own seed. Pushes and voids refund the stake.
    """
    columns = {}
    for row in candidates.itertuples():
        states = pricers[row.game].settlement_draws(**vars(row.selection))
        columns[row.Index] = np.where(
            states == 1, row.market_decimal - 1, np.where(states == -1, -1.0, 0.0)
        )
    if len({len(values) for values in columns.values()}) > 1:
        raise ValueError("every game needs the same number of simulations")
    return pd.DataFrame(columns, columns=candidates.index)


def size_slate(
    candidates: pd.DataFrame,
    returns: pd.DataFrame,
    engine: PortfolioOptimizationEngine,
    *,
    bankroll: float,
    risk_aversion: float,
    max_total_fraction: float,
    max_position_fraction: float,
    max_player_fraction: float,
    max_game_fraction: float,
) -> tuple[pd.DataFrame, PortfolioOptimizationResult]:
    """Stakes for the slate's candidates from their joint simulated returns.

    Player and game limits are bankroll fractions summed over every bet on
    that player or game. Returns the staked candidates, largest first, with
    expected_return_per_unit, weight and stake, plus the engine's result.
    """
    if not returns.columns.equals(candidates.index):
        raise ValueError("returns must have one column per candidate, in order")
    if len(returns) < 2:
        raise ValueError("returns need at least two simulations for a covariance")
    player_ids = candidates["selection"].map(lambda selection: selection.player_id)
    factors = {
        f"player:{int(pid)}": player_ids.eq(pid).astype(float)
        for pid in sorted(player_ids.dropna().unique())
    }
    factors |= {
        f"game:{game}": candidates["game"].eq(game).astype(float)
        for game in sorted(candidates["game"].unique())
    }
    limits = {
        name: (
            None,
            max_player_fraction if name.startswith("player:") else max_game_fraction,
        )
        for name in factors
    }
    expected = returns.mean()
    result = engine.optimize(
        expected_returns=expected,
        covariance=returns.cov(),
        bankroll=bankroll,
        risk_aversion=risk_aversion,
        max_total_fraction=max_total_fraction,
        max_position_fraction=max_position_fraction,
        factor_exposures=pd.DataFrame(factors, index=candidates.index),
        factor_limits=limits,
    )
    positions = (
        candidates.assign(
            expected_return_per_unit=expected,
            weight=result.weights,
            stake=result.positions,
        )
        .loc[lambda staked: staked["weight"].gt(1e-8)]
        .sort_values("stake", ascending=False)
    )
    return positions, result
