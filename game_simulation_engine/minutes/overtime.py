"""Overtime minutes: who plays the extra five-minute periods."""

import numpy as np
import pandas as pd

OT_MINUTES = 5
# Fit by fit_overtime_power on 2021-22 through 2025-26 play-by-play (698 overtime
# team-periods; 2025-26 from data/PlayByPlay/built/s26/stints.parquet). Error
# flattens past 10, so the choice among large powers barely matters. On the
# 2026-27 holdout (built/s27) the error was 1.81 minutes per slot, against 3.14
# for power 1, which is a flat scale-up of regulation minutes.
OT_SHARE_POWER = 20


def overtime_period_minutes(regulation, power=OT_SHARE_POWER):
    """Minutes each player plays in one overtime period, in `regulation` order.

    Shares follow regulation minutes raised to `power`, so a large power hands
    the period to the five heaviest-minute players. No player passes the length
    of the period, and players without regulation minutes stay off the floor.
    """
    regulation = np.asarray(regulation, dtype=float)
    weights = np.where(regulation > 0, regulation / max(regulation.max(), 1.0), 0.0)
    weights = weights**power
    free = weights > 0
    if free.sum() < 5:
        raise ValueError("an overtime period needs five players with minutes")

    total = 5.0 * OT_MINUTES
    minutes = np.zeros_like(regulation)
    while True:
        remaining = total - minutes[~free].sum()
        minutes[free] = remaining * weights[free] / weights[free].sum()
        over = free & (minutes > OT_MINUTES)
        if not over.any():
            return minutes
        minutes[over] = OT_MINUTES
        free &= ~over


def period_minutes_from_stints(stints):
    """Minutes per game, team, player and period from built stints.parquet.

    Each stint row names both fives by id and lasts ``seconds``.
    """
    frames = []
    for side in ("home", "away"):
        slots = [f"{side}_{i}_id" for i in range(1, 6)]
        frame = stints.melt(
            id_vars=["gameId", f"{side}_team_id", "period", "seconds"],
            value_vars=slots,
            value_name="player_id",
        )
        frames.append(
            frame.rename(columns={"gameId": "game_id", f"{side}_team_id": "team_id"})
        )
    rows = pd.concat(frames, ignore_index=True)
    rows["min"] = rows["seconds"] / 60
    keys = ["game_id", "team_id", "player_id", "period"]
    return rows.groupby(keys, as_index=False)["min"].sum()


def fit_overtime_power(periods, powers=(1, 2, 3, 4, 6, 8, 10, 15, 20)):
    """Choose the power whose overtime split best matches real games.

    periods: one row per game, team, player and period with minutes played,
    such as period_minutes_from_stints(built stints.parquet).
    Returns the best power and the mean absolute error per lineup slot for
    every power tried.
    """
    required = {"game_id", "team_id", "player_id", "period", "min"}
    missing = required - set(periods.columns)
    if missing:
        raise ValueError(f"periods missing columns: {sorted(missing)}")

    keys = ["game_id", "team_id"]
    regulation = (
        periods[periods["period"] <= 4].groupby([*keys, "player_id"])["min"].sum()
    )
    overtime = periods[periods["period"] > 4]
    if overtime.empty:
        raise ValueError("periods has no overtime rows to fit")

    cases = []
    for (game, team, _), period in overtime.groupby([*keys, "period"]):
        played = regulation.loc[(game, team)]
        actual = (
            period.groupby("player_id")["min"]
            .sum()
            .reindex(played.index, fill_value=0.0)
        )
        cases.append((played.to_numpy(), actual.to_numpy()))

    errors = pd.Series(
        {
            power: np.mean(
                [
                    np.abs(overtime_period_minutes(played, power) - actual).sum() / 5
                    for played, actual in cases
                ]
            )
            for power in powers
        },
        name="mae_per_slot",
    )
    errors.index.name = "power"
    return errors.idxmin(), errors
