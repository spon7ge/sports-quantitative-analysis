"""Blowout minutes: starters sit late in games decided by 21 or more points."""

import numpy as np
import pandas as pd
from game_simulation_engine.minutes.overtime import period_minutes_from_stints
from game_simulation_engine.minutes.rotations_helper import scale_to_total

BLOWOUT_MARGIN = 21
# In-game trigger: a lead this large in the last six minutes of regulation is
# treated as a blowout for minutes. The final-margin fit still uses BLOWOUT_MARGIN.
BLOWOUT_LEAD = 20
# Close to fit_blowout on 2025-26 built stints (s26): 21% of games, 3.35 minutes.
# Pooled 2020-21 through 2025-26 gives 17.4% and 3.8 minutes; the cut has drifted
# down and the rate up. The 2026-27 holdout so far (367 games): 18%, 4.2 minutes.
BLOWOUT_RATE = 0.20
STARTER_CUT = 3.0


def blowout_shift(
    minutes, starter, blowout, cut=STARTER_CUT, rate=BLOWOUT_RATE, caps=None
):
    """One team's regulation minutes after this game's blowout draw.

    Starters play `cut` fewer minutes in a blowout than in a close game, and
    the bench absorbs the difference evenly. The residual pools already hold
    blowouts, so the shift is centered on `rate`: starters lose
    cut * (1 - rate) in a blowout and gain cut * rate otherwise, which leaves
    their average minutes where the projection put them. The simulator
    passes this matchup's calibrated trigger rate, not the league prior.
    Players without minutes stay out.
    """
    minutes = np.asarray(minutes, dtype=float)
    playing = minutes > 0
    starters = playing & np.asarray(starter, dtype=bool)
    bench = playing & ~starters
    if not starters.any() or not bench.any():
        return minutes.copy()

    delta = -cut * (1 - rate) if blowout else cut * rate
    shifted = minutes.copy()
    shifted[starters] += delta
    shifted[bench] -= delta * starters.sum() / bench.sum()
    shifted = shifted.clip(0, 48)
    ceiling = None
    if caps is not None:
        ceiling = pd.to_numeric(pd.Series(caps), errors="coerce")
        capped = ceiling.fillna(48.0).to_numpy(dtype=float)
        shifted = np.minimum(shifted, capped)
    if np.isclose(shifted.sum(), minutes.sum()) and (
        ceiling is None
        or (shifted <= ceiling.fillna(48.0).to_numpy() + 1e-9).all()
    ):
        return shifted
    scaled = scale_to_total(
        pd.Series(shifted), total=minutes.sum(), cap=48.0, caps=ceiling
    )
    return scaled.to_numpy()


def starter_minutes_by_margin(stints, team_games):
    """Starters' mean regulation minutes and the final margin, per game and team.

    stints: built stints.parquet. Starters are the five on the floor in each
    game's first stint. team_games: built team_game.parquet (gameId, side, pts).
    """
    first = stints.sort_values(["gameId", "start"]).drop_duplicates("gameId")
    fives = []
    for side in ("home", "away"):
        five = first.melt(
            id_vars=["gameId", f"{side}_team_id"],
            value_vars=[f"{side}_{i}_id" for i in range(1, 6)],
            value_name="player_id",
        )
        fives.append(
            five.rename(columns={"gameId": "game_id", f"{side}_team_id": "team_id"})[
                ["game_id", "team_id", "player_id"]
            ]
        )
    starters = pd.concat(fives, ignore_index=True)

    periods = period_minutes_from_stints(stints)
    keys = ["game_id", "team_id", "player_id"]
    regulation = periods[periods["period"] <= 4].groupby(keys)["min"].sum()
    played = starters.join(regulation, on=keys).fillna({"min": 0.0})
    games = played.groupby(["game_id", "team_id"], as_index=False)["min"].mean()

    points = team_games.pivot_table(index="gameId", columns="side", values="pts")
    margin = (points["h"] - points["v"]).abs()
    games["margin"] = games["game_id"].map(margin)
    if games["margin"].isna().any():
        missing = games.loc[games["margin"].isna(), "game_id"].unique()[:5]
        raise ValueError(f"team_games has no final score for {list(missing)}")
    return games.rename(columns={"min": "starter_min"})


def fit_blowout(games, margin=BLOWOUT_MARGIN):
    """Blowout rate and starter-minute cut from starter_minutes_by_margin rows.

    The rate counts games, not team-games. The cut is close-game starter
    minutes minus blowout starter minutes.
    """
    required = {"game_id", "starter_min", "margin"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games missing columns: {sorted(missing)}")
    is_blowout = games["margin"] >= margin
    if is_blowout.all() or not is_blowout.any():
        raise ValueError("fit needs both blowout and close games")

    per_game = is_blowout.groupby(games["game_id"]).first()
    return pd.Series(
        {
            "rate": per_game.mean(),
            "cut": games.loc[~is_blowout, "starter_min"].mean()
            - games.loc[is_blowout, "starter_min"].mean(),
            "n_games": len(per_game),
        }
    )
