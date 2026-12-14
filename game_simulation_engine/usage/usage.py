import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from game_simulation_engine.data.loaders import load_playerlogs

LEAGUE_USAGE = 0.20
LINEUP = [f"player_{i}" for i in range(1, 6)]

_BOX_COLUMNS = ["game_id", "game_date", "team_id", "player_id", "player_name", "min", "fga", "fta", "tov"]


def _name_key(name):
    """'Luka Dončić' and 'Luka Doncic', 'P.J. Washington' and 'PJ Washington' map to the same key."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", ascii_name.lower())


def pbp_plays(pbp, box):
    """
    plays and on_court_plays per (game_id, player_id) counted from play-by-play.
    A play is an FGA, a shooting-foul FT trip (and-ones and technicals excluded) or a turnover.
    player_1..player_5 must be the lineup of the team in teamId.

    things I can add later:
    - with/without usage
    - garbage time usage
    """
    pbp = pbp[pbp["gameId"].isin(box["game_id"])]
    if pbp.empty:
        raise ValueError("no play-by-play gameId matches box game_id; check both use the same id format")

    sub = pbp["subType"].fillna("")
    ft_trip = (
        (pbp["actionType"] == "Free Throw")
        & sub.str.contains(r"1 of [23]")
        & ~sub.str.contains("Technical|Flagrant|Clear Path", case=False)
    )
    plays = pbp[(pbp["isFieldGoal"] == 1) | ft_trip | (pbp["actionType"] == "Turnover")]

    used = plays.groupby(["gameId", "personId"]).size().rename("plays").reset_index()
    used = used.rename(columns={"gameId": "game_id", "personId": "player_id"})

    on_court = plays.melt(id_vars="gameId", value_vars=LINEUP, value_name="name").dropna(subset=["name"])
    on_court["key"] = on_court["name"].map(_name_key)
    on_court = on_court.groupby(["gameId", "key"]).agg(name=("name", "first"), on_court_plays=("name", "size"))

    ids = box[["game_id", "player_id"]].assign(key=box["player_name"].map(_name_key))
    on_court = on_court.reset_index().merge(ids, left_on=["gameId", "key"], right_on=["game_id", "key"], how="left")
    missing = on_court["player_id"].isna()
    if missing.any():
        warnings.warn(f"{missing.sum()} lineup names not in box scores, e.g. {list(on_court.loc[missing, 'name'].unique()[:5])}")

    on_court = on_court.loc[~missing, ["game_id", "player_id", "on_court_plays"]]
    return on_court.merge(used, on=["game_id", "player_id"], how="left").fillna({"plays": 0})


class Usage:
    """Recency-weighted usage rate: share of team plays (FGA + 0.44*FTA + TOV) a player uses on the floor."""

    def __init__(self, box, pbp=None, half_life=10, prior_minutes=50):
        """
        box: one row per player per game from load_playerlogs, with
             game_id, game_date, team_id, player_id, player_name, min, fga, fta, tov.
        pbp: optional play-by-play with lineup columns; when given, plays and on-court plays are
             counted exactly instead of estimated from the box score
        half_life: games until a game's weight halves
        prior_minutes: minutes of league-average usage blended in, so low-minute players aren't extreme
        """
        self.half_life = half_life
        self.prior_minutes = prior_minutes

        box = box[box["min"] > 0].copy()
        box["game_date"] = pd.to_datetime(box["game_date"])
        if pbp is None:
            box["plays"] = box["fga"] + 0.44 * box["fta"] + box["tov"]
            team = box.groupby(["game_id", "team_id"])[["plays", "min"]].transform("sum")
            box["on_court_plays"] = team["plays"] * box["min"] / (team["min"] / 5)
        else:
            box = box.merge(pbp_plays(pbp, box), on=["game_id", "player_id"])
        self.box = box.sort_values("game_date")

    @classmethod
    def from_logs(cls, season=None, **kwargs):
        """Build from load_playerlogs. Pass season='2026-27' to keep one season, pbp=... to count from play-by-play."""
        logs = load_playerlogs()
        if season is not None:
            logs = logs[logs["season_year"].eq(season)]
            if logs.empty:
                raise ValueError(f"no player gamelogs for {season}")
        return cls(logs.loc[:, _BOX_COLUMNS], **kwargs)

    def player_usage(self, before=None):
        """Usage rate per player_id, using only games before `before` if given."""
        box = self.box if before is None else self.box[self.box["game_date"] < pd.Timestamp(before)]
        age = box.groupby("player_id").cumcount(ascending=False)  # 0 = player's most recent game
        w = 0.5 ** (age / self.half_life)

        totals = box.assign(p=box["plays"] * w, o=box["on_court_plays"] * w).groupby("player_id")
        totals = totals.agg(p=("p", "sum"), o=("o", "sum"), minutes=("min", "sum"))
        usg = totals["p"] / totals["o"]
        return (usg * totals["minutes"] + LEAGUE_USAGE * self.prior_minutes) / (totals["minutes"] + self.prior_minutes)

    def rotation_rates(self, player_ids, before=None):
        """Usage rate for each of player_ids, in order. Does not depend on minutes."""
        return (
            self.player_usage(before)
            .reindex(player_ids)
            .fillna(LEAGUE_USAGE)
            .to_numpy()
        )

    @staticmethod
    def weight(usg, minutes):
        """Cumulative play shares for rotation_rates and minutes in the same order."""
        cum = np.cumsum(usg * minutes)
        return (cum / cum[-1]).tolist()

    def rotation_usage(self, minutes, before=None):
        """
        Usage rescaled so the rotation uses every team play.
        minutes: Series of projected minutes indexed by player_id for one team (sums to 240).
        """
        usg = self.player_usage(before).reindex(minutes.index).fillna(LEAGUE_USAGE)
        return usg * 48 / (usg * minutes).sum()

    def play_shares(self, minutes, before=None):
        """Probability each player uses a given team play (sums to 1). Use when the sim doesn't track lineups."""
        return self.rotation_usage(minutes, before) * minutes / 48


