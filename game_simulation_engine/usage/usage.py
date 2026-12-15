import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.data.loaders_helpers import built_season_file

LEAGUE_USAGE = 0.20
LINEUP = [f"player_{i}" for i in range(1, 6)]

_BOX_COLUMNS = ["game_id", "game_date", "team_id", "player_id", "player_name", "min", "fga", "fta", "tov"]
_PLAYER_GAME_COLUMNS = [
    "gameId",
    "player_id",
    "fga",
    "fta",
    "tov",
    "on_fga",
    "on_fta",
    "on_tov",
    "has_pbp",
    "lineup_suspect",
]


def _name_key(name):
    """'Luka Dončić' and 'Luka Doncic', 'P.J. Washington' and 'PJ Washington' map to the same key."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", ascii_name.lower())


def load_built_usage(season):
    """Plays and on-court plays from built player_game.parquet, or None when that file is absent.

    Official field goals, free throws, and turnovers are the plays. on_fga, on_fta,
    and on_tov are the same events while the player was on the floor. Games with no
    play-by-play, or a lineup that disagrees with the box score by more than half
    a minute, are left out.
    """
    path = built_season_file(season, "player_game.parquet")
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, columns=_PLAYER_GAME_COLUMNS)
    missing = [column for column in _PLAYER_GAME_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing {', '.join(missing)}")
    usable = frame["has_pbp"].fillna(False) & ~frame["lineup_suspect"].fillna(False)
    skipped = sorted(set(frame.loc[~usable, "gameId"].astype(str)))
    if skipped:
        warnings.warn(
            f"{len(skipped)} games have no usable play-by-play lineup, e.g. {skipped[:5]}"
        )
    frame = frame.loc[usable].copy()
    counts = pd.DataFrame(
        {
            "game_id": frame["gameId"].astype(str),
            "player_id": pd.to_numeric(frame["player_id"], errors="coerce"),
            "plays": frame["fga"] + 0.44 * frame["fta"] + frame["tov"],
            "on_court_plays": frame["on_fga"] + 0.44 * frame["on_fta"] + frame["on_tov"],
        }
    )
    counted = counts["on_court_plays"].gt(0) & counts["player_id"].notna()
    if (~counted).any():
        warnings.warn(
            f"{(~counted).sum()} player-games have no on-court plays in {path.name}"
        )
    counts = counts.loc[counted]
    counts["player_id"] = counts["player_id"].astype(int)
    return counts.groupby(["game_id", "player_id"], as_index=False)[["plays", "on_court_plays"]].sum()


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
        pbp: optional play-by-play. A frame with plays and on_court_plays (built
             player_game.parquet) is used directly. An event feed is counted in pbp_plays.
             Either replaces the box-score estimate of on-court plays.
        half_life: games until a game's weight halves
        prior_minutes: minutes of league-average usage blended in, so low-minute players aren't extreme
        """
        self.half_life = half_life
        self.prior_minutes = prior_minutes

        box = box[box["min"] > 0].copy()
        box["game_date"] = pd.to_datetime(box["game_date"])
        box["game_id"] = box["game_id"].astype(str)
        box["player_id"] = pd.to_numeric(box["player_id"], errors="coerce").astype(int)
        if pbp is None:
            box["plays"] = box["fga"] + 0.44 * box["fta"] + box["tov"]
            team = box.groupby(["game_id", "team_id"])[["plays", "min"]].transform("sum")
            box["on_court_plays"] = team["plays"] * box["min"] / (team["min"] / 5)
        else:
            if {"plays", "on_court_plays"} <= set(pbp.columns):
                counts = pbp
            else:
                counts = pbp_plays(pbp, box)
            counts = counts.copy()
            counts["game_id"] = counts["game_id"].astype(str)
            counts["player_id"] = pd.to_numeric(counts["player_id"], errors="coerce").astype(int)
            missing_games = sorted(set(box["game_id"]) - set(counts["game_id"]))
            if missing_games:
                warnings.warn(
                    f"{len(missing_games)} box games have no play-by-play, e.g. {missing_games[:5]}"
                )
            box = box.merge(counts[["game_id", "player_id", "plays", "on_court_plays"]], on=["game_id", "player_id"])
            if box.empty:
                raise ValueError("no play-by-play game_id/player_id matches the box; check id formats")
        self.box = box.sort_values("game_date")

    @classmethod
    def from_logs(cls, season=None, **kwargs):
        """Build from load_playerlogs.

        Pass season='2026-27' to keep one season. A season with
        data/PlayByPlay/built/sXX/player_game.parquet uses those on-court plays.
        Pass pbp=None to stay on the box score, or pbp=frame to supply another feed.
        """
        logs = load_playerlogs()
        if season is not None:
            logs = logs[logs["season_year"].eq(season)]
            if logs.empty:
                raise ValueError(f"no player gamelogs for {season}")
            if "pbp" not in kwargs:
                counts = load_built_usage(season)
                if counts is not None:
                    kwargs["pbp"] = counts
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


