import pandas as pd

COUNTS = [
    "min",
    "pts",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "reb",
    "ast",
    "tov",
]
PCTS = {"fg_pct": ("fgm", "fga"), "fg3_pct": ("fg3m", "fg3a"), "ft_pct": ("ftm", "fta")}
SIDES = ["home", "away"]


def _line(values, line):
    """Share of simulations that finish over, exactly on, or under a line."""
    return pd.Series(
        {
            "over": (values > line).mean(),
            "push": (values == line).mean(),
            "under": (values < line).mean(),
        }
    )


def _add_pcts(df):
    for pct, (made, att) in PCTS.items():
        df[pct] = df[made] / df[att]
    return df


class TeamOutcome:
    """Projected box scores and game outcomes from SimulateGame.run results."""

    def __init__(self, players, games, names=None):
        """
        players, games: the two DataFrames returned by SimulateGame.run
        names: optional {player_id: name} shown in box scores
        """
        self.players = players
        self.games = games
        self.names = names or {}
        self.margin = games["home_pts"] - games["away_pts"]
        self.points = games["home_pts"] + games["away_pts"]

    def box_score(self, side):
        """Return the average box score with a TOTAL row."""
        p = self.players[self.players["team"] == side]
        box = p.groupby("player_id")[COUNTS].mean().sort_values("min", ascending=False)
        box.loc["TOTAL"] = box.sum()
        box = _add_pcts(box)
        if self.names:
            box.insert(0, "name", [self.names.get(pid, pid) for pid in box.index])
        return box

    def team_stats(self):
        """Return team totals, possessions, and points per 100 possessions."""
        totals = (
            self.players.groupby(["team", "sim"])[COUNTS]
            .sum()
            .groupby("team")
            .mean()
            .loc[SIDES]
        )
        totals = _add_pcts(totals.drop(columns="min"))
        totals["poss"] = [self.games[f"{side}_poss"].mean() for side in SIDES]
        totals["ortg"] = 100 * totals["pts"] / totals["poss"]
        return totals

    def summary(self):
        """Win chances, projected score, home margin and game total."""
        return pd.Series(
            {
                "home_win": (self.margin > 0).mean(),
                "away_win": (self.margin < 0).mean(),
                "home_pts": self.games["home_pts"].mean(),
                "away_pts": self.games["away_pts"].mean(),
                "margin": self.margin.mean(),
                "margin_median": self.margin.median(),
                "total": self.points.mean(),
                "total_median": self.points.median(),
                "overtime": (self.games["ot"] > 0).mean(),
            }
        )

    def spread(self, line):
        """Return cover chances for a line from the home side's view."""
        return _line(self.margin + line, 0).rename({"over": "home", "under": "away"})

    def total(self, line):
        return _line(self.points, line)

    def player_line(self, player_id, stat, line):
        """Over/push/under for a player's stat, or a sum of stats like "pts+reb+ast"."""
        p = self.players[self.players["player_id"] == player_id]
        if p.empty:
            raise KeyError(f"player {player_id} not in the simulation")
        return _line(p[stat.split("+")].sum(axis=1), line)

    def player_quantiles(self, side, stat, q=(0.1, 0.25, 0.5, 0.75, 0.9)):
        """Return player outcome ranges, one column per quantile."""
        p = self.players[self.players["team"] == side]
        values = p[stat.split("+")].sum(axis=1)
        return values.groupby(p["player_id"]).quantile(list(q)).unstack()
