from math import sqrt

import pandas as pd
from pandas.api.types import is_bool_dtype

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


def _stat_values(players, stat):
    return players[stat.split("+")].sum(axis=1)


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
        sim_scores = games.set_index("sim") if "sim" in games else games
        if not sim_scores.index.is_unique or sim_scores.index.hasnans:
            raise ValueError("games must have one row per simulation with a valid ID")
        self.margin = sim_scores["home_pts"] - sim_scores["away_pts"]
        self.points = sim_scores["home_pts"] + sim_scores["away_pts"]

    def box_score(self, side):
        """Return the average box score with a TOTAL row.

        Overtime can push a simulated team past 240 minutes. Minutes in this
        table are scaled so each simulation's team total is 240; counting
        stats stay as simulated.
        """
        p = self.players[self.players["team"] == side].copy()
        totals = p.groupby("sim")["min"].transform("sum")
        p["min"] = p["min"] * (240.0 / totals.where(totals > 0, 240.0))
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
        """Return game projections and Monte Carlo standard errors for probabilities."""
        n_sims = len(self.games)
        probabilities = {
            "home_win": (self.margin > 0).mean(),
            "away_win": (self.margin < 0).mean(),
            "overtime": (self.games["ot"] > 0).mean(),
        }
        return pd.Series(
            {
                "home_win": probabilities["home_win"],
                "away_win": probabilities["away_win"],
                "home_pts": self.games["home_pts"].mean(),
                "away_pts": self.games["away_pts"].mean(),
                "margin": self.margin.mean(),
                "margin_median": self.margin.median(),
                "total": self.points.mean(),
                "total_median": self.points.median(),
                "overtime": probabilities["overtime"],
                "n_sims": n_sims,
                **{
                    f"{event}_mc_se": sqrt(p * (1 - p) / n_sims)
                    if n_sims
                    else float("nan")
                    for event, p in probabilities.items()
                },
            }
        )

    def spread(self, line):
        """Return cover chances for a line from the home side's view."""
        return _line(self.margin + line, 0).rename({"over": "home", "under": "away"})

    def total(self, line):
        return _line(self.points, line)

    def _player_rows(self, player_id):
        p = self.players[self.players["player_id"] == player_id]
        if p.empty:
            raise KeyError(f"player {player_id} not in the simulation")
        return p

    def stat(self, player_id, stat):
        """Return raw player draws, including DNPs, indexed by simulation ID.

        ``stat`` may be a column such as ``min`` or a sum like ``pts+reb+ast``.
        """
        p = self._player_rows(player_id).set_index("sim")
        if not p.index.is_unique or p.index.hasnans:
            raise ValueError("player must have one draw per simulation with a valid ID")
        return _stat_values(p, stat)

    def prob(self, mask: pd.Series) -> float:
        """Return the share of eligible simulations where a Boolean mask is true.

        Combine legs by simulation ID with ``&``. To condition on participation,
        filter the combined mask to draws where every relevant player played.
        Omitted IDs and nullable Boolean NAs are excluded, not counted as losses.
        Return NaN if no eligible draws remain.
        """
        if not isinstance(mask, pd.Series) or not is_bool_dtype(mask.dtype):
            raise ValueError("mask must be a Boolean Series indexed by simulation ID")
        if not mask.index.is_unique or not mask.index.isin(self.margin.index).all():
            raise ValueError("mask must use unique simulation IDs from this outcome")
        eligible = mask.dropna()
        return float(eligible.mean()) if not eligible.empty else float("nan")

    def player_line(self, player_id, stat, line, played=True):
        """Return over/push/under and n_sims; ignore zero-minute draws by default."""
        p = self._player_rows(player_id)
        if played:
            p = p[p["min"] > 0]
        result = _line(_stat_values(p, stat), line)
        result["n_sims"] = len(p)
        return result

    def player_quantiles(self, side, stat, q=(0.1, 0.25, 0.5, 0.75, 0.9), played=True):
        """Return quantiles and n_sims per player; ignore DNPs by default."""
        p = self.players[self.players["team"] == side]
        player_ids = pd.Index(p["player_id"].unique(), name="player_id").sort_values()
        if played:
            p = p[p["min"] > 0]
        grouped = _stat_values(p, stat).groupby(p["player_id"])
        q = list(q)
        quantiles = grouped.quantile(q).unstack().reindex(index=player_ids, columns=q)
        quantiles["n_sims"] = grouped.size().reindex(player_ids, fill_value=0)
        return quantiles
