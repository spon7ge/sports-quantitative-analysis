"""Team strength from past results, used when no betting line anchors the margin."""

import numpy as np
import pandas as pd

HALF_LIFE_DAYS = 60
RIDGE = 4.0
HOME_RIDGE = 5.0
MAX_MARGIN = 25
MIN_GAMES = 5


def expected_margin(logs, home, away, before):
    """Home team's expected margin from recency-weighted, ridge-shrunk ratings.

    logs: load_playerlogs() rows. Only games before `before` in that season are
    used, with margins capped so one rout cannot dominate. Ratings account for
    the opponents each team has faced. Returns None until both teams have
    played MIN_GAMES. It knows nothing about tonight's lineup.
    """
    cutoff = pd.Timestamp(before)
    dates = pd.to_datetime(logs["game_date"])
    past = logs.assign(_date=dates)[dates < cutoff]
    if past.empty:
        return None
    season = past.sort_values("_date")["season_year"].iloc[-1]
    rows = past[past["season_year"].eq(season)].drop_duplicates(["game_id", "team_id"])
    columns = ["game_id", "_date", "team_abbreviation", "team_pts", "opp_pts"]
    is_home = rows["matchup"].str.contains("vs.", regex=False)
    games = rows.loc[is_home, columns].merge(
        rows.loc[~is_home, ["game_id", "team_abbreviation"]],
        on="game_id",
        suffixes=("_h", "_a"),
    )
    played = pd.concat(
        [games["team_abbreviation_h"], games["team_abbreviation_a"]]
    ).value_counts()
    if min(played.get(home, 0), played.get(away, 0)) < MIN_GAMES:
        return None

    index = {team: i for i, team in enumerate(sorted(played.index))}
    n, k = len(games), len(index)
    x = np.zeros((n, k + 1))
    x[np.arange(n), games["team_abbreviation_h"].map(index)] = 1.0
    x[np.arange(n), games["team_abbreviation_a"].map(index)] = -1.0
    x[:, k] = 1.0  # home court
    y = (games["team_pts"] - games["opp_pts"]).clip(-MAX_MARGIN, MAX_MARGIN)
    weight = 0.5 ** ((cutoff - games["_date"]).dt.days.to_numpy() / HALF_LIFE_DAYS)
    penalty = np.eye(k + 1) * RIDGE
    penalty[k, k] = HOME_RIDGE
    weighted = x * weight[:, None]
    beta = np.linalg.solve(weighted.T @ x + penalty, weighted.T @ y.to_numpy(dtype=float))
    return float(beta[index[home]] - beta[index[away]] + beta[k])
