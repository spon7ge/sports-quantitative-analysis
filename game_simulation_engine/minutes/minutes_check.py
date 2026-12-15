"""Does the minutes sampler move a team's minutes together the way real games do?

    table = script_check(predictions)

predictions: out-of-sample rows with game_id, team_id, player_id, min, pred, starting,
game_date and team_plus_minus (the walk-forward predictions plus the gamelog columns).
Pools are built from games before `cutoff`; the sampler is scored on games after it.
"""
import numpy as np
import pandas as pd
from game_simulation_engine.minutes.minutes_distribution import MinutesDistribution
from game_simulation_engine.minutes.rotations_helper import scale_to_total


def _team_games(rows):
    """Regulation team-games with five starters and a prediction for everyone."""
    rows = rows.dropna(subset=["pred", "min"]).copy()
    keys = ["game_id", "team_id"]
    size = rows.groupby(keys)["min"].agg(["sum", "size"])
    starters = rows.groupby(keys)["starting"].sum()
    ok = size[size["sum"].between(239, 241)].index.intersection(starters[starters == 5].index)
    rows = rows.set_index(keys).loc[ok].reset_index()
    rows["proj"] = rows.groupby(keys)["pred"].transform(lambda p: scale_to_total(p, 240.0, cap=48.0))
    return rows, keys


def script_check(predictions, cutoff=None, script_sds=(0.0, 1.0, 2.0, 3.0), draws=8, seed=0):
    rows, keys = _team_games(predictions)
    rows["game_date"] = pd.to_datetime(rows["game_date"])
    cutoff = rows["game_date"].quantile(0.4) if cutoff is None else pd.Timestamp(cutoff)
    dist = MinutesDistribution.from_predictions(rows[rows["game_date"] < cutoff])
    test = list(rows[rows["game_date"] >= cutoff].groupby(keys))

    def group_stats(resid, starter):
        mean = np.array([r[s].mean() for r, s in zip(resid, starter)])
        indep = np.array([(r[s] ** 2).sum() / 25 for r, s in zip(resid, starter)])
        return mean.std(), (mean**2).mean() / indep.mean(), np.sqrt(np.mean(np.concatenate([r[s] ** 2 for r, s in zip(resid, starter)])))

    starter = [x["starting"].to_numpy() == 1 for _, x in test]
    real = [x["min"].to_numpy() - x["proj"].to_numpy() for _, x in test]
    sd, ratio, per = group_stats(real, starter)
    out = [{"script_sd": "real", "starters_group_sd": sd, "vs_independent": ratio, "starter_player_sd": per}]
    rng = np.random.default_rng(seed)
    for script_sd in script_sds:
        stats = []
        for _ in range(draws):
            sims = []
            for (_, x), st in zip(test, starter):
                rot = pd.DataFrame({"proj_min": x["proj"].to_numpy(), "starter": st}, index=x["player_id"].to_numpy())
                sims.append(dist.sample(rot, rng, script_sd).to_numpy() - x["proj"].to_numpy())
            stats.append(group_stats(sims, starter))
        out.append({"script_sd": script_sd, **dict(zip(["starters_group_sd", "vs_independent", "starter_player_sd"], np.mean(stats, axis=0)))})
    table = pd.DataFrame(out).set_index("script_sd")

    margin = pd.Series([abs(x["team_plus_minus"].iloc[0]) for _, x in test])
    mins = pd.Series([x.loc[s, "min"].mean() for (_, x), s in zip(test, starter)])
    by_margin = mins.groupby(pd.cut(margin, [-1, 5, 10, 15, 20, 100], labels=["<5", "5-10", "10-15", "15-20", "20+"]), observed=True).mean()
    return table.round(2), by_margin.round(1)