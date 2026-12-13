"""Scoring and terminal output for the minutes model.

`score` and the reports take rows of features plus a `pred` column.
`feature_importance` takes the fitted booster instead.
"""
import numpy as np
import pandas as pd

TARGET = "min"

# Simple forecasts the model has to beat. Each column is built from previous games only.
BASELINES = {
    "last_5": "min_last_5",
    "ewm_5": "min_ewm_5",
    "season_avg": "season_average",
}

BUCKET_EDGES = [-np.inf, 15, 25, 30, np.inf]
BUCKET_NAMES = ["under 15", "15 to 25", "25 to 30", "30 and up"]

BIG_MISS_MINUTES = 10
BLOWOUT_MARGIN = 20
CAUSES = ["late scratch", "early injury exit", "blowout", "real model miss"]

BAR_WIDTH = 40

def score(rows):
    """Model MAE next to each baseline's MAE. `gap` is how far the model beats the best baseline.

    Only games every baseline can score are used (a player's first game of the season has
    no season average), so all MAEs are on the same games.
    """
    rows = rows.dropna(subset=list(BASELINES.values()))
    actual = rows[TARGET]
    metrics = {"mae": (actual - rows["pred"]).abs().mean()}
    for name, column in BASELINES.items():
        metrics[f"{name}_mae"] = (actual - rows[column]).abs().mean()
    best_baseline = min(metrics[f"{name}_mae"] for name in BASELINES)
    metrics["gap"] = best_baseline - metrics["mae"]
    metrics["n_player_games"] = len(rows)
    return metrics


def subgroup_report(rows):
    """The same scores for starters and bench players."""
    groups = {
        "all": rows.index == rows.index,
        "starters": rows["starting"] == 1,
        "bench": rows["starting"] == 0,
    }
    return pd.DataFrame([{"group": name, **score(rows[mask])} for name, mask in groups.items()])


def bias_report(rows):
    """Mean signed error (predicted minus actual) by predicted minutes. Positive means over-predicting.

    Buckets use the prediction, not the actual minutes. Bucketing by actual minutes makes any
    model look like it over-predicts low-minute games, because a game lands in "under 15" partly
    by coming in unexpectedly low.
    """
    buckets = pd.cut(rows["pred"], bins=BUCKET_EDGES, labels=BUCKET_NAMES, right=False)
    error = rows["pred"] - rows[TARGET]
    report = error.groupby(buckets, observed=False).agg(["size", "mean"])
    report.columns = ["n_player_games", "mean_signed_error"]
    return report.rename_axis("predicted minutes").reset_index()


def big_miss_report(rows):
    """Predicted vs. actual minutes for misses over BIG_MISS_MINUTES, sorted into one cause each.

    Causes are checked in order, and the first that fits wins:
      late scratch       listed but played under a minute. Players scratched before the game
                         have no row at all, so they never show up here.
      early injury exit  well under the prediction, then missed the team's next game.
      blowout            final margin of BLOWOUT_MARGIN points or more.
      real model miss    none of the above.
    """
    error = rows["pred"] - rows[TARGET]
    missed_next = missed_next_team_game(rows)
    misses = rows[error.abs() > BIG_MISS_MINUTES].assign(error=error)

    under = misses[TARGET] < misses["pred"]
    margin = (misses["team_pts"] - misses["opp_pts"]).abs()
    cause = np.select(
        [misses[TARGET] < 1, under & missed_next[misses.index], margin >= BLOWOUT_MARGIN],
        CAUSES[:3],
        default="real model miss",
    )

    report = misses.assign(cause=cause).groupby("cause").agg(
        n_player_games=("pred", "size"),
        mean_predicted=("pred", "mean"),
        mean_actual=(TARGET, "mean"),
        mean_signed_error=("error", "mean"),
    ).reindex(CAUSES)
    report["n_player_games"] = report["n_player_games"].fillna(0).astype(int)
    report.insert(1, "share_of_big_misses", report["n_player_games"] / report["n_player_games"].sum())
    return report.rename_axis("cause").reset_index()


def missed_next_team_game(rows):
    """True when the player has no row in his team's next game that season."""
    team_games = rows[["team_id", "season_year", "game_id", "game_date"]].drop_duplicates(["team_id", "game_id"])
    team_games = team_games.sort_values("game_date")
    team_games["team_next_game"] = team_games.groupby(["team_id", "season_year"])["game_id"].shift(-1)

    ordered = rows.sort_values("game_date")
    player_next = ordered.groupby(["player_id", "team_id", "season_year"])["game_id"].shift(-1)
    team_next = ordered.merge(team_games, on=["team_id", "season_year", "game_id", "game_date"], how="left")
    team_next = pd.Series(team_next["team_next_game"].to_numpy(), index=ordered.index)

    missed = team_next.notna() & (player_next != team_next)
    return missed.reindex(rows.index)


def feature_importance(model):
    """Each feature's share of the fitted booster's gain, largest first.

    Gain is how much splitting on the feature reduced the trees' error. Shares
    sum to 1, and a feature the trees never split on gets 0. The minutes
    averages are collinear, so they split this credit: a small share means the
    trees leaned on something else, not that the feature carries no information.

    Pass the fitted XGBRegressor. After a walk-forward the model only still
    holds the last month's booster, so this is that month's fit.
    """
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        raise RuntimeError(
            "No fitted model with named features. Train on a DataFrame first."
        )
    share = np.asarray(model.feature_importances_, dtype=float)
    report = pd.DataFrame({"feature": list(names), "share": share})
    return report.sort_values("share", ascending=False, kind="mergesort").reset_index(drop=True)


def progress_line(done, total, label, elapsed_s):
    """One-line progress bar, e.g. [████░░░░] 7/28 2023-04  21s elapsed, ~63s left."""
    filled = round(BAR_WIDTH * done / total)
    bar = "█" * filled + "░" * (BAR_WIDTH - filled)
    left = elapsed_s / done * (total - done) if done else 0
    return f"[{bar}] {done}/{total} {label}  {elapsed_s:.0f}s elapsed, ~{left:.0f}s left"


def gap_chart(results: pd.DataFrame, target=0.5):
    """One bar per month of how many minutes the model beats the baseline by, with a target line."""
    scale = BAR_WIDTH / max(results["gap"].max(), target)
    target_col = min(round(target * scale), BAR_WIDTH - 1)
    lines = [" " * (9 + target_col) + f"↓ target {target}"]
    for row in results.itertuples():
        filled = max(round(row.gap * scale), 0)
        bar = list("█" * filled + " " * (BAR_WIDTH - filled))
        if bar[target_col] == " ":
            bar[target_col] = "│"
        mark = "✓" if row.gap >= target else "✗"
        lines.append(f"{row.month}  {''.join(bar)}  {row.gap:+.2f} {mark}")
    return "\n".join(lines)
