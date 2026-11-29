"""Diagnostic plots and calibration tables from out-of-sample backtest outputs.

Everything here is out-of-sample (season-ahead folds) except the team
posterior plot, which shows the final model's parameters.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from l1env.config import Paths  # noqa: E402
from l1env.evaluate import calibration_table  # noqa: E402

log = logging.getLogger(__name__)

DURATION_MODELS = ("weibull", "lognormal", "quantile", "point_l2", "base_league")


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log.info("wrote %s", path)


def _selected(paths: Paths) -> tuple[str, str]:
    pace = json.loads((paths.models / "pace" / "pace_model.json").read_text())["diagnostics"]["variant"]
    dur = json.loads((paths.models / "duration" / "selection.json").read_text())["model"]
    return pace, dur


def pace_calibration_tables(oos: pd.DataFrame, team_abbr: dict[int, str]) -> dict[str, pd.DataFrame]:
    p = oos.copy()
    p["decile"] = p.groupby("season")["pred_game"].transform(lambda s: pd.qcut(s, 10, labels=False))
    p["home_team"] = p["home_team_id"].map(team_abbr)
    pace_sum = p["home_pace_ewm"] + p["away_pace_ewm"] - 2 * p["league_pace"]
    p["matchup_type"] = pd.qcut(pace_sum, 3, labels=["slow-slow", "mixed", "fast-fast"])
    args = {"pred": "pred_game", "y": "y_game", "lo": "game_q10", "hi": "game_q90"}
    return {
        "decile": calibration_table(p, "decile", **args),
        "team": calibration_table(p, "home_team", **args),
        "matchup": calibration_table(p, "matchup_type", **args),
    }


def pace_plots(paths: Paths, variant: str) -> None:
    oos = pd.read_parquet(paths.tables / "pace_oos_predictions.parquet")
    oos = oos[oos["model"] == variant]
    tg = pd.read_parquet(paths.tables / "fact_team_game.parquet", columns=["team_id", "team_abbreviation"])
    abbr = tg.drop_duplicates("team_id").set_index("team_id")["team_abbreviation"].to_dict()
    tables = pace_calibration_tables(oos, abbr)
    for name, t in tables.items():
        t.to_csv(paths.reports / f"pace_calibration_by_{name}.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    d = tables["decile"]
    ax[0].plot(d["mean_pred"], d["mean_obs"], "o-")
    lim = [d[["mean_pred", "mean_obs"]].min().min() - 0.5, d[["mean_pred", "mean_obs"]].max().max() + 0.5]
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(xlabel="mean predicted game possessions", ylabel="mean actual", title="Calibration by decile")
    ax[1].hist(oos["pit_game"], bins=20, range=(0, 1), density=True, alpha=0.8)
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[1].set(xlabel="PIT", title="PIT, game possessions (uniform = calibrated)")
    ax[2].hexbin(oos["pred_game"], oos["y_game"], gridsize=40, mincnt=1, cmap="Blues")
    ax[2].plot(lim, lim, "k--", lw=1)
    ax[2].set(xlabel="predicted", ylabel="actual", title="Predicted vs actual (regulation)")
    fig.suptitle(f"Pace model {variant}, season-ahead OOS {oos['season'].min()}..{oos['season'].max()}")
    _save(fig, paths.reports / "pace_calibration.png")

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [4, 1]})
    t = tables["team"].sort_values("coverage")
    ax[0].bar(t["home_team"], t["coverage"])
    ax[0].axhline(0.8, color="k", ls="--", lw=1)
    ax[0].set(ylim=(0.5, 1), ylabel="80% interval coverage", title="Coverage by home team")
    ax[0].tick_params(axis="x", rotation=90)
    m = tables["matchup"]
    ax[1].bar(m["matchup_type"].astype(str), m["coverage"])
    ax[1].axhline(0.8, color="k", ls="--", lw=1)
    ax[1].set(ylim=(0.5, 1), title="By matchup type")
    _save(fig, paths.reports / "pace_coverage_by_group.png")

    metrics = pd.read_csv(paths.reports / "pace_backtest_metrics.csv")
    g = metrics[metrics["level"] == "game"]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.get_cmap("tab20").colors
    for k, (model, sub) in enumerate(g.groupby("model")):
        style = "--" if model.startswith("B") else "-"
        ax.plot(sub["test_season"], sub["crps"], style, marker="o", label=model, color=colors[k % len(colors)],
                lw=2.5 if model == variant else 1)
    ax.set(ylabel="CRPS (game possessions, lower is better)", title="Pace backtest by fold")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, paths.reports / "pace_crps_by_fold.png")

    post_path = paths.reports / "pace_team_posteriors.csv"
    post = pd.read_csv(post_path).sort_values("pace_effect_mean")
    post["team"] = post["team_id"].map(abbr)
    fig, ax = plt.subplots(figsize=(7, 8))
    y = np.arange(len(post))
    mean = post["pace_effect_mean"]
    xerr = [mean - post["pace_effect_q05"], post["pace_effect_q95"] - mean]
    ax.errorbar(mean, y, xerr=xerr, fmt="o", capsize=2)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(y, post["team"])
    source = post["source_variant"].iloc[0]
    ax.set(xlabel="team pace effect u (log scale, 90% interval)",
           title=f"Team pace effects beyond EWMA covariates ({source}, all data)")
    _save(fig, paths.reports / "pace_team_posteriors.png")


def duration_plots(paths: Paths, selected: str) -> None:
    pit = pd.read_csv(paths.reports / "duration_backtest_pit.csv")
    seasons = sorted(pit["test_season"].unique())
    fig, axes = plt.subplots(len(DURATION_MODELS), len(seasons), figsize=(3 * len(seasons), 2.2 * len(DURATION_MODELS)),
                             sharex=True, sharey=True, squeeze=False)
    for i, model in enumerate(DURATION_MODELS):
        for j, season in enumerate(seasons):
            sub = pit[(pit["model"] == model) & (pit["test_season"] == season)]
            ax = axes[i, j]
            ax.bar((sub["bin"] + 0.5) / 10, sub["share"] * 10, width=0.1)
            ax.axhline(1, color="k", ls="--", lw=1)
            if i == 0:
                ax.set_title(season)
            if j == 0:
                ax.set_ylabel(model)
    fig.suptitle("Possession-duration PIT histograms, season-ahead OOS (flat = calibrated)")
    _save(fig, paths.reports / "duration_pit.png")

    last = [s for s in seasons if s <= "2025-26"][-1]
    res = pd.read_csv(paths.reports / "duration_backtest_residuals.csv")
    res = res[(res["model"] == selected) & (res["test_season"] == last)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7))
    for k, by in enumerate(("period", "start_reason", "duration_bin")):
        sub = res[res["by"] == by]
        if by == "duration_bin":
            sub = sub.assign(_lo=sub["group"].str.extract(r"\[(\d+)")[0].astype(float)).sort_values("_lo")
        axes[0, k].bar(sub["group"], sub["mean_resid"])
        axes[0, k].axhline(0, color="k", lw=1)
        axes[0, k].set(title=f"mean residual (actual - mean) by {by}", ylabel="seconds")
        axes[1, k].bar(sub["group"], sub["cov80"])
        axes[1, k].axhline(0.8, color="k", ls="--", lw=1)
        axes[1, k].set(title=f"80% coverage by {by}", ylim=(0, 1))
        for a in axes[:, k]:
            a.tick_params(axis="x", rotation=60)
    fig.suptitle(f"Duration model {selected}, OOS {last}. Residuals by actual-duration bin are "
                 "conditional on the outcome and expected to slope")
    _save(fig, paths.reports / "duration_residuals.png")

    team = res[res["by"] == "offensive_team_id"].sort_values("mean_resid")
    tg = pd.read_parquet(paths.tables / "fact_team_game.parquet", columns=["team_id", "team_abbreviation"])
    abbr = tg.drop_duplicates("team_id").set_index("team_id")["team_abbreviation"].astype(str).to_dict()
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    labels = [abbr.get(int(g), g) for g in team["group"]]
    ax[0].bar(labels, team["mean_resid"])
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set(ylabel="mean residual (s)", title=f"Duration residuals by offensive team, {selected}, OOS {last}")
    ax[1].bar(labels, team["cov80"])
    ax[1].axhline(0.8, color="k", ls="--", lw=1)
    ax[1].set(ylabel="80% coverage", ylim=(0.6, 1))
    ax[1].tick_params(axis="x", rotation=90)
    _save(fig, paths.reports / "duration_residuals_by_team.png")

    dens = pd.read_csv(paths.reports / "duration_backtest_density.csv")
    dens = dens[dens["test_season"] == last]
    fig, ax = plt.subplots(figsize=(10, 5))
    first = dens[dens["model"] == dens["model"].iloc[0]]
    ax.bar(first["y"], first["emp_density"], width=1.0, alpha=0.3, color="grey", label="empirical")
    for model, sub in dens.groupby("model"):
        ax.plot(sub["y"], sub["pred_density"], label=model, lw=2.5 if model == selected else 1.2)
    ax.set(xlabel="duration (s)", ylabel="density", title=f"Average predicted vs empirical distribution, OOS {last}")
    ax.legend()
    _save(fig, paths.reports / "duration_density.png")

    eop = pd.read_csv(paths.reports / "duration_backtest_eop.csv")
    cal = eop[eop["model"] == "eop_runs_out_calibration"]
    fig, ax = plt.subplots(figsize=(6, 5))
    for season, sub in cal.groupby("test_season"):
        ax.plot(sub["pred_p_runs_out"], sub["obs_p_runs_out"], "o", label=season)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="predicted P(possession runs out the clock)", ylabel="observed",
           title="End-of-period model calibration by remaining-time bin")
    ax.legend(fontsize=8)
    _save(fig, paths.reports / "eop_runs_out_calibration.png")


def make_all_plots(paths: Paths) -> None:
    variant, duration = _selected(paths)
    pace_plots(paths, variant)
    duration_plots(paths, duration)
