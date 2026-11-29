"""Chronological (expanding-window, season-ahead) backtests."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from l1env.config import DurationModelConfig, PaceModelConfig
from l1env.evaluate import (
    coverage,
    crps_gaussian,
    crps_quantiles,
    crps_samples,
    mae,
    medae,
    pinball_loss,
    pit_histogram,
    pit_ks,
    rmse,
)
from l1env.pace_model import build_design, fit_pace_model
from l1env.possession_duration_model import (
    FEATURES,
    GRID,
    EndOfPeriodModel,
    LocScaleModel,
    ParametricDist,
    PointPlusResidual,
    QuantileBoostModel,
    QuantileGridDist,
    dequantize,
    empirical_grid,
    grouped_empirical_grid,
    training_rows,
)

log = logging.getLogger(__name__)

BASE_CONTEXT = ("x_team_pace", "x_opp_pace", "x_home", "x_rest_diff", "x_b2b", "x_opp_b2b")

# Ablation ladder: each step adds one ingredient to the previous one.
PACE_VARIANTS: dict[str, dict] = {
    "A0_league_only": {"features": (), "team_effects": False},
    "A1_team_effects": {"features": (), "team_effects": True},
    "A2_ewma_only": {"features": ("x_team_pace", "x_opp_pace"), "team_effects": False},
    "A3_ewma_teams": {"features": ("x_team_pace", "x_opp_pace"), "team_effects": True},
    "A4n_context_no_season": {"features": BASE_CONTEXT, "team_effects": True, "season_effects": False},
    "A4_context": {"features": BASE_CONTEXT, "team_effects": True},
    "A5_dynamic": {"features": BASE_CONTEXT, "team_effects": True, "dynamic_team_effects": True},
    "A6_matchup": {"features": BASE_CONTEXT, "team_effects": True, "matchup_effects": True},
    "A7_market_total": {"features": BASE_CONTEXT, "team_effects": True, "use_market_total": True},
}

INTERVALS = (0.5, 0.8, 0.9, 0.95)


def _score_samples(samples: np.ndarray, y: np.ndarray, logdens: np.ndarray) -> dict:
    out = {
        "mae": mae(samples.mean(0), y),
        "rmse": rmse(samples.mean(0), y),
        "nll": float(-logdens.mean()),
        "crps": float(crps_samples(samples.T, y).mean()),
    }
    for c in INTERVALS:
        lo, hi = np.quantile(samples, (1 - c) / 2, axis=0), np.quantile(samples, 1 - (1 - c) / 2, axis=0)
        out[f"cov{int(c * 100)}"] = coverage(lo, hi, y)
    return out


def _score_gaussian(mu: np.ndarray, sd: float, y: np.ndarray) -> dict:
    sdv = np.full_like(mu, sd)
    out = {
        "mae": mae(mu, y),
        "rmse": rmse(mu, y),
        "nll": float(-stats.norm.logpdf(y, mu, sdv).mean()),
        "crps": float(crps_gaussian(mu, sdv, y).mean()),
    }
    for c in INTERVALS:
        z = stats.norm.ppf(1 - (1 - c) / 2)
        out[f"cov{int(c * 100)}"] = coverage(mu - z * sd, mu + z * sd, y)
    return out


def _game_target(f: pd.DataFrame) -> np.ndarray:
    # Geometric mean of the two counts; matches the model's exp(m) target and
    # is within 0.01 possessions of the arithmetic mean here.
    return np.sqrt(f["target_home_poss_reg"].to_numpy(float) * f["target_away_poss_reg"].to_numpy(float))


def _benchmark_predictors(f: pd.DataFrame) -> dict[str, np.ndarray]:
    lg = f["league_pace"].to_numpy()
    return {
        "B1_league_mean": np.zeros(len(f)),
        "B2_season_to_date": (f["home_pace_blend"] + f["away_pace_blend"]).to_numpy() - lg,
        "B3_ewma": (f["home_pace_ewm"] + f["away_pace_ewm"]).to_numpy() - lg,
        "B4_market_total": f["game_total"].to_numpy(float),
    }


def benchmark_pace(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict]:
    """Linear-calibrated benchmark formulas with Gaussian residuals (game level)."""
    ytr, yte = _game_target(train), _game_target(test)
    ptr, pte = _benchmark_predictors(train), _benchmark_predictors(test)
    results = {}
    for name in ptr:
        xtr, xte = ptr[name], pte[name]
        ok_tr = np.isfinite(xtr)
        if name == "B1_league_mean":
            mu_tr, mu_te = np.full(len(ytr), ytr.mean()), np.full(len(yte), ytr.mean())
        else:
            b = np.polyfit(xtr[ok_tr], ytr[ok_tr], 1)
            # Missing inputs (e.g. no market total) fall back to the EWMA benchmark.
            fb = np.polyfit(ptr["B3_ewma"], ytr, 1)
            mu_tr = np.where(np.isfinite(xtr), np.polyval(b, np.nan_to_num(xtr)), np.polyval(fb, ptr["B3_ewma"]))
            mu_te = np.where(np.isfinite(xte), np.polyval(b, np.nan_to_num(xte)), np.polyval(fb, pte["B3_ewma"]))
        sd = float(np.std(ytr - mu_tr, ddof=1))
        results[name] = _score_gaussian(mu_te, sd, yte)
    return results


def pace_backtest(
    features: pd.DataFrame,
    test_seasons: list[str],
    variants: dict[str, dict] | None = None,
    base_cfg: PaceModelConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (metrics per fold/model, OOS per-game predictions for every Bayesian variant)."""
    variants = variants or PACE_VARIANTS
    base_cfg = base_cfg or PaceModelConfig()
    f = features[features["has_pbp"]].sort_values(["game_date", "game_id"])
    rows, preds = [], []
    for season in test_seasons:
        train = f[f["season"] < season]
        test = f[f["season"] == season]
        if train.empty or test.empty:
            continue
        log.info("pace fold %s: train %d games (%s..%s), test %d", season, len(train),
                 train["season"].min(), train["season"].max(), len(test))
        for name, res in benchmark_pace(train, test).items():
            rows.append({"test_season": season, "model": name, "level": "game", "n": len(test), **res})
        for name, overrides in variants.items():
            cfg = replace(base_cfg, **overrides)
            model = fit_pace_model(train, cfg)
            d, _ = build_design(test, cfg, model.enc)
            draws = model.predictive_draws(d)
            dens = model.log_density(d, draws)
            yg = np.sqrt(d.y_home * d.y_away)
            game_samples = np.sqrt(draws["home"] * draws["away"])
            rows.append({"test_season": season, "model": name, "level": "game", "n": len(test),
                         "divergences": model.diagnostics["divergences"], "max_rhat": model.diagnostics["max_rhat"],
                         **_score_samples(game_samples, yg, dens["game"])})
            team_samples = np.concatenate([draws["home"], draws["away"]], axis=1)
            team_y = np.concatenate([d.y_home, d.y_away])
            team_dens = np.concatenate([dens["home"], dens["away"]])
            rows.append({"test_season": season, "model": name, "level": "team", "n": len(team_y),
                         **_score_samples(team_samples, team_y, team_dens)})
            p = d.games[["game_id", "game_date", "season", "home_team_id", "away_team_id",
                         "home_pace_ewm", "away_pace_ewm", "league_pace"]].copy()
            p["model"] = name
            p["y_home"], p["y_away"], p["y_game"] = d.y_home, d.y_away, yg
            p["pred_home"], p["pred_away"] = draws["home"].mean(0), draws["away"].mean(0)
            p["pred_game"] = game_samples.mean(0)
            p["pred_game_sd"] = game_samples.std(0)
            for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
                p[f"game_q{int(q * 100):02d}"] = np.quantile(game_samples, q, axis=0)
            p["pit_game"] = (game_samples < yg[None, :]).mean(0)
            p["pit_home"] = (draws["home"] < d.y_home[None, :]).mean(0)
            p["pit_away"] = (draws["away"] < d.y_away[None, :]).mean(0)
            preds.append(p)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


# ---------------------------------------------------------------------------
# Possession-duration backtest
# ---------------------------------------------------------------------------

DURATION_BINS = [0, 4, 8, 12, 16, 20, 24, 30, 45, 120]


def score_duration(
    dist, y: np.ndarray, cfg: DurationModelConfig, point: np.ndarray | None = None
) -> tuple[dict, np.ndarray]:
    mean, sd = dist.mean_sd()
    point = mean if point is None else point
    median = dist.quantiles(np.array([0.5]))[:, 0]
    qlev = np.array(cfg.quantiles)
    qs = dist.quantiles(qlev)
    pit = dist.cdf(y)
    out = {
        "mae": mae(point, y),
        "rmse": rmse(point, y),
        "medae_median": medae(median, y),
        "nll": float(-dist.logpdf(y).mean()),
        "crps": float(crps_quantiles(dist.quantiles(GRID), GRID, y).mean()),
        "quantile_loss": float(np.mean([pinball_loss(qs[:, k], y, t).mean() for k, t in enumerate(qlev)])),
        "pit_ks": pit_ks(pit),
        "mean_pred_sd": float(sd.mean()),
    }
    for c in (0.5, 0.8, 0.9):
        lo, hi = dist.quantiles(np.array([(1 - c) / 2, 1 - (1 - c) / 2])).T
        out[f"cov{int(c * 100)}"] = coverage(lo, hi, y)
    return out, pit


def _residual_tables(test: pd.DataFrame, y: np.ndarray, dist, season: str, model: str) -> pd.DataFrame:
    mean, _ = dist.mean_sd()
    lo, hi = dist.quantiles(np.array([0.1, 0.9])).T
    frame = pd.DataFrame({
        "period": test["period"].to_numpy(),
        "offensive_team_id": test["offensive_team_id"].astype("int64").to_numpy(),
        "start_reason": test["start_reason"].to_numpy(),
        "duration_bin": pd.cut(y, DURATION_BINS, right=False).astype(str),
        "resid": y - mean,
        "abs_resid": np.abs(y - mean),
        "in80": (y >= lo) & (y <= hi),
    })
    parts = []
    for by in ("period", "offensive_team_id", "start_reason", "duration_bin"):
        g = frame.groupby(by).agg(n=("resid", "size"), mean_resid=("resid", "mean"), mae=("abs_resid", "mean"),
                                  cov80=("in80", "mean")).reset_index().rename(columns={by: "group"})
        g.insert(0, "by", by)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["group"] = out["group"].astype(str)
    out.insert(0, "model", model)
    out.insert(0, "test_season", season)
    return out


DENSITY_GRID = np.arange(0.5, 60.0, 1.0)


def _subset(dist, idx: np.ndarray):
    if isinstance(dist, ParametricDist):
        return ParametricDist(dist.family, dist.mu[idx], dist.s[idx])
    return QuantileGridDist(dist.levels, dist.q[idx])


def _marginal_density(dist, y: np.ndarray, season: str, model: str, seed: int, n: int = 20_000) -> pd.DataFrame:
    """Average predicted density vs. empirical histogram on 1-second bins."""
    idx = np.random.default_rng(seed).choice(len(y), size=min(n, len(y)), replace=False)
    sub = _subset(dist, idx)
    pred = [float(np.exp(sub.logpdf(np.full(len(idx), g))).mean()) for g in DENSITY_GRID]
    emp, _ = np.histogram(y, bins=np.append(DENSITY_GRID - 0.5, DENSITY_GRID[-1] + 0.5))
    return pd.DataFrame({"test_season": season, "model": model, "y": DENSITY_GRID,
                         "pred_density": pred, "emp_density": emp / len(y)})


def _chrono_split(rows: pd.DataFrame, valid_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = np.sort(rows["game_date"].unique())
    cut = dates[int(len(dates) * (1 - valid_frac))]
    return rows[rows["game_date"] < cut], rows[rows["game_date"] >= cut]


def fit_duration_candidates(train: pd.DataFrame, cfg: DurationModelConfig, max_rows: int | None,
                            families: tuple[str, ...] = ("weibull", "lognormal"), quantile: bool = True,
                            point: bool = True) -> dict:
    fit_rows, val_rows = _chrono_split(train, valid_frac=0.15)
    if max_rows and len(fit_rows) > max_rows:
        fit_rows = fit_rows.sample(max_rows, random_state=cfg.seed)
    X, Xv = fit_rows[FEATURES], val_rows[FEATURES]
    y = dequantize(fit_rows["duration_s"].to_numpy(), cfg.seed)
    yv = dequantize(val_rows["duration_s"].to_numpy(), cfg.seed + 1)
    models: dict = {}
    for fam in families:
        models[fam] = LocScaleModel(fam, cfg).fit(X, y, Xv, yv)
    if quantile:
        models["quantile"] = QuantileBoostModel(cfg).fit(X, y, Xv, yv)
    if point:
        models["point_l2"] = PointPlusResidual(cfg).fit(X, y, Xv, yv)
    models["_train_y"] = np.concatenate([y, yv])
    models["_train_rows"] = pd.concat([fit_rows, val_rows])
    return models


def duration_backtest(poss: pd.DataFrame, test_seasons: list[str], cfg: DurationModelConfig,
                      max_rows: int | None = 500_000) -> dict[str, pd.DataFrame]:
    rows, resid, pits, eop_rows, dens = [], [], [], [], []
    for season in test_seasons:
        train_all, test_all = poss[poss["season"] < season], poss[poss["season"] == season]
        if train_all.empty or test_all.empty:
            continue
        train, test = training_rows(train_all, cfg), training_rows(test_all, cfg)
        log.info("duration fold %s: train %d, test %d possessions", season, len(train), len(test))
        models = fit_duration_candidates(train, cfg, max_rows)
        ty, trows = models.pop("_train_y"), models.pop("_train_rows")
        y = dequantize(test["duration_s"].to_numpy(), cfg.seed + 2)
        Xt = test[FEATURES]
        dists = {name: m.predict_dist(Xt) for name, m in models.items()}
        dists["base_league"] = empirical_grid(ty, len(test))
        dists["base_period"] = grouped_empirical_grid(trows["period"], ty, test["period"])
        dists["base_team"] = grouped_empirical_grid(trows["offensive_team_id"], ty, test["offensive_team_id"])
        for name, dist in dists.items():
            pt_ = models["point_l2"].point(Xt) if name == "point_l2" else None
            res, pit = score_duration(dist, y, cfg, point=pt_)
            rows.append({"test_season": season, "model": name, "n": len(y), **res})
            pits.append(pd.DataFrame({"test_season": season, "model": name,
                                      "bin": np.arange(10), "share": pit_histogram(pit)}))
            if name in ("weibull", "lognormal", "quantile"):
                resid.append(_residual_tables(test, y, dist, season, name))
            if name in ("weibull", "lognormal", "quantile", "point_l2"):
                dens.append(_marginal_density(dist, y, season, name, cfg.seed))
        eop_rows.extend(_eop_backtest(train_all, test_all, cfg, season))
        n_zero = int((test_all["invalid_reason"] == "zero_duration").sum())
        rows.append({"test_season": season, "model": "_excluded_zero_duration_share", "n": n_zero,
                     "mae": n_zero / max(len(test_all), 1)})
    return {
        "metrics": pd.DataFrame(rows),
        "residuals": pd.concat(resid, ignore_index=True),
        "pit": pd.concat(pits, ignore_index=True),
        "eop": pd.DataFrame(eop_rows),
        "density": pd.concat(dens, ignore_index=True),
    }


def _eop_backtest(train_all: pd.DataFrame, test_all: pd.DataFrame, cfg: DurationModelConfig, season: str) -> list[dict]:
    """End-of-period regime: binned empirical model vs. one pooled distribution."""
    cut = cfg.end_period_cutoff_s
    model = EndOfPeriodModel().fit(train_all, cut)
    pooled = EndOfPeriodModel(bins=(0.0, cut)).fit(train_all, cut)
    t = test_all[(test_all["period"] <= 4) & (test_all["start_clock"] < cut) & (test_all["start_clock"] > 0)
                 & ~test_all["change_inferred"]]
    clock, y = t["start_clock"].to_numpy(), t["duration_s"].to_numpy()
    out = []
    for name, m in (("eop_binned", model), ("eop_pooled", pooled)):
        q = m.quantiles(clock, GRID)
        out.append({"test_season": season, "model": name, "n": len(y),
                    "crps": float(crps_quantiles(q, GRID, y).mean()),
                    "mae_median": medae(q[:, 49], y)})
    # Same event as the model's point mass: the possession uses all remaining
    # time (buzzer-beaters included), not only possessions ended by the buzzer.
    observed = y >= clock - 1e-9
    pred = model.p_runs_out(clock)
    b = model._bin(clock)
    for k in np.unique(b):
        sel = b == k
        out.append({"test_season": season, "model": "eop_runs_out_calibration", "n": int(sel.sum()),
                    "bin_lo": model.bins[k], "bin_hi": model.bins[k + 1],
                    "pred_p_runs_out": float(pred[sel].mean()), "obs_p_runs_out": float(observed[sel].mean())})
    return out
