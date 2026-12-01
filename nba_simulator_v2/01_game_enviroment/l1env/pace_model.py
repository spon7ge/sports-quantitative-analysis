"""Model A: Bayesian hierarchical team-level pace model.

For team i (opponent j) in game g, expected regulation possessions are
lambda_gi = exp(eta_gi) with

    eta_gi = alpha + b_league * x_league_g + season_s
             + off_i + opp_j + X_gi @ beta (+ matchup_ij)

The spec's offensive and opponent effects are reparameterized as
``off = u + v`` and ``opp = u - v``. ``u`` is a team's pace effect (it moves
both teams' possessions equally) and ``v`` is a small possession-share
asymmetry. The two forms are equivalent, but the raw (off, opp) pair is
nearly collinear because both teams' counts are almost equal, which makes
NUTS sample poorly.

Likelihood. Regulation possession counts are underdispersed relative to
Poisson (variance/mean ~0.2), so Poisson and Negative Binomial likelihoods
are ruled out. A shared game effect plus a small within-game term on the log
scale gives, after integrating out the game effect analytically:

    m_g = (log y_h + log y_a) / 2 ~ N((eta_h + eta_a) / 2, sqrt(s_game^2 + s_eps^2 / 2))
    d_g =  log y_h - log y_a      ~ N(eta_h - eta_a,       sqrt(2) * s_eps)

which is exactly the per-team lognormal model with a game random effect.

Dynamic variant: u[team, season] follows a Gaussian random walk across
seasons. Within-season drift enters through the EWMA pace covariates.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from l1env.config import PaceModelConfig

log = logging.getLogger(__name__)

TEAM_FEATURES = ("x_team_pace", "x_opp_pace", "x_home", "x_rest_diff", "x_b2b", "x_opp_b2b")
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def _side_features(f: pd.DataFrame, own: str, opp: str, is_home: np.ndarray) -> pd.DataFrame:
    league = f["league_pace"].to_numpy()
    own_pace = f[f"{own}_pace_ewm"].fillna(f["league_pace"]).to_numpy()
    opp_pace = f[f"{opp}_pace_ewm"].fillna(f["league_pace"]).to_numpy()
    return pd.DataFrame(
        {
            "x_team_pace": np.log(own_pace / league),
            "x_opp_pace": np.log(opp_pace / league),
            "x_home": is_home.astype(float),
            "x_rest_diff": (f[f"{own}_rest_days"] - f[f"{opp}_rest_days"]).to_numpy(float),
            "x_b2b": f[f"{own}_b2b"].astype(float).to_numpy(),
            "x_opp_b2b": f[f"{opp}_b2b"].astype(float).to_numpy(),
        }
    )


@dataclass
class Scaler:
    mean: dict[str, float]
    std: dict[str, float]

    @classmethod
    def fit(cls, frames: list[pd.DataFrame], cols: list[str]) -> Scaler:
        """Standardize continuous features; leave 0/1 indicators untouched."""
        mean, std = {}, {}
        for c in cols:
            x = pd.concat([f[c] for f in frames]).to_numpy(float)
            binary = set(np.unique(x)) <= {0.0, 1.0}
            mean[c] = 0.0 if binary else float(x.mean())
            std[c] = 1.0 if binary or x.std() == 0 else float(x.std())
        return cls(mean, std)

    def transform(self, frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if not cols:
            return np.zeros((len(frame), 0))
        return np.column_stack([(frame[c] - self.mean[c]) / self.std[c] for c in cols])


@dataclass
class Design:
    games: pd.DataFrame
    x_home: np.ndarray
    x_away: np.ndarray
    x_game: np.ndarray
    home_idx: np.ndarray
    away_idx: np.ndarray
    season_idx: np.ndarray
    pair_idx: np.ndarray
    y_home: np.ndarray | None
    y_away: np.ndarray | None


@dataclass
class Encoding:
    teams: list[int]
    seasons: list[str]
    pairs: list[str]
    features: list[str]
    game_features: list[str]
    scaler: Scaler
    total_ref: float

    def to_json(self) -> dict:
        return {
            "teams": self.teams, "seasons": self.seasons, "pairs": self.pairs, "features": self.features,
            "game_features": self.game_features, "scaler": {"mean": self.scaler.mean, "std": self.scaler.std},
            "total_ref": self.total_ref,
        }

    @classmethod
    def from_json(cls, d: dict) -> Encoding:
        return cls(d["teams"], d["seasons"], d["pairs"], d["features"], d["game_features"],
                   Scaler(d["scaler"]["mean"], d["scaler"]["std"]), d["total_ref"])


def _pair_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return np.char.add(np.char.add(lo.astype(str), "-"), hi.astype(str))


def _game_features(f: pd.DataFrame, cfg: PaceModelConfig, total_ref: float) -> pd.DataFrame:
    out = pd.DataFrame({"x_league": np.log(f["league_pace"].to_numpy() / 100.0)})
    if cfg.use_market_total:
        # Missing totals fall back to the reference, i.e. no market information.
        out["x_total"] = np.log(f["game_total"].fillna(total_ref).to_numpy() / total_ref)
    return out


def build_design(f: pd.DataFrame, cfg: PaceModelConfig, enc: Encoding | None = None) -> tuple[Design, Encoding]:
    """Model matrices; fit the encoding on training games, reuse it for test games."""
    f = f.reset_index(drop=True)
    home_flag = (~f["neutral_site"].astype(bool)).to_numpy()
    xh = _side_features(f, "home", "away", home_flag)
    xa = _side_features(f, "away", "home", np.zeros(len(f), bool))
    feats = [c for c in cfg.features]
    if enc is None:
        total_ref = float(f["game_total"].dropna().mean()) if f["game_total"].notna().any() else 225.0
        gtmp = _game_features(f, cfg, total_ref)
        teams = sorted(set(f["home_team_id"]).union(f["away_team_id"]))
        pairs = sorted(set(_pair_key(f["home_team_id"].to_numpy(), f["away_team_id"].to_numpy())))
        enc = Encoding(
            teams=[int(t) for t in teams],
            seasons=sorted(f["season"].unique()),
            pairs=list(pairs),
            features=feats,
            game_features=list(gtmp.columns),
            scaler=Scaler.fit([xh, xa], feats),
            total_ref=total_ref,
        )
    g = _game_features(f, cfg, enc.total_ref)
    team_pos = {t: i for i, t in enumerate(enc.teams)}
    season_pos = {s: i for i, s in enumerate(enc.seasons)}
    pair_pos = {p: i for i, p in enumerate(enc.pairs)}
    pairs = _pair_key(f["home_team_id"].to_numpy(), f["away_team_id"].to_numpy())
    has_y = "target_home_poss_reg" in f and f["target_home_poss_reg"].notna().all()
    design = Design(
        games=f,
        x_home=enc.scaler.transform(xh, feats),
        x_away=enc.scaler.transform(xa, feats),
        x_game=g[enc.game_features].to_numpy(float),
        home_idx=f["home_team_id"].map(team_pos).fillna(-1).astype(int).to_numpy(),
        away_idx=f["away_team_id"].map(team_pos).fillna(-1).astype(int).to_numpy(),
        season_idx=f["season"].map(season_pos).fillna(-1).astype(int).to_numpy(),
        pair_idx=np.array([pair_pos.get(p, -1) for p in pairs], dtype=int),
        y_home=f["target_home_poss_reg"].to_numpy(float) if has_y else None,
        y_away=f["target_away_poss_reg"].to_numpy(float) if has_y else None,
    )
    return design, enc


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _build_pymc_model(d: Design, enc: Encoding, cfg: PaceModelConfig):
    """Group effects are sum-to-zero so their mean cannot trade off against alpha.

    With unconstrained effects, alpha and the mean season effect form a ridge
    (only 2-4 seasons per fold), and the mean of ``v`` cancels out of the
    likelihood entirely. Both produced stuck chains and hundreds of divergences.
    """
    import pymc as pm
    import pytensor.tensor as pt

    def zero_sum(name: str, shape: tuple[int, ...]):
        if shape[-1] < 2:
            return pt.zeros(shape)
        return pm.ZeroSumNormal(name, sigma=1.0, shape=shape)

    n_team, n_season, n_feat = len(enc.teams), len(enc.seasons), len(enc.features)
    with pm.Model() as model:
        alpha = pm.Normal("alpha", np.log(100.0), 0.1)
        # Prior sd 0.05 on the log scale is ~5 possessions per standardized
        # unit, generous relative to any plausible pace effect.
        if n_feat:
            beta = pm.Normal("beta", 0.0, 0.05, shape=n_feat)
            xb_h, xb_a = pt.dot(d.x_home, beta), pt.dot(d.x_away, beta)
        else:
            xb_h = xb_a = 0.0
        beta_game = pm.Normal("beta_game", 0.0, 1.0, shape=len(enc.game_features))
        if cfg.season_effects:
            sigma_season = pm.HalfNormal("sigma_season", 0.02)
            season = pm.Deterministic("season", sigma_season * zero_sum("season_raw", (n_season,)))
        else:
            season = pm.Deterministic("season", pt.zeros(n_season))
        if cfg.team_effects:
            sigma_u = pm.HalfNormal("sigma_u", 0.03)
            sigma_v = pm.HalfNormal("sigma_v", 0.01)
            v = pm.Deterministic("v", sigma_v * zero_sum("v_raw", (n_team,)))
        else:
            v = pm.Deterministic("v", pt.zeros(n_team))
        if not cfg.team_effects:
            u = pm.Deterministic("u", pt.zeros(n_team))
            u_h, u_a = u[d.home_idx], u[d.away_idx]
        elif cfg.dynamic_team_effects:
            sigma_rw = pm.HalfNormal("sigma_rw", 0.015)
            u0 = sigma_u * zero_sum("u0_raw", (1, n_team))
            if n_season > 1:
                steps = sigma_rw * zero_sum("u_step_raw", (n_season - 1, n_team))
                u = pm.Deterministic("u", pt.cumsum(pt.concatenate([u0, steps], axis=0), axis=0).T)
            else:
                u = pm.Deterministic("u", u0.T)
            u_h, u_a = u[d.home_idx, d.season_idx], u[d.away_idx, d.season_idx]
        else:
            u = pm.Deterministic("u", sigma_u * zero_sum("u_raw", (n_team,)))
            u_h, u_a = u[d.home_idx], u[d.away_idx]
        base = alpha + pt.dot(d.x_game, beta_game) + season[d.season_idx]
        if cfg.matchup_effects:
            sigma_w = pm.HalfNormal("sigma_w", 0.01)
            w = pm.Deterministic("w", sigma_w * zero_sum("w_raw", (len(enc.pairs),)))
            base = base + w[d.pair_idx]
        eta_h = base + u_h + v[d.home_idx] + u_a - v[d.away_idx] + xb_h
        eta_a = base + u_a + v[d.away_idx] + u_h - v[d.home_idx] + xb_a
        sigma_game = pm.HalfNormal("sigma_game", 0.05)
        sigma_eps = pm.HalfNormal("sigma_eps", 0.02)
        m_obs = 0.5 * (np.log(d.y_home) + np.log(d.y_away))
        d_obs = np.log(d.y_home) - np.log(d.y_away)
        pm.Normal("m", 0.5 * (eta_h + eta_a), pt.sqrt(sigma_game**2 + 0.5 * sigma_eps**2), observed=m_obs)
        pm.Normal("d", eta_h - eta_a, np.sqrt(2.0) * sigma_eps, observed=d_obs)
    return model


PARAMS = ("alpha", "beta", "beta_game", "sigma_season", "season", "sigma_u", "sigma_v", "u", "v",
          "sigma_game", "sigma_eps", "sigma_rw", "sigma_w", "w")


@dataclass
class PaceModel:
    cfg: PaceModelConfig
    enc: Encoding
    draws: dict[str, np.ndarray]
    diagnostics: dict

    # -- persistence ------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "posterior_draws.npz", **self.draws)
        meta = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.cfg.__dict__.items()},
                "encoding": self.enc.to_json(), "diagnostics": self.diagnostics}
        (directory / "pace_model.json").write_text(json.dumps(meta, indent=2, default=float))

    @classmethod
    def load(cls, directory: Path) -> PaceModel:
        meta = json.loads((directory / "pace_model.json").read_text())
        c = meta["config"]
        cfg = replace(PaceModelConfig(), **{k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items()})
        with np.load(directory / "posterior_draws.npz") as z:
            draws = {k: z[k] for k in z.files}
        return cls(cfg, Encoding.from_json(meta["encoding"]), draws, meta["diagnostics"])

    # -- prediction -------------------------------------------------------

    def _team_effects(self, idx: np.ndarray, season_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draws (S, n) of u for teams; unseen teams/seasons get predictive draws."""
        u = self.draws["u"]
        s_draws = u.shape[0]
        if not self.cfg.team_effects:
            return np.zeros((s_draws, len(idx)))
        out = np.empty((s_draws, len(idx)))
        known = idx >= 0
        if self.cfg.dynamic_team_effects:
            last = u.shape[2] - 1
            in_fit = known & (season_idx >= 0)
            out[:, in_fit] = u[:, idx[in_fit], season_idx[in_fit]]
            fwd = known & (season_idx < 0)
            if fwd.any():
                step = rng.normal(size=(s_draws, int(fwd.sum()))) * self.draws["sigma_rw"][:, None]
                out[:, fwd] = u[:, idx[fwd], last] + step
        else:
            out[:, known] = u[:, idx[known]]
        if (~known).any():
            out[:, ~known] = rng.normal(size=(s_draws, int((~known).sum()))) * self.draws["sigma_u"][:, None]
        return out

    def _eta(self, d: Design, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        dr = self.draws
        s_draws = dr["alpha"].shape[0]
        if self.cfg.season_effects:
            season = np.where(
                d.season_idx[None, :] >= 0,
                dr["season"][:, np.clip(d.season_idx, 0, None)],
                rng.normal(size=(s_draws, len(d.season_idx))) * dr["sigma_season"][:, None],
            )
        else:
            season = np.zeros((s_draws, len(d.season_idx)))
        base = dr["alpha"][:, None] + dr["beta_game"] @ d.x_game.T + season
        if self.cfg.matchup_effects:
            seen = d.pair_idx >= 0
            w = rng.normal(size=(s_draws, len(d.pair_idx))) * dr["sigma_w"][:, None]
            w[:, seen] = dr["w"][:, d.pair_idx[seen]]
            base = base + w
        u_h = self._team_effects(d.home_idx, d.season_idx, rng)
        u_a = self._team_effects(d.away_idx, d.season_idx, rng)
        v = dr["v"]
        v_h = np.where(d.home_idx >= 0, v[:, np.clip(d.home_idx, 0, None)], 0.0)
        v_a = np.where(d.away_idx >= 0, v[:, np.clip(d.away_idx, 0, None)], 0.0)
        xb_h = dr["beta"] @ d.x_home.T if "beta" in dr else 0.0
        xb_a = dr["beta"] @ d.x_away.T if "beta" in dr else 0.0
        eta_h = base + u_h + v_h + u_a - v_a + xb_h
        eta_a = base + u_a + v_a + u_h - v_h + xb_a
        return eta_h, eta_a

    def predictive_draws(self, d: Design, seed: int | None = None) -> dict[str, np.ndarray]:
        """Posterior predictive draws (S, n) of home, away, and game possessions."""
        rng = np.random.default_rng(self.cfg.seed if seed is None else seed)
        eta_h, eta_a = self._eta(d, rng)
        sg, se = self.draws["sigma_game"][:, None], self.draws["sigma_eps"][:, None]
        m = 0.5 * (eta_h + eta_a) + rng.normal(size=eta_h.shape) * np.sqrt(sg**2 + 0.5 * se**2)
        diff = (eta_h - eta_a) + rng.normal(size=eta_h.shape) * np.sqrt(2.0) * se
        home, away = np.exp(m + diff / 2), np.exp(m - diff / 2)
        return {"home": home, "away": away, "game": 0.5 * (home + away), "eta_h": eta_h, "eta_a": eta_a,
                "m_mean": 0.5 * (eta_h + eta_a), "m_sd": np.broadcast_to(np.sqrt(sg**2 + 0.5 * se**2), eta_h.shape),
                "team_sd": np.broadcast_to(np.sqrt(sg**2 + se**2), eta_h.shape)}

    def log_density(self, d: Design, pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Exact posterior-predictive log densities of observed outcomes.

        Game pace uses the geometric mean exp(m) of both teams' counts; team
        counts use the lognormal marginal. Both include the Jacobian so they
        are densities on the possession scale.
        """
        from scipy.special import logsumexp
        from scipy.stats import norm

        m_obs = 0.5 * (np.log(d.y_home) + np.log(d.y_away))
        s = pred["m_mean"].shape[0]
        lg = logsumexp(norm.logpdf(m_obs[None, :], pred["m_mean"], pred["m_sd"]), axis=0) - np.log(s) - m_obs
        lh = logsumexp(norm.logpdf(np.log(d.y_home)[None, :], pred["eta_h"], pred["team_sd"]), axis=0) - np.log(s)
        la = logsumexp(norm.logpdf(np.log(d.y_away)[None, :], pred["eta_a"], pred["team_sd"]), axis=0) - np.log(s)
        return {"game": lg, "home": lh - np.log(d.y_home), "away": la - np.log(d.y_away)}

    def team_posteriors(self) -> pd.DataFrame:
        u, v = self.draws["u"], self.draws["v"]
        if u.ndim == 3:
            u = u[:, :, -1]
        off, opp = u + v, u - v
        rows = []
        for i, t in enumerate(self.enc.teams):
            rows.append({
                "team_id": t,
                "pace_effect_mean": u[:, i].mean(), "pace_effect_sd": u[:, i].std(),
                "pace_effect_q05": np.quantile(u[:, i], 0.05), "pace_effect_q95": np.quantile(u[:, i], 0.95),
                "off_effect_mean": off[:, i].mean(), "opp_effect_mean": opp[:, i].mean(),
                "share_effect_mean": v[:, i].mean(), "share_effect_sd": v[:, i].std(),
            })
        return pd.DataFrame(rows)


def fit_pace_model(train: pd.DataFrame, cfg: PaceModelConfig) -> PaceModel:
    import arviz as az
    import pymc as pm

    d, enc = build_design(train, cfg)
    if d.y_home is None:
        raise ValueError("training games must all have regulation possession targets")
    model = _build_pymc_model(d, enc, cfg)
    with model:
        idata = pm.sample(draws=cfg.draws, tune=cfg.tune, chains=cfg.chains, target_accept=cfg.target_accept,
                          random_seed=cfg.seed, progressbar=False, compute_convergence_checks=False)
    post = idata["posterior"]
    names = [p for p in PARAMS if p in post]
    draws = {}
    for p in names:
        arr = np.asarray(post[p])
        draws[p] = arr.reshape(arr.shape[0] * arr.shape[1], *arr.shape[2:])
    scalar_names = [p for p in ("alpha", "beta", "beta_game", "sigma_season", "sigma_u", "sigma_v", "sigma_game",
                                "sigma_eps", "sigma_rw", "sigma_w") if p in post]
    summ = az.summary(idata, var_names=scalar_names)
    full = az.summary(idata, var_names=["season", *(["u", "v"] if cfg.team_effects else [])])
    n_div = int(np.asarray(idata["sample_stats"]["diverging"]).sum())
    diagnostics = {
        "n_games": int(len(train)),
        "seasons": enc.seasons,
        "divergences": n_div,
        "max_rhat": float(pd.concat([summ, full])["r_hat"].astype(float).max()),
        "min_ess_bulk": float(pd.concat([summ, full])["ess_bulk"].astype(float).min()),
        "summary": summ.reset_index().rename(columns={"index": "param"}).astype(str).to_dict(orient="records"),
    }
    log.info("pace fit: %d games, divergences=%d, max_rhat=%.3f, min_ess=%.0f",
             len(train), n_div, diagnostics["max_rhat"], diagnostics["min_ess_bulk"])
    return PaceModel(cfg, enc, draws, diagnostics)


def summarize_predictions(model: PaceModel, d: Design, pred: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-game predictive summaries in the interface format."""
    out = d.games[["game_id", "game_date", "season", "home_team_id", "away_team_id"]].copy()
    for key in ("home", "away", "game"):
        x = pred[key]
        out[f"{key}_mean"] = x.mean(axis=0)
        out[f"{key}_sd"] = x.std(axis=0)
        for q in QUANTILES:
            out[f"{key}_q{int(q * 100):02d}"] = np.quantile(x, q, axis=0)
    out["home_expected_lambda"] = np.exp(pred["eta_h"]).mean(axis=0)
    out["away_expected_lambda"] = np.exp(pred["eta_a"]).mean(axis=0)
    return out
