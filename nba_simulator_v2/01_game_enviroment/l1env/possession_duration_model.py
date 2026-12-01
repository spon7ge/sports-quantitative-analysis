"""Model B: gradient-boosted distributional possession-duration model.

Main regime (regulation, possession starts with >= ``end_period_cutoff_s``
left in the period). Candidates:

* ``weibull`` / ``lognormal``: log-location-scale families. On z = log(y),
  a Weibull duration is a minimum-Gumbel and a lognormal is a Gaussian. Two
  LightGBM boosters model the location mu(x) and log-scale s(x). They are
  fitted cyclically (mu | s0 -> s | mu -> mu | s -> s | mu) with custom
  negative-log-likelihood objectives (exact gradients, Fisher-information
  Hessians for s). This is GAMLSS-style distributional boosting.
* ``quantile``: one LightGBM pinball-loss booster per quantile level, with
  monotone rearrangement and documented tails (uniform below q05,
  exponential above q95).

End-of-period regime (start < cutoff): an empirical conditional model of the
fraction of remaining time consumed, by remaining-time bin. It includes a
point mass at 1 (the possession runs out the clock, i.e. censored by the
buzzer).

Targets are clock differences rounded to whole seconds above the last
minute. Integer durations are dequantized with U(-0.5, 0.5) jitter (fixed
seed) in training and evaluation so continuous densities are well defined.
Zero-duration possessions (sub-second, unresolvable) are excluded and their
share reported.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import special, stats

from l1env.config import REGULATION_PERIODS, DurationModelConfig

log = logging.getLogger(__name__)

FEATURES = [
    "start_reason_code", "period", "start_clock", "start_elapsed", "score_margin_start", "offense_is_home",
    "off_pace_ewm", "def_pace_ewm", "off_off_dur_ewm", "def_def_dur_ewm", "league_pace", "game_total",
    "exp_game_pace_simple", "n_poss_so_far", "game_mean_dur_so_far", "off_mean_dur_so_far", "prev_poss_duration",
]
CATEGORICAL = ["start_reason_code"]
GRID = np.round(np.linspace(0.01, 0.99, 99), 4)
_GUMBEL_S_FISHER = np.pi**2 / 6 + (1 - np.euler_gamma) ** 2


def dequantize(y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    is_int = np.isclose(y, np.round(y))
    return np.where(is_int, y + rng.uniform(-0.5, 0.5, size=len(y)), y)


def main_regime_mask(p: pd.DataFrame, cfg: DurationModelConfig) -> pd.Series:
    return (p["period"] <= REGULATION_PERIODS) & (p["start_clock"] >= cfg.end_period_cutoff_s)


def training_rows(p: pd.DataFrame, cfg: DurationModelConfig) -> pd.DataFrame:
    """Valid, completed, main-regime possessions (censored and invalid excluded)."""
    return p[main_regime_mask(p, cfg) & p["duration_valid_flag"]]


# ---------------------------------------------------------------------------
# Log-location-scale families
# ---------------------------------------------------------------------------


class _Family:
    name: str

    def nll_z(self, z, mu, s): ...
    def grad_mu(self, z, mu, s): ...
    def grad_s(self, z, mu, s): ...
    def cdf(self, y, mu, s): ...
    def ppf(self, p, mu, s): ...
    def mean_sd(self, mu, s): ...


class Weibull(_Family):
    name = "weibull"

    def nll_z(self, z, mu, s):
        e = (z - mu) * np.exp(-s)
        return s - e + np.exp(e)

    def grad_mu(self, z, mu, s):
        sig = np.exp(s)
        e = (z - mu) / sig
        return (1 - np.exp(e)) / sig, np.exp(e) / sig**2

    def grad_s(self, z, mu, s):
        e = (z - mu) * np.exp(-s)
        return 1 + e - e * np.exp(e), np.full_like(z, _GUMBEL_S_FISHER)

    def cdf(self, y, mu, s):
        return -np.expm1(-np.exp((np.log(y) - mu) * np.exp(-s)))

    def ppf(self, p, mu, s):
        return np.exp(mu + np.exp(s) * np.log(-np.log1p(-p)))

    def mean_sd(self, mu, s):
        lam, k = np.exp(mu), np.exp(-s)
        g1, g2 = special.gamma(1 + 1 / k), special.gamma(1 + 2 / k)
        return lam * g1, lam * np.sqrt(np.maximum(g2 - g1**2, 0))


class LogNormal(_Family):
    name = "lognormal"

    def nll_z(self, z, mu, s):
        e = (z - mu) * np.exp(-s)
        return s + 0.5 * e**2 + 0.5 * np.log(2 * np.pi)

    def grad_mu(self, z, mu, s):
        sig = np.exp(s)
        return -(z - mu) / sig**2, 1 / sig**2

    def grad_s(self, z, mu, s):
        e = (z - mu) * np.exp(-s)
        return 1 - e**2, np.full_like(z, 2.0)

    def cdf(self, y, mu, s):
        return stats.norm.cdf((np.log(y) - mu) * np.exp(-s))

    def ppf(self, p, mu, s):
        return np.exp(mu + np.exp(s) * stats.norm.ppf(p))

    def mean_sd(self, mu, s):
        sig2 = np.exp(2 * s)
        mean = np.exp(mu + sig2 / 2)
        return mean, mean * np.sqrt(np.expm1(sig2))


FAMILIES = {"weibull": Weibull(), "lognormal": LogNormal()}


def _fit_global(family: _Family, z: np.ndarray) -> tuple[float, float]:
    if family.name == "lognormal":
        return float(z.mean()), float(np.log(z.std()))
    c, _, scale = stats.weibull_min.fit(np.exp(z), floc=0)
    return float(np.log(scale)), float(np.log(1 / c))


def _boost(
    X: pd.DataFrame, Xv: pd.DataFrame, init: np.ndarray, init_v: np.ndarray, grad_fn, loss_fn,
    cfg: DurationModelConfig, num_round: int | None = None,
) -> lgb.Booster:
    """One booster with a custom objective; early stopping on validation NLL."""
    params = {**cfg.lgb_params, "objective": lambda preds, ds: grad_fn(preds + init), "seed": cfg.seed}
    train = lgb.Dataset(X, free_raw_data=False, categorical_feature=CATEGORICAL)
    valid = lgb.Dataset(Xv, reference=train, categorical_feature=CATEGORICAL)

    def feval(preds, ds):
        if len(preds) == len(init_v):
            return "nll", float(loss_fn(preds + init_v, valid=True)), False
        return "nll", float(loss_fn(preds + init, valid=False)), False

    rounds = num_round or cfg.num_boost_round
    callbacks = [] if num_round else [lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)]
    booster = lgb.train(params, train, rounds, valid_sets=[] if num_round else [valid], feval=feval,
                        callbacks=callbacks)
    return booster


@dataclass
class LocScaleModel:
    family_name: str
    cfg: DurationModelConfig
    mu0: float = 0.0
    s0: float = 0.0
    mu_booster: lgb.Booster | None = None
    s_booster: lgb.Booster | None = None
    history: list = field(default_factory=list)

    @property
    def family(self) -> _Family:
        return FAMILIES[self.family_name]

    def fit(self, X: pd.DataFrame, y: np.ndarray, Xv: pd.DataFrame, yv: np.ndarray, cycles: int = 2) -> LocScaleModel:
        fam = self.family
        z, zv = np.log(y), np.log(yv)
        self.mu0, self.s0 = _fit_global(fam, z)
        mu, muv = np.full(len(z), self.mu0), np.full(len(zv), self.mu0)
        s, sv = np.full(len(z), self.s0), np.full(len(zv), self.s0)
        for cycle in range(cycles):
            s_fix, sv_fix = s.copy(), sv.copy()
            self.mu_booster = _boost(
                X, Xv, np.full(len(z), self.mu0), np.full(len(zv), self.mu0),
                lambda m, s_fix=s_fix: fam.grad_mu(z, m, s_fix),
                lambda m, valid, s_fix=s_fix, sv_fix=sv_fix: (
                    fam.nll_z(zv, m, sv_fix) if valid else fam.nll_z(z, m, s_fix)).mean(),
                self.cfg,
            )
            mu = self.mu0 + self.mu_booster.predict(X, raw_score=True)
            muv = self.mu0 + self.mu_booster.predict(Xv, raw_score=True)
            mu_fix, muv_fix = mu.copy(), muv.copy()
            self.s_booster = _boost(
                X, Xv, np.full(len(z), self.s0), np.full(len(zv), self.s0),
                lambda s_, mu_fix=mu_fix: fam.grad_s(z, mu_fix, s_),
                lambda s_, valid, mu_fix=mu_fix, muv_fix=muv_fix: (
                    fam.nll_z(zv, muv_fix, s_) if valid else fam.nll_z(z, mu_fix, s_)).mean(),
                self.cfg,
            )
            s = self.s0 + self.s_booster.predict(X, raw_score=True)
            sv = self.s0 + self.s_booster.predict(Xv, raw_score=True)
            val_nll = float((fam.nll_z(zv, muv, sv) + zv).mean())
            self.history.append({"cycle": cycle, "mu_iter": self.mu_booster.best_iteration,
                                 "s_iter": self.s_booster.best_iteration, "valid_nll_y": val_nll})
            log.info("%s cycle %d: mu_iter=%d s_iter=%d valid NLL(y)=%.4f", fam.name, cycle,
                     self.mu_booster.best_iteration, self.s_booster.best_iteration, val_nll)
        return self

    def params(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu = self.mu0 + self.mu_booster.predict(X, raw_score=True, num_iteration=self.mu_booster.best_iteration)
        s = self.s0 + self.s_booster.predict(X, raw_score=True, num_iteration=self.s_booster.best_iteration)
        return mu, s

    def predict_dist(self, X: pd.DataFrame) -> ParametricDist:
        mu, s = self.params(X)
        return ParametricDist(self.family, mu, s)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.mu_booster.save_model(str(directory / f"{self.family_name}_mu.txt"))
        self.s_booster.save_model(str(directory / f"{self.family_name}_s.txt"))
        (directory / f"{self.family_name}_meta.json").write_text(json.dumps(
            {"family": self.family_name, "mu0": self.mu0, "s0": self.s0, "history": self.history,
             "mu_best_iteration": self.mu_booster.best_iteration,
             "s_best_iteration": self.s_booster.best_iteration}, indent=2))

    @classmethod
    def load(cls, directory: Path, family_name: str, cfg: DurationModelConfig) -> LocScaleModel:
        meta = json.loads((directory / f"{family_name}_meta.json").read_text())
        m = cls(family_name, cfg, meta["mu0"], meta["s0"], history=meta["history"])
        m.mu_booster = lgb.Booster(model_file=str(directory / f"{family_name}_mu.txt"))
        m.s_booster = lgb.Booster(model_file=str(directory / f"{family_name}_s.txt"))
        m.mu_booster.best_iteration = meta["mu_best_iteration"]
        m.s_booster.best_iteration = meta["s_best_iteration"]
        return m


@dataclass
class ParametricDist:
    family: _Family
    mu: np.ndarray
    s: np.ndarray

    def mean_sd(self) -> tuple[np.ndarray, np.ndarray]:
        return self.family.mean_sd(self.mu, self.s)

    def quantiles(self, levels: np.ndarray) -> np.ndarray:
        return np.column_stack([self.family.ppf(p, self.mu, self.s) for p in levels])

    def cdf(self, y: np.ndarray) -> np.ndarray:
        return self.family.cdf(y, self.mu, self.s)

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        z = np.log(y)
        return -(self.family.nll_z(z, self.mu, self.s) + z)

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        u = rng.uniform(size=(len(self.mu), size))
        return self.family.ppf(u, self.mu[:, None], self.s[:, None])


# ---------------------------------------------------------------------------
# Quantile-grid distributions (quantile boosting and empirical baselines)
# ---------------------------------------------------------------------------


@dataclass
class QuantileGridDist:
    """Distribution defined by monotone quantiles at ``levels``.

    Linear interpolation inside [levels[0], levels[-1]]; uniform lower tail on
    [0, q_first]; exponential upper tail beyond q_last with scale set by the
    spacing of the two highest quantiles.
    """

    levels: np.ndarray
    q: np.ndarray

    def __post_init__(self) -> None:
        self.q = np.maximum(np.sort(self.q, axis=1), 1e-3)
        p_hi, p_hi2 = self.levels[-1], self.levels[-2]
        gap = np.maximum(self.q[:, -1] - self.q[:, -2], 1e-3)
        self.theta = gap / np.log((1 - p_hi2) / (1 - p_hi))

    def ppf_grid(self, levels: np.ndarray) -> np.ndarray:
        out = np.empty((self.q.shape[0], len(levels)))
        lo, hi = self.levels[0], self.levels[-1]
        for k, p in enumerate(levels):
            if p < lo:
                out[:, k] = self.q[:, 0] * p / lo
            elif p > hi:
                out[:, k] = self.q[:, -1] + self.theta * np.log((1 - hi) / (1 - p))
            else:
                j = min(np.searchsorted(self.levels, p, side="right") - 1, len(self.levels) - 2)
                w = (p - self.levels[j]) / (self.levels[j + 1] - self.levels[j])
                out[:, k] = (1 - w) * self.q[:, j] + w * self.q[:, j + 1]
        return out

    quantiles = ppf_grid

    def cdf(self, y: np.ndarray) -> np.ndarray:
        lo, hi = self.levels[0], self.levels[-1]
        out = np.empty(len(y))
        below = y < self.q[:, 0]
        above = y > self.q[:, -1]
        out[below] = lo * y[below] / self.q[below, 0]
        out[above] = 1 - (1 - hi) * np.exp(-(y[above] - self.q[above, -1]) / self.theta[above])
        mid = ~(below | above)
        qm, ym = self.q[mid], y[mid]
        j = np.clip((qm <= ym[:, None]).sum(axis=1) - 1, 0, len(self.levels) - 2)
        rows = np.arange(len(ym))
        q0, q1 = qm[rows, j], qm[rows, j + 1]
        w = np.where(q1 > q0, (ym - q0) / np.maximum(q1 - q0, 1e-9), 0.0)
        out[mid] = self.levels[j] + w * (self.levels[j + 1] - self.levels[j])
        return np.clip(out, 0, 1)

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        lo, hi = self.levels[0], self.levels[-1]
        dens = np.empty(len(y))
        below = y < self.q[:, 0]
        above = y > self.q[:, -1]
        dens[below] = lo / self.q[below, 0]
        dens[above] = (1 - hi) / self.theta[above] * np.exp(-(y[above] - self.q[above, -1]) / self.theta[above])
        mid = ~(below | above)
        qm, ym = self.q[mid], y[mid]
        j = np.clip((qm <= ym[:, None]).sum(axis=1) - 1, 0, len(self.levels) - 2)
        rows = np.arange(len(ym))
        width = np.maximum(qm[rows, j + 1] - qm[rows, j], 1e-3)
        dens[mid] = (self.levels[j + 1] - self.levels[j]) / width
        return np.log(np.maximum(dens, 1e-12))

    def mean_sd(self, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
        """Moments by averaging the quantile function over a fine grid."""
        fine = np.linspace(0.0025, 0.9975, 200)
        means, sds = [], []
        for start in range(0, self.q.shape[0], chunk):
            part = QuantileGridDist(self.levels, self.q[start:start + chunk])
            qs = part.ppf_grid(fine)
            means.append(qs.mean(axis=1))
            sds.append(qs.std(axis=1))
        return np.concatenate(means), np.concatenate(sds)

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        u = np.sort(rng.uniform(size=size))
        return self.ppf_grid(u)


@dataclass
class QuantileBoostModel:
    cfg: DurationModelConfig
    boosters: dict = field(default_factory=dict)

    def fit(self, X, y, Xv, yv) -> QuantileBoostModel:
        for tau in self.cfg.quantiles:
            params = {**self.cfg.lgb_params, "objective": "quantile", "alpha": tau, "seed": self.cfg.seed}
            tr = lgb.Dataset(X, y, categorical_feature=CATEGORICAL)
            va = lgb.Dataset(Xv, yv, reference=tr, categorical_feature=CATEGORICAL)
            b = lgb.train(params, tr, self.cfg.num_boost_round, valid_sets=[va],
                          callbacks=[lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False)])
            self.boosters[tau] = b
            log.info("quantile %.2f: best_iter=%d", tau, b.best_iteration)
        return self

    def predict_dist(self, X) -> QuantileGridDist:
        levels = np.array(self.cfg.quantiles)
        q = np.column_stack([self.boosters[t].predict(X, num_iteration=self.boosters[t].best_iteration)
                             for t in self.cfg.quantiles])
        return QuantileGridDist(levels, q)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for tau, b in self.boosters.items():
            b.save_model(str(directory / f"quantile_{tau:.2f}.txt"), num_iteration=b.best_iteration)

    @classmethod
    def load(cls, directory: Path, cfg: DurationModelConfig) -> QuantileBoostModel:
        m = cls(cfg)
        for tau in cfg.quantiles:
            b = lgb.Booster(model_file=str(directory / f"quantile_{tau:.2f}.txt"))
            b.best_iteration = 0  # saved model is already truncated; 0 means "all trees"
            m.boosters[tau] = b
        return m


def empirical_grid(values: np.ndarray, n: int) -> QuantileGridDist:
    levels = GRID
    q = np.quantile(values, levels)
    return QuantileGridDist(levels, np.tile(q, (n, 1)))


def grouped_empirical_grid(train_groups: pd.Series, train_y: np.ndarray, test_groups: pd.Series) -> QuantileGridDist:
    """Empirical quantiles per group, falling back to the global distribution."""
    levels = GRID
    glob = np.quantile(train_y, levels)
    table = pd.DataFrame({"g": train_groups.to_numpy(), "y": train_y}).groupby("g")["y"].apply(
        lambda s: np.quantile(s, levels))
    q = np.vstack([table.get(g, glob) for g in test_groups.to_numpy()])
    return QuantileGridDist(levels, q)


@dataclass
class PointPlusResidual:
    """LightGBM L2 point forecast with homoscedastic empirical residuals."""

    cfg: DurationModelConfig
    booster: lgb.Booster | None = None
    resid_q: np.ndarray | None = None

    def fit(self, X, y, Xv, yv) -> PointPlusResidual:
        params = {**self.cfg.lgb_params, "objective": "regression", "seed": self.cfg.seed}
        tr = lgb.Dataset(X, y, categorical_feature=CATEGORICAL)
        va = lgb.Dataset(Xv, yv, reference=tr, categorical_feature=CATEGORICAL)
        self.booster = lgb.train(params, tr, self.cfg.num_boost_round, valid_sets=[va],
                                 callbacks=[lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False)])
        self.resid_q = np.quantile(y - self.booster.predict(X, num_iteration=self.booster.best_iteration), GRID)
        return self

    def point(self, X) -> np.ndarray:
        return self.booster.predict(X, num_iteration=self.booster.best_iteration)

    def predict_dist(self, X) -> QuantileGridDist:
        return QuantileGridDist(GRID, self.point(X)[:, None] + self.resid_q[None, :])


# ---------------------------------------------------------------------------
# End-of-period regime
# ---------------------------------------------------------------------------

EOP_BINS = (0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 18.0, 24.0, 30.0, 36.0)


@dataclass
class EndOfPeriodModel:
    """Empirical distribution of the share of remaining time a possession uses."""

    fractions: dict[int, np.ndarray] = field(default_factory=dict)
    bins: tuple[float, ...] = EOP_BINS

    def _bin(self, clock: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(clock, self.bins) - 1, 0, len(self.bins) - 2)

    def fit(self, p: pd.DataFrame, cutoff: float) -> EndOfPeriodModel:
        rows = p[(p["period"] <= REGULATION_PERIODS) & (p["start_clock"] < cutoff) & (p["start_clock"] > 0)
                 & ~p["change_inferred"]]
        frac = np.clip(rows["duration_s"].to_numpy() / rows["start_clock"].to_numpy(), 0, 1)
        b = self._bin(rows["start_clock"].to_numpy())
        self.fractions = {int(k): np.sort(frac[b == k]) for k in np.unique(b)}
        return self

    def quantiles(self, clock: np.ndarray, levels: np.ndarray) -> np.ndarray:
        b = self._bin(clock)
        q = np.vstack([np.quantile(self.fractions[int(k)], levels) for k in b])
        return q * clock[:, None]

    def sample(self, clock: float, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        f = self.fractions[int(self._bin(np.array([clock]))[0])]
        return rng.choice(f, size=size) * clock

    def p_runs_out(self, clock: np.ndarray) -> np.ndarray:
        return np.array([np.mean(self.fractions[int(k)] >= 1.0) for k in self._bin(clock)])

    def to_json(self) -> dict:
        return {"bins": list(self.bins), "fractions": {str(k): v.round(4).tolist() for k, v in self.fractions.items()}}

    @classmethod
    def from_json(cls, d: dict) -> EndOfPeriodModel:
        return cls({int(k): np.array(v) for k, v in d["fractions"].items()}, tuple(d["bins"]))
