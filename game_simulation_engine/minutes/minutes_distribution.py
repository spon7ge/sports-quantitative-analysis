"""Out-of-sample minute-error distributions for game simulation."""

import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from game_simulation_engine.minutes.minutes_report import BUCKET_EDGES, BUCKET_NAMES
from game_simulation_engine.minutes.rotations_helper import scale_to_total

ROOT = Path(__file__).resolve().parents[2]


# Default off. Replay and live callers turn these on only after a walk-forward
# keep decision. Scale 1.0 and bias 0.0 leave the residual draw unchanged.
MINUTES_SPREAD_SCALE = 1.0
STARTER_MINUTES_BIAS = 0.0
STARTER_MINUTES_CUTOFF = 30.0
MIN_MINUTES_CALIBRATION_GAMES = 200
MAX_MINUTES_SPREAD_SCALE = 1.75


class MinutesDistribution:
    """Sample regulation minutes from walk-forward model residuals."""

    SAVED_PATH = ROOT / "models" / "saved_models" / "xgb_minutes_errors.joblib"
    REQUIRED_COLUMNS = {"game_date", "min", "pred", "starting"}

    def __init__(
        self,
        pools,
        pool_counts,
        as_of,
        n_player_games,
        min_pool_size=30,
        minutes_spread_scale=MINUTES_SPREAD_SCALE,
        starter_minutes_bias=STARTER_MINUTES_BIAS,
    ):
        self.pools = pools
        self.pool_counts = pool_counts
        self.as_of = as_of
        self.n_player_games = n_player_games
        self.min_pool_size = min_pool_size
        self.minutes_spread_scale = float(minutes_spread_scale)
        self.starter_minutes_bias = float(starter_minutes_bias)

    @classmethod
    def from_predictions(cls, rows, min_pool_size=30):
        """Build residual pools from out-of-sample prediction rows."""
        missing = cls.REQUIRED_COLUMNS - set(rows.columns)
        if missing:
            raise ValueError(f"prediction rows missing columns: {sorted(missing)}")
        if min_pool_size < 1:
            raise ValueError("min_pool_size must be positive")

        data = rows.dropna(subset=list(cls.REQUIRED_COLUMNS)).copy()
        if data.empty:
            raise ValueError("no complete prediction rows")
        data["role"] = np.where(data["starting"].astype(bool), "starter", "bench")
        data["bucket"] = pd.cut(
            data["pred"],
            bins=BUCKET_EDGES,
            labels=BUCKET_NAMES,
            right=False,
        ).astype(str)
        data["error"] = data["min"] - data["pred"]

        pools = {}
        pool_counts = {}
        for (role, bucket), group in data.groupby(["role", "bucket"], observed=True):
            values = group["error"].to_numpy(dtype=float)
            pools[(role, bucket)] = values
            pool_counts[f"{role}|{bucket}"] = len(values)
        for bucket, group in data.groupby("bucket", observed=True):
            pools[(None, bucket)] = group["error"].to_numpy(dtype=float)
        for role, group in data.groupby("role", observed=True):
            pools[(role, None)] = group["error"].to_numpy(dtype=float)
        pools[(None, None)] = data["error"].to_numpy(dtype=float)

        return cls(
            pools=pools,
            pool_counts=pool_counts,
            as_of=pd.to_datetime(data["game_date"]).max(),
            n_player_games=len(data),
            min_pool_size=min_pool_size,
        )

    @staticmethod
    def bucket(predicted_minutes):
        """Return the configured bucket for one minute projection."""
        position = np.searchsorted(
            np.asarray(BUCKET_EDGES[1:-1], dtype=float),
            predicted_minutes,
            side="right",
        )
        return BUCKET_NAMES[position]

    def _residual_pool(self, starter, predicted_minutes):
        """Role-bucket residual pool, with fallbacks for sparse cells."""
        role = "starter" if bool(starter) else "bench"
        bucket = self.bucket(predicted_minutes)
        candidates = [
            self.pools.get((role, bucket)),
            self.pools.get((None, bucket)),
            self.pools.get((role, None)),
            self.pools[(None, None)],
        ]
        return next(
            values
            for values in candidates
            if values is not None and len(values) >= self.min_pool_size
        )

    def sample_error(self, starter, predicted_minutes, rng):
        """Draw one residual, with fallbacks for sparse role-bucket cells."""
        pool = self._residual_pool(starter, predicted_minutes)
        error = float(rng.choice(pool))
        scale = float(getattr(self, "minutes_spread_scale", MINUTES_SPREAD_SCALE))
        if scale == 1.0:
            return error
        # Stretch around the pool mean so widening does not invent a new bias.
        center = float(np.mean(pool))
        return center + scale * (error - center)

    def sample(self, rotation, rng, script_sd=0.0):
        """Sample one bounded 240-minute regulation allocation.

        An optional ``play_prob`` column is each player's chance of playing at
        all. The residual pools hold only games a player appeared in, so they
        carry no did-not-play risk of their own.

        ``script_sd`` is the SD, in minutes, of one shared game-script draw per
        team: starters all gain it and the bench loses it, so a blowout moves
        the whole starting five together. Independent residuals cannot do this.
        The default 0 keeps the old behaviour. Fit it with minutes_check.script_check.
        """
        required = {"proj_min", "starter"}
        missing = required - set(rotation.columns)
        if missing:
            raise ValueError(f"rotation missing columns: {sorted(missing)}")
        if not rotation.index.is_unique:
            raise ValueError("rotation player_id index must be unique")
        if len(rotation) < 5:
            raise ValueError("rotation needs at least five players")

        projected = pd.to_numeric(rotation["proj_min"], errors="raise")
        if not np.isfinite(projected).all() or (projected < 0).any():
            raise ValueError("proj_min must contain finite nonnegative values")
        dressed = self._draw_dressed(rotation, rng)
        centers = self._calibrated_projection(rotation, projected)

        errors = [
            self.sample_error(starter, prediction, rng)
            for starter, prediction in zip(rotation["starter"], projected)
        ]
        shift = np.zeros(len(projected))
        if script_sd > 0:
            starter = rotation["starter"].astype(bool).to_numpy()
            bench = ~starter & (projected.to_numpy() > 0)
            if starter.any() and bench.any():
                z = rng.normal(0.0, script_sd)
                shift = np.where(starter, z, 0.0) - np.where(bench, z * starter.sum() / bench.sum(), 0.0)
        sampled = (centers + np.asarray(errors) + shift).clip(lower=0, upper=48)
        caps = None
        if "min_cap" in rotation.columns:
            caps = pd.to_numeric(rotation["min_cap"], errors="coerce")
            sampled = sampled.where(caps.isna(), sampled.clip(upper=caps))
        sampled[~dressed] = 0.0

        if sampled.gt(0).sum() < 5:
            order = projected[dressed].sort_values(ascending=False).index
            for player_id in order:
                if sampled.at[player_id] <= 0:
                    sampled.at[player_id] = 1.0
                if sampled.gt(0).sum() == 5:
                    break

        return scale_to_total(sampled, total=240.0, cap=48.0, caps=caps)

    def summary(self, rotation, n=10_000, seed=None, over=(), script_sd=0.0):
        """Each player's regulation-minute distribution over `n` draws of sample.

        Returns one row per player: projection, mean, sd, 10th/50th/90th
        percentiles and the chance of not playing. Each value in `over` adds a
        ``p_over_<line>`` column, the chance of playing more than that line.
        """
        if n < 1:
            raise ValueError("n must be at least 1")
        rng = np.random.default_rng(seed)
        draws = np.vstack([self.sample(rotation, rng, script_sd).to_numpy() for _ in range(n)])
        p10, p50, p90 = np.percentile(draws, [10, 50, 90], axis=0)
        table = pd.DataFrame(
            {
                "proj_min": rotation["proj_min"].to_numpy(dtype=float),
                "mean": draws.mean(axis=0),
                "sd": draws.std(axis=0),
                "p10": p10,
                "p50": p50,
                "p90": p90,
                "p_dnp": (draws == 0).mean(axis=0),
            },
            index=rotation.index,
        )
        for line in over:
            table[f"p_over_{line}"] = (draws > line).mean(axis=0)
        return table

    def _calibrated_projection(self, rotation, projected):
        """Apply the 30+ starter bias. Residual buckets still use the raw projection."""
        bias = float(getattr(self, "starter_minutes_bias", STARTER_MINUTES_BIAS))
        if bias == 0.0:
            return projected
        starter = rotation["starter"].astype(bool)
        heavy = starter & (projected >= STARTER_MINUTES_CUTOFF)
        adjusted = projected.copy()
        adjusted.loc[heavy] = (adjusted.loc[heavy] + bias).clip(lower=0.0)
        return adjusted

    @staticmethod
    def _draw_dressed(rotation, rng):
        """True for players who play this simulation. Everyone, without play_prob."""
        if "play_prob" not in rotation.columns:
            return pd.Series(True, index=rotation.index)
        play_prob = pd.to_numeric(rotation["play_prob"], errors="raise")
        if not play_prob.between(0, 1).all():
            raise ValueError("play_prob must be between 0 and 1")
        dressed = pd.Series(
            rng.random(len(rotation)) < play_prob.to_numpy(), index=rotation.index
        )
        if dressed.sum() < 5:
            # A team always fields five, so the likeliest scratches suit up.
            likeliest = play_prob[~dressed].sort_values(ascending=False, kind="stable")
            dressed[likeliest.index[: 5 - dressed.sum()]] = True
        return dressed

    def save(self, path=None):
        """Persist the grouped residual artifact."""
        path = self.SAVED_PATH if path is None else Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path=None):
        """Load a persisted residual artifact."""
        path = cls.SAVED_PATH if path is None else Path(path)
        # Saved files name this class under simulator, its package before the rename.
        legacy = "simulator.minutes.minutes_distribution"
        for name in ("simulator", "simulator.minutes"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules[legacy] = sys.modules[__name__]
        artifact = joblib.load(path)
        if not isinstance(artifact, cls):
            raise TypeError(f"{path} does not contain a MinutesDistribution")
        if not hasattr(artifact, "minutes_spread_scale"):
            artifact.minutes_spread_scale = MINUTES_SPREAD_SCALE
        if not hasattr(artifact, "starter_minutes_bias"):
            artifact.starter_minutes_bias = STARTER_MINUTES_BIAS
        return artifact


def fit_minutes_calibration(
    rows,
    before,
    min_player_games=MIN_MINUTES_CALIBRATION_GAMES,
):
    """Fit spread scale and 30+ starter bias from played games before `before`.

    Scale matches residual SD to mean simulated SD. Bias is actual minus
    predicted minutes for players projected at 30 or more. Games on or after
    `before` are ignored. Too few prior games leaves both corrections off.
    """
    if min_player_games < 1:
        raise ValueError("min_player_games must be positive")
    required = {"date", "played", "proj_min", "pred_min", "actual_min", "sd_min"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"calibration rows missing columns: {sorted(missing)}")

    data = rows.copy()
    data["date"] = pd.to_datetime(data["date"])
    prior = data[(data["date"] < pd.Timestamp(before)) & data["played"].astype(bool)]
    n_player_games = int(len(prior))
    fitted = {
        "minutes_spread_scale": 1.0,
        "starter_minutes_bias": 0.0,
        "n_player_games": n_player_games,
        "as_of": None if prior.empty else str(prior["date"].max().date()),
    }
    if n_player_games < min_player_games:
        return fitted

    residual = prior["actual_min"] - prior["pred_min"]
    sim_sd = float(prior["sd_min"].mean())
    resid_sd = float(residual.std(ddof=1))
    if sim_sd > 0 and np.isfinite(resid_sd) and np.isfinite(sim_sd):
        scale = resid_sd / sim_sd
        fitted["minutes_spread_scale"] = float(
            np.clip(scale, 1.0, MAX_MINUTES_SPREAD_SCALE)
        )

    stars = prior[prior["proj_min"] >= STARTER_MINUTES_CUTOFF]
    if not stars.empty:
        fitted["starter_minutes_bias"] = float(
            (stars["actual_min"] - stars["pred_min"]).mean()
        )
    return fitted