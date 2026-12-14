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
    ):
        self.pools = pools
        self.pool_counts = pool_counts
        self.as_of = as_of
        self.n_player_games = n_player_games
        self.min_pool_size = min_pool_size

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

    def sample_error(self, starter, predicted_minutes, rng):
        """Draw one residual, with fallbacks for sparse role-bucket cells."""
        role = "starter" if bool(starter) else "bench"
        bucket = self.bucket(predicted_minutes)
        candidates = [
            self.pools.get((role, bucket)),
            self.pools.get((None, bucket)),
            self.pools.get((role, None)),
            self.pools[(None, None)],
        ]
        pool = next(
            values
            for values in candidates
            if values is not None and len(values) >= self.min_pool_size
        )
        return float(rng.choice(pool))

    def sample(self, rotation, rng):
        """Sample one bounded 240-minute regulation allocation."""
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

        errors = [
            self.sample_error(starter, prediction, rng)
            for starter, prediction in zip(rotation["starter"], projected)
        ]
        sampled = (projected + np.asarray(errors)).clip(lower=0, upper=48)

        if sampled.gt(0).sum() < 5:
            for player_id in projected.sort_values(ascending=False).index:
                if sampled.at[player_id] <= 0:
                    sampled.at[player_id] = 1.0
                if sampled.gt(0).sum() == 5:
                    break

        return scale_to_total(sampled, total=240.0, cap=48.0)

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
        return artifact
