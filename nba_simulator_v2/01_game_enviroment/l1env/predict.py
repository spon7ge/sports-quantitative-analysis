"""Inference interfaces for Layer 1 (training lives in ``train_final.py``).

Pregame features for a new game are built with the same code that built the
training features: two placeholder team-game rows dated ``game_date`` are
appended to the history strictly before that date, and the shifted rolling
features of those rows are read off. This guarantees train/serve parity and
that no information from ``game_date`` or later is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from l1env.build_pregame_features import START_REASONS, features_from_team_game
from l1env.config import PERIOD_SECONDS, REGULATION_PERIODS, DurationModelConfig, FeatureConfig, Paths
from l1env.pace_model import QUANTILES as PACE_QUANTILES
from l1env.pace_model import PaceModel, build_design
from l1env.possession_duration_model import FEATURES, EndOfPeriodModel, LocScaleModel, QuantileBoostModel
from l1env.reconstruct_possessions import elapsed_seconds

PENDING_GAME_ID = "PENDING"
DURATION_QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def season_of(date) -> str:
    """NBA season label ('2025-26') for a date; seasons start in October."""
    stamp = pd.Timestamp(date)
    start = stamp.year if stamp.month >= 8 else stamp.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def build_matchup_features(
    team_game_history: pd.DataFrame,
    home_team_id: int,
    away_team_id: int,
    game_date,
    neutral_site: bool = False,
    game_total: float = np.nan,
    home_spread: float = np.nan,
    cfg: FeatureConfig | None = None,
) -> pd.Series:
    """Pregame feature row for one game, using only games before ``game_date``.

    ``team_game_history`` is ``fact_team_game`` with ``off_dur``/``def_dur``
    attached (``attach_team_durations``). ``game_total`` and ``home_spread``
    are optional pregame market lines.
    """
    home_team_id = int(home_team_id)
    away_team_id = int(away_team_id)
    if home_team_id == away_team_id:
        raise ValueError("home and away team must differ")
    date = pd.Timestamp(game_date)
    hist = team_game_history.copy()
    hist["game_date"] = pd.to_datetime(hist["game_date"])
    hist["team_id"] = hist["team_id"].astype(int)
    for team_id in (home_team_id, away_team_id):
        prior = hist[hist["team_id"].eq(team_id) & hist["game_date"].lt(date)]
        if prior.empty:
            raise ValueError(f"team {team_id} has no games before {date.date()}")
    past = hist[hist["game_date"].lt(date)]
    shared = {
        "game_id": PENDING_GAME_ID,
        "game_date": date,
        "season": season_of(date),
        "neutral_site": bool(neutral_site),
        "game_total": float(game_total),
        "home_spread": float(home_spread),
        "has_pbp": False,
        "pbp_poss_regulation": np.nan,
        "went_overtime": False,
    }
    pending = pd.DataFrame(
        [
            {**shared, "team_id": home_team_id, "opponent_id": away_team_id, "home_away": "home"},
            {**shared, "team_id": away_team_id, "opponent_id": home_team_id, "home_away": "away"},
        ]
    )
    combined = pd.concat([past, pending], ignore_index=True)
    _team_features, feats = features_from_team_game(combined, cfg)
    row = feats.loc[feats["game_id"].eq(PENDING_GAME_ID)]
    if len(row) != 1:
        raise RuntimeError(f"expected one pending feature row, got {len(row)}")
    return row.iloc[0]


@dataclass
class Environment:
    """Loaded Layer 1 artifacts."""

    pace: PaceModel
    duration: LocScaleModel | QuantileBoostModel
    duration_model_name: str
    eop: EndOfPeriodModel
    duration_cfg: DurationModelConfig
    team_game_history: pd.DataFrame

    @classmethod
    def load(cls, paths: Paths | None = None) -> Environment:
        if not paths:
            paths = Paths()
        root = paths.models
        pace = PaceModel.load(root / "pace")
        meta = json.loads((root / "duration" / "selection.json").read_text())
        cfg = DurationModelConfig()
        name = meta["model"]
        if name in ("weibull", "lognormal"):
            duration = LocScaleModel.load(root / "duration", name, cfg)
        elif name == "quantile":
            duration = QuantileBoostModel.load(root / "duration", cfg)
        else:
            raise ValueError(f"unsupported duration model in selection.json: {name}")
        eop = EndOfPeriodModel.from_json(json.loads((root / "duration" / "end_of_period.json").read_text()))
        history = pd.read_parquet(paths.tables / "team_game_with_durations.parquet")
        return cls(pace, duration, name, eop, cfg, history)

    def predict_game_pace(
        self,
        home_team_id: int,
        away_team_id: int,
        game_date,
        pregame_features: pd.Series | dict | None = None,
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> dict:
        """Predictive distribution of regulation possessions for one game.

        ``pregame_features`` is a row from ``build_matchup_features`` (or
        ``features_pregame``); if omitted it is built from history before
        ``game_date``. Draws are joint (home, away) so a simulator can use a
        coherent possession structure; ``game`` is their mean.
        """
        home_team_id = int(home_team_id)
        away_team_id = int(away_team_id)
        if pregame_features is None:
            features = build_matchup_features(self.team_game_history, home_team_id, away_team_id, game_date)
        else:
            features = pd.Series(pregame_features)
        if int(features["home_team_id"]) != home_team_id or int(features["away_team_id"]) != away_team_id:
            raise ValueError("pregame_features do not match the requested teams")
        if pd.Timestamp(features["game_date"]).normalize() != pd.Timestamp(game_date).normalize():
            raise ValueError("pregame_features were built for a different date")
        frame = features.to_frame().T.infer_objects()
        frame = frame.drop(columns=[column for column in frame.columns if str(column).startswith("target_")])
        design, _encoding = build_design(frame, self.pace.cfg, self.pace.enc)
        predicted = self.pace.predictive_draws(design, seed=seed)
        rng = np.random.default_rng(seed)
        draw_count = int(predicted["home"].shape[0])
        chosen = rng.choice(draw_count, size=n_samples, replace=True)
        out = {
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "game_date": str(pd.Timestamp(game_date).date()),
        }
        samples = {}
        for key in ("home", "away", "game"):
            values = np.asarray(predicted[key])[chosen]
            values = values.reshape(n_samples, -1)[:, 0]
            samples[key] = values
            out[f"expected_{key}_possessions"] = float(values.mean())
            out[f"expected_{key}_sd"] = float(values.std())
            out[f"expected_{key}_quantiles"] = {float(q): float(np.quantile(values, q)) for q in PACE_QUANTILES}
        out["samples"] = {key: samples[key] for key in ("home", "away")}
        for label, eta_key in (("home", "eta_h"), ("away", "eta_a")):
            eta = np.asarray(predicted[eta_key])[chosen].reshape(n_samples, -1)[:, 0]
            out[eta_key] = eta
            out[f"expected_{label}_lambda"] = float(np.exp(eta).mean())
        return out

    def duration_features(
        self,
        offensive_team_id: int,
        defensive_team_id: int,
        period: int,
        clock: float,
        game_state: dict,
        pregame_features: pd.Series | dict,
    ) -> pd.DataFrame:
        """One-row feature frame in the training schema (``FEATURES``)."""
        features = pd.Series(pregame_features)
        offensive_team_id = int(offensive_team_id)
        defensive_team_id = int(defensive_team_id)
        home = int(features["home_team_id"])
        away = int(features["away_team_id"])
        if {offensive_team_id, defensive_team_id} != {home, away}:
            raise ValueError("offensive/defensive teams do not match pregame_features")
        reason = game_state.get("start_reason")
        if reason not in START_REASONS:
            raise ValueError(f"game_state['start_reason'] must be one of {START_REASONS}, got {reason}")
        offense_is_home = offensive_team_id == home
        prefix = "home" if offense_is_home else "away"
        other = "away" if offense_is_home else "home"
        row = {
            "start_reason_code": START_REASONS.index(reason),
            "period": int(period),
            "start_clock": float(clock),
            "start_elapsed": float(elapsed_seconds(int(period), float(clock))),
            "score_margin_start": float(game_state.get("score_margin", 0.0)),
            "offense_is_home": float(offense_is_home),
            "off_pace_ewm": float(features[f"{prefix}_pace_ewm"]),
            "def_pace_ewm": float(features[f"{other}_pace_ewm"]),
            "off_off_dur_ewm": float(features[f"{prefix}_off_dur_ewm"]),
            "def_def_dur_ewm": float(features[f"{other}_def_dur_ewm"]),
            "league_pace": float(features["league_pace"]),
            "game_total": float(features["game_total"]),
            "exp_game_pace_simple": float(features["exp_game_pace_simple"]) if "exp_game_pace_simple" in features else np.nan,
            "n_poss_so_far": float(game_state.get("n_poss_so_far", 0)),
            "game_mean_dur_so_far": game_state.get("game_mean_dur_so_far", np.nan),
            "off_mean_dur_so_far": game_state.get("off_mean_dur_so_far", np.nan),
            "prev_poss_duration": game_state.get("prev_poss_duration", np.nan),
        }
        return pd.DataFrame([{name: row.get(name, np.nan) for name in FEATURES}]).astype(float)

    def predict_possession_duration(
        self,
        offensive_team_id: int,
        defensive_team_id: int,
        period: int,
        clock: float,
        game_state: dict,
        pregame_features: pd.Series | dict,
        n_samples: int = 0,
        seed: int | None = None,
    ) -> dict:
        """Distribution of the duration (seconds) of a possession starting now.

        ``clock`` is seconds remaining in the period. Overtime is out of Layer 1
        scope and raises. Possessions starting with fewer than
        ``end_period_cutoff_s`` seconds left use the end-of-period model.
        """
        if not 1 <= int(period) <= REGULATION_PERIODS:
            raise ValueError(f"period must be 1..{REGULATION_PERIODS}; overtime is out of Layer 1 scope")
        if not 0 < float(clock) <= PERIOD_SECONDS:
            raise ValueError(f"clock must be in (0, {PERIOD_SECONDS}]")
        if float(clock) < self.duration_cfg.end_period_cutoff_s:
            fractions = self.eop.fractions(int(period), float(clock))
            return {
                "regime": "end_of_period",
                "mean": float(fractions.mean()) if hasattr(fractions, "mean") else float(np.mean(fractions)),
                "sd": float(np.std(fractions)),
                "p_runs_out_clock": 1.0,
                "quantiles": {},
                "samples": np.asarray(fractions),
            }
        frame = self.duration_features(offensive_team_id, defensive_team_id, period, clock, game_state, pregame_features)
        dist = self.duration.predict_dist(frame)
        mean, sd = dist.mean_sd()
        return {
            "regime": "main",
            "model": self.duration_model_name,
            "mean": float(np.asarray(mean).reshape(-1)[0]),
            "sd": float(np.asarray(sd).reshape(-1)[0]),
            "quantiles": {float(q): float(np.asarray(dist.quantiles([q])).reshape(-1)[0]) for q in DURATION_QUANTILES},
            "samples": dist.sample(np.random.default_rng(seed if seed is not None else self.duration_cfg.seed), n_samples) if n_samples else np.empty(0),
        }


_ENV: Environment | None = None


def _env() -> Environment:
    global _ENV
    if _ENV is None:
        _ENV = Environment.load()
    return _ENV


def predict_game_pace(home_team_id, away_team_id, game_date, pregame_features=None, **kw):
    """Spec interface; loads artifacts from ``artifacts/models`` on first use."""
    return _env().predict_game_pace(home_team_id, away_team_id, game_date, pregame_features, **kw)


def predict_possession_duration(offensive_team_id, defensive_team_id, period, clock, game_state, pregame_features, **kw):
    """Spec interface; loads artifacts from ``artifacts/models`` on first use."""
    return _env().predict_possession_duration(
        offensive_team_id, defensive_team_id, period, clock, game_state, pregame_features, **kw
    )


def save_selection(directory: Path, model: str, reason: str, rule_choice) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {"model": model, "reason": reason, "pre_declared_rule_choice": rule_choice}
    (directory / "selection.json").write_text(json.dumps(meta, indent=2))
