"""Box-score inputs, baseline features, and the staged feature sets.

Rolling stats use the player's earlier appearances only (any team). Tonight's
starter flag, spread, total, venue, and schedule are the same-game inputs; a
live row fills the starter flag from the confirmed or projected lineup.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from minutes_gbm.availability import AVAILABILITY_FEATURES
from minutes_gbm.config import REST_CAP_DAYS, box_file

BASE_FEATURES: tuple[str, ...] = (
    "min_last",
    "min_mean_3",
    "min_mean_5",
    "min_mean_10",
    "min_mean_20",
    "min_ewm_5",
    "min_std_10",
    "min_season_mean",
    "season_apps",
    "starter",
    "start_rate_10",
    "days_rest",
    "team_rest",
    "is_b2b",
    "is_home",
    "spread",
    "abs_spread",
    "game_total",
    "foul_rate_10",
    "opp_pace_10",
    "team_pace_10",
)

BLOWOUT_FEATURES: tuple[str, ...] = (
    "p_blowout_spread",
    "exp_garbage_min_spread",
    "team_blowout_rate",
    "team_pull_rate",
    "player_garbage_share",
    "player_garbage_gap",
    "player_garbage_exposure_min",
    "expected_garbage_loss",
)

FAMILIES: dict[str, tuple[str, ...]] = {
    "availability": AVAILABILITY_FEATURES,
    "blowout": BLOWOUT_FEATURES,
}


def stage_features(stage: str) -> tuple[str, ...]:
    """Features for a stage name such as `baseline+availability+blowout`."""
    parts = stage.split("+")
    if parts[0] != "baseline" or any(part not in FAMILIES for part in parts[1:]):
        raise ValueError(f"unknown stage {stage!r}")
    features = list(BASE_FEATURES)
    for family in parts[1:]:
        features += FAMILIES[family]
    return tuple(features)

_POS_GROUP = {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F", "C": "C"}
_BOX_COLUMNS = (
    "season_year",
    "game_id",
    "game_date",
    "team_id",
    "opp_team_id",
    "player_id",
    "player_name",
    "min_sec",
    "min",
    "start_position",
    "pf",
    "usg_pct",
    "pos",
    "matchup",
    "player_team_spread",
    "game_total",
    "team_poss",
)


def games_on_or_before(frame: pd.DataFrame, through) -> pd.DataFrame:
    """Rows whose game_date is on or before `through`. The slate date stays out of the fit."""
    cutoff = pd.Timestamp(through)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("America/New_York").tz_localize(None)
    cutoff = cutoff.normalize()
    dates = pd.to_datetime(frame["game_date"]).dt.normalize()
    return frame.loc[dates.le(cutoff)].copy()


def load_box(seasons: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for season in seasons:
        path = box_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing box score for {season}: {path}")
        frames.append(pd.read_parquet(path, columns=list(_BOX_COLUMNS)))
    return normalize_box(pd.concat(frames, ignore_index=True))


def _clock_minutes(min_sec: pd.Series, decimal: pd.Series) -> pd.Series:
    parts = min_sec.astype("string").str.strip().str.extract(r"^(\d+):(\d{1,2})$")
    minutes = pd.to_numeric(parts[0], errors="coerce") + pd.to_numeric(parts[1], errors="coerce") / 60.0
    return minutes.where(minutes.notna(), pd.to_numeric(decimal, errors="coerce"))


def normalize_box(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per player appearance, keyed (game_id, team_id, player_id)."""
    frame = pd.DataFrame(
        {
            "season": raw["season_year"].astype(str),
            "game_id": raw["game_id"].astype(str),
            "game_date": pd.to_datetime(raw["game_date"]).dt.normalize(),
            "team_id": pd.to_numeric(raw["team_id"], errors="raise").astype(int),
            "opp_team_id": pd.to_numeric(raw["opp_team_id"], errors="coerce").astype("Int64"),
            "player_id": pd.to_numeric(raw["player_id"], errors="raise").astype(int),
            "player_name": raw["player_name"].astype(str),
            "minutes": _clock_minutes(raw["min_sec"], raw["min"]),
            "starter": raw["start_position"].fillna("").astype(str).str.strip().ne(""),
            "pf": pd.to_numeric(raw["pf"], errors="coerce"),
            "usg_pct": pd.to_numeric(raw["usg_pct"], errors="coerce"),
            "pos_group": raw["pos"].map(_POS_GROUP),
            "is_home": raw["matchup"].astype(str).str.contains("vs", regex=False).astype(float),
            "player_team_spread": pd.to_numeric(raw["player_team_spread"], errors="coerce"),
            "game_total": pd.to_numeric(raw["game_total"], errors="coerce"),
            "team_poss": pd.to_numeric(raw["team_poss"], errors="coerce"),
        }
    )
    frame = frame[frame["minutes"].between(0, 70)]
    frame = frame.drop_duplicates(["game_id", "team_id", "player_id"], keep="first")
    return frame.sort_values(["game_date", "game_id", "team_id", "player_id"], kind="mergesort").reset_index(drop=True)


def _lagged(grouped, column: str, window: int, stat: str) -> pd.Series:
    def apply(series: pd.Series) -> pd.Series:
        roller = series.shift(1).rolling(window, min_periods=2 if stat == "std" else 1)
        return getattr(roller, stat)()

    return grouped[column].transform(apply)


def team_schedule(box: pd.DataFrame) -> pd.DataFrame:
    """Team rest, back-to-backs, and pre-game rolling possessions for each team-game."""
    games = (
        box.groupby(["team_id", "game_id"], sort=False)
        .agg(game_date=("game_date", "min"), opp_team_id=("opp_team_id", "first"), team_poss=("team_poss", "first"))
        .reset_index()
        .sort_values(["team_id", "game_date", "game_id"], kind="mergesort")
    )
    grouped = games.groupby("team_id", sort=False)
    raw_rest = grouped["game_date"].diff().dt.days.astype(float)
    games["team_rest"] = raw_rest.clip(upper=REST_CAP_DAYS)
    games["is_b2b"] = raw_rest.le(1).astype(float)
    games["team_pace_10"] = grouped["team_poss"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    opponent = games[["team_id", "game_id", "team_pace_10"]].rename(columns={"team_id": "opp_team_id", "team_pace_10": "opp_pace_10"})
    games["opp_team_id"] = games["opp_team_id"].astype("Int64")
    opponent["opp_team_id"] = opponent["opp_team_id"].astype("Int64")
    games = games.merge(opponent, on=["opp_team_id", "game_id"], how="left")
    return games[["team_id", "game_id", "team_rest", "is_b2b", "team_pace_10", "opp_pace_10"]]


def base_features(box: pd.DataFrame) -> pd.DataFrame:
    """Baseline features for every box row. Rows with NaN minutes are live targets."""
    ordered = box.sort_values(["player_id", "game_date", "game_id"], kind="mergesort").copy()
    grouped = ordered.groupby("player_id", sort=False)
    ordered["min_last"] = grouped["minutes"].shift(1)
    for window in (3, 5, 10, 20):
        ordered[f"min_mean_{window}"] = _lagged(grouped, "minutes", window, "mean")
    ordered["min_std_10"] = _lagged(grouped, "minutes", 10, "std")
    ordered["min_ewm_5"] = grouped["minutes"].transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=1).mean())
    ordered["start_rate_10"] = grouped["starter"].transform(lambda s: s.astype(float).shift(1).rolling(10, min_periods=1).mean())
    pf_sum = _lagged(grouped, "pf", 10, "sum")
    min_sum = _lagged(grouped, "minutes", 10, "sum")
    ordered["foul_rate_10"] = 36.0 * pf_sum / min_sum.where(min_sum > 0)
    previous = grouped["game_date"].shift(1)
    ordered["days_rest"] = (ordered["game_date"] - previous).dt.days.astype(float).clip(upper=REST_CAP_DAYS)
    season = ordered.groupby(["player_id", "season"], sort=False)["minutes"]
    ordered["min_season_mean"] = season.transform(lambda s: s.shift(1).expanding().mean())
    ordered["season_apps"] = season.cumcount().astype(float)
    ordered["starter"] = ordered["starter"].astype(float)
    ordered["spread"] = ordered["player_team_spread"]
    ordered["abs_spread"] = ordered["player_team_spread"].abs()
    out = ordered.merge(team_schedule(box), on=["team_id", "game_id"], how="left")
    return out.sort_values(["game_date", "game_id", "team_id", "player_id"], kind="mergesort").reset_index(drop=True)


def add_expected_garbage_loss(panel: pd.DataFrame) -> pd.DataFrame:
    """Minutes this player is expected to give up to garbage time tonight:
    P(blowout | spread) x garbage minutes given a blowout x his garbage-time gap."""
    out = panel.copy()
    out["expected_garbage_loss"] = out["p_blowout_spread"] * out["exp_garbage_min_spread"] * out["player_garbage_gap"]
    return out


def feature_matrix(frame: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise KeyError(f"panel is missing features: {missing}")
    return frame.loc[:, list(features)].to_numpy(dtype=float)
