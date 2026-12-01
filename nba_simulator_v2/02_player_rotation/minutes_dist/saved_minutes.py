"""Score the completed appearance-conditional minutes bundle.

The boosters were fit on rows with minutes above zero, through
2026-04-12. A later date is the only window this module will score.
The candidate-panel mixture stays separate: this model has no
probability of not playing.

`starting` is the confirmed five. Build the other columns with the
same pregame feature pipeline the notebook trained on. The bundle's
`feature_names` are the columns that get scored. Notebook metadata
can still name parked opponent columns; those are not sent to the
boosters.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping

import pandas as pd

from minutes_dist.config import REPO_ROOT, saved_minutes_bundle, saved_minutes_holdout
from minutes_dist.plug import assert_pluggable

_HOLDOUT_WINDOW = -1


def _ensure_repo_on_path() -> None:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _train_end(bundle: Mapping[str, object]) -> pd.Timestamp:
    if "train_end" not in bundle:
        raise ValueError("minutes bundle has no train_end")
    stamp = pd.Timestamp(bundle["train_end"])
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(None)
    if pd.isna(stamp):
        raise ValueError("minutes bundle train_end is missing")
    return stamp.normalize()


def _game_dates(frame: pd.DataFrame) -> pd.Series:
    if "game_date" not in frame.columns:
        raise KeyError("game_date")
    dates = pd.to_datetime(frame["game_date"], format="mixed", utc=True).dt.tz_convert(None).dt.normalize()
    if dates.isna().any():
        raise ValueError("game_date has a missing value")
    return dates


def load_saved_minutes(path=None) -> dict:
    """Load the completed bundle and refuse a feature list layer 3 cannot score."""
    _ensure_repo_on_path()
    from models.shared.artifacts import load_model_bundle

    bundle_path = saved_minutes_bundle() if path is None else path
    if not bundle_path.is_file():
        raise FileNotFoundError(f"saved minutes bundle is missing: {bundle_path}")
    bundle = load_model_bundle(bundle_path)
    assert_pluggable(bundle)
    _train_end(bundle)
    return bundle


def score_saved_minutes(frame: pd.DataFrame, bundle: Mapping[str, object] | None = None) -> pd.DataFrame:
    """Calibrated minute quantiles for a confirmed slate dated after training.

    The returned `cal_q_*` columns are the stored conformal knots, not
    the raw booster output. Rows on or before `train_end` raise.
    """
    _ensure_repo_on_path()
    from models.shared.artifacts import predict_calibrated_quantiles

    loaded = load_saved_minutes() if bundle is None else bundle
    names = assert_pluggable(loaded)
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise KeyError(f"saved minutes frame is missing {missing}")
    dates = _game_dates(frame)
    train_end = _train_end(loaded)
    if (dates <= train_end).any():
        raise ValueError(f"saved minutes model was trained through {train_end.date()}; refuse rows on or before that date")
    if "calibration" not in loaded:
        raise ValueError("saved minutes bundle has no calibration table")
    scored = predict_calibrated_quantiles(loaded, frame)
    scored = scored.rename(columns={column: f"cal_{column}" for column in scored.columns})
    keep = [column for column in ("game_id", "player_id", "game_date") if column in frame.columns]
    identity = frame.loc[:, keep].reset_index(drop=True)
    return pd.concat([identity, scored.reset_index(drop=True)], axis=1)


def load_played_holdout(path=None, bundle: Mapping[str, object] | None = None) -> pd.DataFrame:
    """2026-27 played rows from the notebook's out-of-sample file.

    Walk-forward windows stay out. Every returned date is after the
    bundle's training end, and every minute total is positive.
    """
    loaded = load_saved_minutes() if bundle is None else bundle
    holdout_path = saved_minutes_holdout() if path is None else path
    if not holdout_path.is_file():
        raise FileNotFoundError(f"saved minutes holdout is missing: {holdout_path}")
    frame = pd.read_parquet(holdout_path)
    if "window_id" not in frame.columns:
        raise ValueError("minutes holdout file has no window_id")
    holdout = frame.loc[frame["window_id"].eq(_HOLDOUT_WINDOW)].copy()
    if holdout.empty:
        raise ValueError("minutes holdout window is empty")
    if "minutes" not in holdout.columns or not holdout["minutes"].gt(0).all():
        raise ValueError("played-minutes holdout includes a non-positive minute total")
    dates = _game_dates(holdout)
    train_end = _train_end(loaded)
    if (dates <= train_end).any():
        raise ValueError(f"saved minutes model was trained through {train_end.date()}; the holdout file includes rows on or before that date")
    return holdout.reset_index(drop=True)


def main() -> None:
    bundle = load_saved_minutes()
    holdout = load_played_holdout(bundle=bundle)
    print(
        "saved minutes",
        ", ".join(assert_pluggable(bundle)),
    )
    print(
        "train_end",
        _train_end(bundle).date().isoformat(),
        "holdout",
        pd.Timestamp(holdout["game_date"].min()).date().isoformat(),
        "→",
        pd.Timestamp(holdout["game_date"].max()).date().isoformat(),
        "rows",
        len(holdout),
    )


if __name__ == "__main__":
    main()
