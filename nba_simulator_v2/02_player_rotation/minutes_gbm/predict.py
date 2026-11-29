"""Score tonight's slate with the locked feature set.

The slate lists only the players who are available tonight. Any regular from
the team's last 10 games who is not listed is treated as out, which is how the
historical rows were built from box scores. So an injury-report OUT player must
be left off, and a questionable player is a judgment call for the caller.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from minutes_gbm.config import artifacts_dir
from minutes_gbm.evaluate import Q_COLUMNS
from minutes_gbm.features import feature_matrix, games_on_or_before
from minutes_gbm.model import fit_quantiles, predict_quantiles

SLATE_COLUMNS = ("game_date", "season", "team_id", "opp_team_id", "player_id", "is_home", "player_team_spread", "game_total", "starter")


def slate_box_rows(slate: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Validate the slate and turn it into unplayed box rows (minutes NaN)."""
    missing = [column for column in SLATE_COLUMNS if column not in slate.columns]
    if missing:
        raise ValueError(f"slate is missing columns: {missing}")
    frame = slate.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.normalize()
    frame["team_id"] = frame["team_id"].astype(int)
    frame["opp_team_id"] = frame["opp_team_id"].astype(int)
    frame["player_id"] = frame["player_id"].astype(int)
    frame["starter"] = frame["starter"].astype(bool)
    if frame.duplicated(["team_id", "player_id"]).any():
        raise ValueError("slate has duplicate (team_id, player_id) rows")
    last_played = pd.Timestamp(history["game_date"].max())
    if (frame["game_date"] <= last_played).any():
        raise ValueError(f"slate dates must be after the last box date {last_played.date()}; a date not after it would mix with played games")
    per_team = frame.groupby("team_id").agg(n=("player_id", "size"), starters=("starter", "sum"))
    if (per_team["starters"] > 5).any():
        raise ValueError(f"a team lists more than five starters: {per_team.loc[per_team['starters'] > 5, 'starters'].to_dict()}")
    if (per_team["n"] < 5).any():
        raise ValueError(f"a team lists fewer than five available players: {per_team.loc[per_team['n'] < 5, 'n'].to_dict()}")
    low = np.minimum(frame["team_id"], frame["opp_team_id"])
    high = np.maximum(frame["team_id"], frame["opp_team_id"])
    frame["game_id"] = "live_" + frame["game_date"].dt.strftime("%Y%m%d") + "_" + low.astype(str) + "_" + high.astype(str)
    names = history.drop_duplicates("player_id", keep="last").set_index("player_id")["player_name"] if "player_name" in history.columns else pd.Series(dtype=str)
    frame["player_name"] = frame["player_id"].map(names).fillna("")
    for column in ("minutes", "pf", "usg_pct", "team_poss"):
        frame[column] = np.nan
    frame["pos_group"] = pd.Series(np.nan, index=frame.index, dtype=object)
    return frame[[column for column in history.columns if column in frame.columns]]


def predict_slate(slate: pd.DataFrame, through=None) -> pd.DataFrame:
    """Quantiles for every slate row from a model fit on played rows.

    `through` drops box rows after that date before the fit, so a game that is
    already in the box can still be scored as a pregame slate.
    """
    from minutes_gbm.config import BOX_SEASONS
    from minutes_gbm.features import load_box
    from minutes_gbm.panel import build_panel

    selection_path = artifacts_dir() / "selection.json"
    if not selection_path.exists():
        raise FileNotFoundError(
            f"no locked selection at {selection_path}; "
            "run `python -m minutes_gbm run` first"
        )
    features = tuple(json.loads(selection_path.read_text())["locked"]["features"])
    history = load_box(BOX_SEASONS)
    if through is not None:
        history = games_on_or_before(history, through)
    tonight = slate_box_rows(slate, history)
    panel = build_panel(extra_box=tonight, write_tables=False, box=history)
    played = panel[panel["minutes"].notna() & panel["minutes"].gt(0)]
    target = panel[panel["game_id"].isin(tonight["game_id"])].copy()
    models = fit_quantiles(feature_matrix(played, features), played["minutes"].to_numpy(dtype=float))
    predicted = predict_quantiles(models, feature_matrix(target, features))
    for column, values in zip(Q_COLUMNS, predicted.T, strict=True):
        target[column] = values
    target["train_end"] = played["game_date"].max()
    keep = ["game_date", "team_id", "player_id", "player_name", "starter", *Q_COLUMNS, "n_key_out", "vacated_minutes", "absorb_minutes", "train_end"]
    return target[[column for column in keep if column in target.columns]].reset_index(drop=True)
