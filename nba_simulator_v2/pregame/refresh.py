"""Decide whether a saved layer is behind the files it was trained on.

The notebook calls these checks before it projects a game. A matching stamp
is left alone. A different stamp is the signal to refit. These functions do
not load a model and do not start a fit.
"""

from __future__ import annotations

import pandas as pd


def needs_refit(saved: str | None, current: str) -> bool:
    """True when the artifact stamp is missing or is not the source stamp."""
    if not isinstance(current, str) or not current.strip():
        raise ValueError("current data stamp is empty")
    return saved != current


def pace_train_end(diagnostics: dict, saved_targets: pd.Series) -> pd.Timestamp:
    """Last game date covered by the saved pace posterior.

    ``train_end`` is written the next time the model is saved. Older
    posteriors only stored ``n_games``. That count is accepted as the
    feature table's targeted rows, and the table's last date is the end.
    A count that does not match the table is not given a date.
    """
    recorded = diagnostics.get("train_end")
    if recorded is not None and str(recorded).strip():
        return pd.Timestamp(recorded).normalize()
    if "n_games" not in diagnostics:
        raise ValueError("pace posterior has no n_games and no train_end")
    dates = pd.to_datetime(saved_targets, errors="coerce").dropna()
    trained_games = int(diagnostics["n_games"])
    if trained_games != len(dates):
        raise ValueError(
            f"pace posterior was fit on {trained_games} games "
            f"but the saved feature table has {len(dates)} targeted games"
        )
    if dates.empty:
        raise ValueError("saved pace feature table has no possession targets")
    return pd.Timestamp(dates.max()).normalize()


def pace_is_stale(trained_through, available_through) -> bool:
    """True when today's possession targets do not end on the training day."""
    available = pd.Timestamp(available_through)
    if pd.isna(available):
        raise ValueError("available possession targets have no date")
    return available.normalize() != pd.Timestamp(trained_through).normalize()


def coverage_is_stale(saved_ids: set[str], source_ids: set[str]) -> bool:
    """True when the parsed games are not the current play-by-play games."""
    source = {str(game_id) for game_id in source_ids}
    if not source:
        raise ValueError("source game list is empty")
    saved = {str(game_id) for game_id in saved_ids}
    return saved != source
