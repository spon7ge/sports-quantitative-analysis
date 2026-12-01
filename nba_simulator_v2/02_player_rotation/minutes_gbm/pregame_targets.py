"""Pregame minute targets from the market spread and total.

``market_spread`` and ``market_total`` are point estimates. They overwrite
``spread``, ``abs_spread``, and ``game_total`` on a copy of the feature row
before a quantile model is called. A sampled margin or a sampled total is not
an input to that model. Historical gamelog lines are Rotowire: pass
``line_source="rotowire"`` for them. This function does not relabel a source.

Availability is one label per result, either ``oracle_availability`` (the
available set is whoever has a realized box row) or ``report`` (the caller
passed a pregame list).

DNP mass is not a fitted model. An out player has ``p_dnp=1`` and every
quantile at 0. An available player uses a caller-supplied ``p_dnp`` when one
is passed. Otherwise ``p_dnp`` is 0 when q10 is positive. When q10 is 0, the
caller may pass the atom directly, or pass ``p_dnp_floor`` to use that floor.
If the caller passes neither, ``p_dnp`` stays 0. The config default
``P_DNP_FLOOR`` is None and is not applied on its own.

The lower quantiles are the early-exit component of the LightGBM distribution.
``minutes_dist.distribution.mixture_quantiles`` already has a P(0) atom
(``p0``) and a short-night piece. This module records ``p0`` as the same number
as ``p_dnp`` and does not fit or apply that mixture on top of the quantiles.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from minutes_gbm.evaluate import Q_COLUMNS
from pregame_config import AVAILABILITY_SOURCES, LINE_SOURCES, OPEN_DECISION_DEFAULT

_EARLY_EXIT_NOTE = (
    "The q10 and q25 quantiles are the early-exit component of the LightGBM "
    "minute distribution. minutes_dist.distribution.mixture_quantiles already "
    "carries a P(0) atom named p0 and a short-night piece; this stage does not "
    "fit that mixture and does not apply a second early-exit adjustment."
)


def minute_target_distribution(
    feature_row,
    market_spread,
    market_total,
    line_source,
    availability_source,
    model=None,
    *,
    available: bool = True,
    p_dnp: float | None = None,
    p_dnp_floor: float | None = None,
) -> dict:
    """Quantile minute target for one player from the market line.

    ``model`` is optional. Pass the list returned by ``fit_quantiles``, a
    callable that maps the one-row feature frame to five quantiles, or a stub
    with ``predict``. An available player with no model raises. An out player
    is not scored. Nothing here loads a saved booster or refits LightGBM.
    """
    source = _label(line_source, LINE_SOURCES, "line_source")
    availability = _label(availability_source, AVAILABILITY_SOURCES, "availability_source")
    if not isinstance(available, bool):
        raise TypeError("available must be a bool")
    spread = _require_real(market_spread, "market_spread")
    total = _require_real(market_total, "market_total")
    if total <= 0:
        raise ValueError(f"market_total must be positive, got {total}")

    frame = _feature_frame(feature_row)
    frame["spread"] = spread
    frame["abs_spread"] = abs(spread)
    frame["game_total"] = total

    if not available:
        values = np.zeros(len(Q_COLUMNS), dtype=float)
        dnp = 1.0
    else:
        if model is None:
            raise ValueError("an available player needs a model; this stage does not invent minute quantiles")
        values = _quantiles_from_model(model, frame)
        dnp = _dnp_mass(values, p_dnp, p_dnp_floor)

    quantiles = {name: float(value) for name, value in zip(Q_COLUMNS, values, strict=True)}
    return {
        "quantiles": quantiles,
        "p_dnp": dnp,
        "p0": dnp,
        "line_source": source,
        "availability_source": availability,
        "available": available,
        "market_spread": spread,
        "market_total": total,
        "abs_spread": abs(spread),
        "game_total": total,
        "early_exit": {
            "component": "lightgbm_lower_quantiles",
            "q10": quantiles["q10"],
            "q25": quantiles["q25"],
            "second_adjustment": False,
            "note": _EARLY_EXIT_NOTE,
        },
        "open_decision": OPEN_DECISION_DEFAULT,
        "scales_template_for_blowout": False,
    }


def _dnp_mass(quantiles: np.ndarray, p_dnp: float | None, p_dnp_floor: float | None) -> float:
    if p_dnp is not None:
        return _probability(p_dnp, "p_dnp")
    q10 = float(quantiles[0])
    if q10 > 0.0:
        return 0.0
    if p_dnp_floor is not None:
        return _probability(p_dnp_floor, "p_dnp_floor")
    return 0.0


def _quantiles_from_model(model, frame: pd.DataFrame) -> np.ndarray:
    if isinstance(model, (list, tuple)):
        from minutes_gbm.model import predict_quantiles

        try:
            matrix = frame.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("a list of quantile models needs a numeric feature row") from exc
        predicted = predict_quantiles(list(model), matrix)
        return np.asarray(predicted[0], dtype=float)
    if hasattr(model, "predict") and not isinstance(model, type):
        raw = model.predict(frame)
    elif callable(model):
        raw = model(frame)
    else:
        raise TypeError("model must be a callable, an object with predict(), or a list of quantile models")
    values = np.asarray(raw, dtype=float).reshape(-1)
    if values.shape != (len(Q_COLUMNS),):
        raise ValueError(f"quantile model must return {len(Q_COLUMNS)} values, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("quantile model returned a non-finite value")
    return values


def _feature_frame(feature_row) -> pd.DataFrame:
    if isinstance(feature_row, pd.Series):
        frame = feature_row.to_frame().T.copy()
    elif isinstance(feature_row, pd.DataFrame):
        if len(feature_row) != 1:
            raise ValueError(f"feature_row must be one player, got {len(feature_row)} rows")
        frame = feature_row.copy()
    elif isinstance(feature_row, Mapping):
        frame = pd.DataFrame([dict(feature_row)])
    else:
        raise TypeError("feature_row must be a mapping, Series, or one-row DataFrame")
    return frame.reset_index(drop=True)


def _label(value, allowed: frozenset[str], name: str) -> str:
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return str(value)


def _require_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _probability(value, name: str) -> float:
    number = _require_real(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {number}")
    return number
