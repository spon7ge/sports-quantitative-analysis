"""Choose one snapshot and turn its prices into market targets.

Pinnacle wins when a row is at or before the decision time. Otherwise the
configured fallback book, Rotowire by default, is used and keeps its own
``line_source``. A Rotowire row is never relabeled ``pinnacle``.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pandas as pd
from config import GameStateConfig, print_priors
from devig import devig_two_way
from scipy.stats import norm
from validation import is_missing, require_finite

from models import MarketTargets, MissingPriceError, NoSnapshotError

SNAPSHOT_COLUMNS = (
    "game_id",
    "snapshot_ts",
    "book",
    "spread_home",
    "spread_home_american",
    "spread_away_american",
    "total",
    "over_american",
    "under_american",
)
_PRICE_COLUMNS = (
    "spread_home_american",
    "spread_away_american",
    "over_american",
    "under_american",
)
_EVEN_AMERICAN = -110.0


def market_targets(
    snapshots: pd.DataFrame,
    decision_ts: datetime,
    config: GameStateConfig,
) -> MarketTargets:
    """Latest eligible row at or before ``decision_ts``.

    Pinnacle is used when any of its rows is eligible. Otherwise
    ``config.fallback_book`` is used. The label on the result is the book that
    was selected. A later Rotowire row does not replace an earlier Pinnacle
    row, and a Rotowire row is never stored as ``pinnacle``.
    """
    if not isinstance(config, GameStateConfig):
        raise TypeError("config must be GameStateConfig")
    if config.snapshot_rule != "latest_at_or_before_decision":
        raise ValueError(
            "only snapshot_rule latest_at_or_before_decision is implemented"
        )
    print_priors(config)
    if not isinstance(snapshots, pd.DataFrame):
        raise TypeError("snapshots must be a DataFrame")
    decision = as_utc(decision_ts, "decision_ts")
    if len(snapshots) == 0:
        raise NoSnapshotError("no snapshot at or before decision_ts")
    missing = [column for column in SNAPSHOT_COLUMNS if column not in snapshots.columns]
    if missing:
        raise ValueError(f"snapshots missing columns: {missing}")
    if snapshots["game_id"].map(is_missing).any():
        raise ValueError("game_id is missing")
    game_ids = {str(game_id) for game_id in snapshots["game_id"].tolist()}
    if len(game_ids) != 1:
        raise ValueError("snapshots must contain exactly one game_id")

    books = ["pinnacle"]
    if config.fallback_book != "none":
        books.append(config.fallback_book)
    selected_book = None
    chosen: tuple[datetime, int] | None = None
    for book in books:
        pick = _latest(snapshots, decision, book)
        if pick is not None:
            selected_book = book
            chosen = pick
            break
    if chosen is None or selected_book is None:
        raise NoSnapshotError("no snapshot at or before decision_ts")
    snapshot_ts, row_index = chosen
    selected = snapshots.iloc[row_index]
    return _targets_from_row(
        selected, decision, snapshot_ts, config, game_ids.pop(), selected_book
    )


def _latest(
    snapshots: pd.DataFrame, decision: datetime, book: str
) -> tuple[datetime, int] | None:
    eligible: list[tuple[datetime, int]] = []
    for index, row in enumerate(snapshots.itertuples(index=False)):
        record = row._asdict()
        if record["book"] != book:
            continue
        stamped = as_utc(record["snapshot_ts"], "snapshot_ts")
        if stamped <= decision:
            eligible.append((stamped, index))
    if not eligible:
        return None
    latest = max(stamped for stamped, _index in eligible)
    chosen = [index for stamped, index in eligible if stamped == latest]
    if len(chosen) != 1:
        raise ValueError(f"more than one {book} snapshot shares the latest timestamp")
    return latest, chosen[0]


def as_utc(value: object, field_name: str) -> datetime:
    """Normalize an aware timestamp to a stdlib UTC datetime. Naive values raise."""
    current = value
    if isinstance(current, str):
        try:
            current = pd.Timestamp(current)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be timezone-aware") from exc
    if isinstance(current, datetime):
        if current.tzinfo is None or current.utcoffset() is None:
            raise ValueError(f"{field_name} must be timezone-aware")
        utc = current.astimezone(UTC)
        return datetime(
            utc.year,
            utc.month,
            utc.day,
            utc.hour,
            utc.minute,
            utc.second,
            utc.microsecond,
            tzinfo=UTC,
        )
    raise ValueError(f"{field_name} must be a timezone-aware datetime")


def _targets_from_row(
    selected: pd.Series,
    decision: datetime,
    snapshot_ts: datetime,
    config: GameStateConfig,
    game_id: str,
    line_source: str,
) -> MarketTargets:
    spread_home = require_finite(selected["spread_home"], "spread_home")
    total_line = require_finite(selected["total"], "total")
    home_price, away_price, over_price, under_price = _prices(selected, line_source)
    p_home, p_away = devig_two_way(home_price, away_price, config.devig_method)
    p_over, p_under = devig_two_way(over_price, under_price, config.devig_method)
    mean_margin, margin_shifted = _shifted_mean(
        -spread_home, float(config.margin_sd), p_home
    )
    mean_total, total_shifted = _shifted_mean(
        total_line, float(config.total_sd), p_over
    )
    return MarketTargets(
        game_id=game_id,
        decision_ts=decision,
        snapshot_ts=snapshot_ts,
        line_source=line_source,
        spread_home=spread_home,
        total_line=total_line,
        mean_margin_home=mean_margin,
        mean_total=mean_total,
        p_home_cover=p_home,
        p_away_cover=p_away,
        p_over=p_over,
        p_under=p_under,
        devig_method=config.devig_method,
        margin_sd=float(config.margin_sd),
        total_sd=float(config.total_sd),
        margin_shifted=margin_shifted,
        total_shifted=total_shifted,
    )


def _prices(selected: pd.Series, line_source: str) -> tuple[float, float, float, float]:
    """American prices. A Rotowire row with no prices is even money.

    Even money is -110/-110 on both markets, so the de-vigged probability is
    0.5 and the line number is not shifted. A row that quotes only one side
    still raises. Pinnacle never takes this path.
    """
    values = [selected[name] for name in _PRICE_COLUMNS]
    if line_source == "rotowire" and all(is_missing(value) for value in values):
        return (_EVEN_AMERICAN, _EVEN_AMERICAN, _EVEN_AMERICAN, _EVEN_AMERICAN)
    return tuple(
        _require_price(selected[name], name) for name in _PRICE_COLUMNS
    )  # type: ignore[return-value]


def _require_price(value: object, name: str) -> float:
    if is_missing(value):
        raise MissingPriceError(f"{name} is missing")
    return value  # type: ignore[return-value]


def _shifted_mean(anchor: float, sd: float, probability: float) -> tuple[float, bool]:
    """``anchor + sd * Phi^{-1}(p)``. At p=0.5 the inverse normal is 0."""
    if probability == 0.5:
        return anchor, False
    shift = sd * float(norm.ppf(probability))
    if not math.isfinite(shift):
        raise ValueError("normal shift is not finite")
    return anchor + shift, True
