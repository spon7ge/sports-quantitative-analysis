"""Main two-way points lines from saved bookmaker snapshots."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

_POINTS_STATS = frozenset({"points", "pts"})
_PRIZEPICKS_AMERICAN = -119


def load_main_points_markets(
    books: Mapping[str, str | Path],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One two-way main points close per book, player, and slate.

    PrizePicks standard points has no posted price in the closing file, so
    both sides use the posted -119. Other books keep the alternate rung whose
    over and under implied probabilities are closest. One-sided offers, and
    players with two PrizePicks standard points lines, are counted and omitted.
    """
    if not books:
        raise ValueError("at least one closing directory is required")
    sides: list[pd.DataFrame] = []
    for book, directory in books.items():
        sides.append(_load_points_sides(str(book), Path(directory)))
    loaded = pd.concat(sides, ignore_index=True) if sides else pd.DataFrame()
    return select_main_points(loaded)

def _load_points_sides(book: str, directory: Path) -> pd.DataFrame:
    if not directory.is_dir():
        raise ValueError(f"closing directory does not exist: {directory}")
    rows: list[dict[str, object]] = []
    for path in sorted(directory.glob("*_nba_closing_*.json")):
        payload = json.loads(path.read_text())
        if "date" not in payload:
            raise ValueError(f"{path.name} has no slate date")
        slate = pd.Timestamp(payload["date"]).normalize()
        for player in payload.get("players", []):
            name = player.get("player")
            for offer in player.get("lines", []):
                stat = str(offer.get("stat_type") or "").strip().lower()
                if stat not in _POINTS_STATS:
                    continue
                if book == "prizepicks" and offer.get("odds_type") != "standard":
                    continue
                line = offer.get("line_score")
                if line is None or not math.isfinite(float(line)):
                    raise ValueError(f"{path.name} has a non-finite points line")
                rows.append(
                    {
                        "slate_date": slate,
                        "book": book,
                        "player_name": name,
                        "line": float(line),
                        "side": offer.get("side"),
                        "american_price": offer.get("american_price"),
                    }
                )
    return pd.DataFrame(rows)


def select_main_points(sides: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    columns = [
        "slate_date",
        "book",
        "player_name",
        "line",
        "over_american",
        "under_american",
    ]
    audit = {
        "side_rows": int(len(sides)),
        "one_sided_left_out": 0,
        "duplicate_standard_left_out": 0,
        "markets": 0,
    }
    if sides.empty:
        return pd.DataFrame(columns=columns), audit

    prizepicks = sides.loc[sides["book"].eq("prizepicks")].copy()
    other = sides.loc[~sides["book"].eq("prizepicks")].copy()
    prize_markets, duplicate_players = _prizepicks_markets(prizepicks)
    other_markets, one_sided = _paired_markets(other)
    markets = pd.concat([prize_markets, other_markets], ignore_index=True)
    audit["one_sided_left_out"] = one_sided
    audit["duplicate_standard_left_out"] = duplicate_players
    audit["markets"] = int(len(markets))
    return markets.loc[:, columns], audit


def _prizepicks_markets(sides: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    columns = [
        "slate_date",
        "book",
        "player_name",
        "line",
        "over_american",
        "under_american",
    ]
    if sides.empty:
        return pd.DataFrame(columns=columns), 0
    unique = sides.drop_duplicates(["slate_date", "player_name", "line"])
    line_count = unique.groupby(["slate_date", "player_name"], sort=False)[
        "line"
    ].transform("size")
    duplicate_players = int(
        unique.loc[line_count.gt(1), ["slate_date", "player_name"]]
        .drop_duplicates()
        .shape[0]
    )
    kept = unique.loc[line_count.eq(1)].copy()
    kept["over_american"] = _PRIZEPICKS_AMERICAN
    kept["under_american"] = _PRIZEPICKS_AMERICAN
    return kept.loc[:, columns], duplicate_players


def _paired_markets(sides: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    columns = [
        "slate_date",
        "book",
        "player_name",
        "line",
        "over_american",
        "under_american",
    ]
    if sides.empty:
        return pd.DataFrame(columns=columns), 0
    priced = sides.dropna(subset=["side", "american_price"]).copy()
    priced["side"] = priced["side"].astype("string").str.lower()
    priced["american_price"] = pd.to_numeric(priced["american_price"], errors="coerce")
    if priced["american_price"].isna().any() or priced["american_price"].eq(0).any():
        raise ValueError("american prices must be finite and nonzero")
    if not np.isfinite(priced["american_price"]).all():
        raise ValueError("american prices must be finite and nonzero")
    duplicate = priced.duplicated(["slate_date", "book", "player_name", "line", "side"])
    if duplicate.any():
        raise ValueError(f"{int(duplicate.sum())} duplicate priced points sides")
    wide = priced.pivot_table(
        index=["slate_date", "book", "player_name", "line"],
        columns="side",
        values="american_price",
        aggfunc="first",
    ).reset_index()
    for column in ("over", "under"):
        if column not in wide.columns:
            wide[column] = np.nan
    paired = wide["over"].notna() & wide["under"].notna()
    one_sided = int((~paired).sum())
    wide = wide.loc[paired].copy()
    if wide.empty:
        return pd.DataFrame(columns=columns), one_sided
    wide["gap"] = (_implied(wide["over"]) - _implied(wide["under"])).abs()
    wide = wide.sort_values(["gap", "line"], kind="mergesort").drop_duplicates(
        ["slate_date", "book", "player_name"]
    )
    wide = wide.rename(columns={"over": "over_american", "under": "under_american"})
    return wide.loc[:, columns], one_sided

def _implied(price: pd.Series) -> pd.Series:
    value = price.astype(float)
    if value.eq(0).any() or not np.isfinite(value).all():
        raise ValueError("american prices must be finite and nonzero")
    negative = value < 0
    probability = pd.Series(np.nan, index=value.index, dtype=float)
    probability.loc[negative] = value.loc[negative].abs() / (
        value.loc[negative].abs() + 100
    )
    probability.loc[~negative] = 100 / (value.loc[~negative] + 100)
    return probability
