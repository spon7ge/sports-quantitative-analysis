"""Track the last written price per player quote so unchanged quotes are not rewritten."""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from src.odds.change_filter import scraped_date_key, values_equal

logger = logging.getLogger(__name__)

_QUOTE_KEY = (
    "league", "sportsbook", "source_game_id", "player", "market", "odds_type", "side", "line",
)
# Underdog's payout multiplier is its price. Exchange stake is liquidity, not price.
_PRICE_EXTRA_KEYS = ("payout_multiplier",)


class QuoteChangeTracker:
    """Keep a row only when its quote is new, repriced, or first seen that ET day.

    Line is part of the quote key, so a moved line is a new quote. The ET-day
    partition gives every day a full board. Feed snapshots in scraped_at order.
    """

    def __init__(self) -> None:
        self._last: dict[tuple, tuple] = {}

    def __len__(self) -> int:
        return len(self._last)

    def keep_changed(self, shaped: pd.DataFrame) -> pd.DataFrame:
        keep = self._scan(shaped)
        return shaped.loc[keep].copy()

    def observe(self, shaped: pd.DataFrame) -> None:
        self._scan(shaped)

    def _scan(self, shaped: pd.DataFrame) -> list[bool]:
        keep: list[bool] = []
        for rec in shaped.to_dict(orient="records"):
            key = (*(rec.get(c) for c in _QUOTE_KEY), scraped_date_key(rec.get("scraped_at")))
            extra = rec.get("extra") or {}
            price = (rec.get("american_price"), *(extra.get(k) for k in _PRICE_EXTRA_KEYS))
            prior = self._last.get(key)
            changed = prior is None or not all(
                values_equal(a, b) for a, b in zip(price, prior, strict=True)
            )
            self._last[key] = price
            keep.append(changed)
        return keep

    @classmethod
    def load(cls, path: Path) -> QuoteChangeTracker:
        tracker = cls()
        if not path.is_file():
            return tracker
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
            for key, price in entries:
                *quote, day = key
                tracker._last[(*quote, date.fromisoformat(day) if day else None)] = tuple(price)
        except (ValueError, TypeError) as exc:
            logger.warning("ignoring unreadable quote state %s: %s", path, exc)
            tracker._last.clear()
        return tracker

    def save(self, path: Path, *, keep_from: datetime | None = None) -> None:
        """Write state atomically, keeping only quotes from keep_from's ET day on."""
        today = scraped_date_key(keep_from or datetime.now(timezone.utc))
        entries = [
            [[*key[:-1], key[-1].isoformat()], list(price)]
            for key, price in self._last.items()
            if key[-1] is not None and key[-1] >= today
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries), encoding="utf-8")
        os.replace(tmp, path)


def state_path(league: str, sportsbook: str) -> Path:
    override = os.environ.get("ODDS_QUOTE_STATE_DIR", "").strip()
    if override:
        root = Path(override)
    else:
        from src.scrapers.mlb.paths import repo_root

        root = repo_root() / "data" / ".odds_quote_state"
    return root / f"{league}_{sportsbook}.json"
