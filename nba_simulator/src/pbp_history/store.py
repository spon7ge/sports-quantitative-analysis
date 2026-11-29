"""Read-only queries over the canonical tables, and versioned save/load."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pbp_history.constants import SCHEMA_VERSION
from pbp_history.events import clock_seconds, elapsed_seconds

TABLES = (
    "games",
    "pbp_events",
    "game_state_history",
    "team_possessions",
    "game_scripts",
    "reconstruction_quality",
)


class HistoryStore:
    """Queries answered from the canonical tables, never from raw play-by-play."""

    def __init__(self, tables: dict[str, pd.DataFrame]):
        missing = [name for name in TABLES if name not in tables]
        if missing:
            raise ValueError(f"history store is missing tables {missing}")
        self.tables = tables
        self._state = {
            game_id: frame.reset_index(drop=True)
            for game_id, frame in tables["game_state_history"].groupby(
                "game_id", sort=False
            )
        }

    def get_score_at(
        self, game_id: str, period: int, clock: str, inclusive: bool = True
    ) -> tuple[int, int]:
        """(home, away) at that game time.

        ``inclusive`` counts events stamped exactly at ``clock``; the feed puts
        a basket and its free throws on one clock, so both views are needed.
        """

        state = self._game(game_id)
        moment = elapsed_seconds(int(period), clock_seconds(clock))
        seen = (
            state["elapsed_s"].le(moment)
            if inclusive
            else state["elapsed_s"].lt(moment)
        )
        if not seen.any():
            return (0, 0)
        last = state.loc[seen].iloc[-1]
        return int(last["score_home_after"]), int(last["score_away_after"])

    def get_possessions(self, game_id: str) -> pd.DataFrame:
        self._game(game_id)
        frame = self.tables["team_possessions"]
        return (
            frame.loc[frame["game_id"].eq(game_id)]
            .sort_values("possession_id")
            .reset_index(drop=True)
        )

    def _game(self, game_id: str) -> pd.DataFrame:
        if game_id not in self._state:
            raise LookupError(f"game {game_id} is not in the history tables")
        return self._state[game_id]

    def save(self, root: Path | str, version: str, sources: dict | None = None) -> Path:
        folder = Path(root) / version
        folder.mkdir(parents=True, exist_ok=True)
        rows = {}
        for name in TABLES:
            self.tables[name].to_parquet(folder / f"{name}.parquet", index=False)
            rows[name] = len(self.tables[name])
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "version": version,
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "rows": rows,
            "sources": sources or {},
        }
        (folder / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str)
        )
        return folder

    @classmethod
    def load(cls, folder: Path | str) -> HistoryStore:
        folder = Path(folder)
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("schema_version") != SCHEMA_VERSION:
            found = manifest.get("schema_version")
            raise ValueError(
                f"{folder} has schema {found}, expected {SCHEMA_VERSION}"
            )
        return cls(
            {name: pd.read_parquet(folder / f"{name}.parquet") for name in TABLES}
        )
