"""Available list and announced starters from a Rotowire snapshot.

The box score of the game being forecast is not an input. A player who has
played for the team before the cutoff is available unless this snapshot marks
him Out or out for the season. That scratch is applied before any template is
drawn, because it moves every ticket in the game at once.
"""

from __future__ import annotations

import unicodedata

import pandas as pd

SCRATCH_BADGES = frozenset({"out", "ofs"})


def name_key(name: object) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(
        character for character in text if not unicodedata.combining(character)
    )
    return " ".join(text.lower().replace(".", "").split())


def require_pulled_at(pulled_at: str) -> str:
    """Snapshot clock. A naive timestamp is rejected so the pull is not ambiguous."""
    if not isinstance(pulled_at, str) or not pulled_at.strip():
        raise ValueError(
            "pulled_at is the time the Rotowire available list and starters were pulled"
        )
    stamp = pd.Timestamp(pulled_at)
    if stamp.tzinfo is None:
        raise ValueError("pulled_at must include a timezone")
    return pulled_at.strip()


def rotation_inputs(
    side: dict,
    history: pd.DataFrame,
    *,
    team_id: int,
    pulled_at: str,
    as_of,
) -> dict:
    """One team's pregame roster.

    `history` is player-games. Rows on or after `as_of`, other teams, and
    zero-minute rows are ignored. `side` is one Rotowire team block: status,
    lineup, and may_not_play.
    """
    pulled = require_pulled_at(pulled_at)
    if not isinstance(side, dict) or not isinstance(side.get("lineup"), list):
        raise ValueError("Rotowire side needs a lineup list")
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("America/New_York").tz_localize(None)
    cutoff = cutoff.normalize()
    played = history.copy()
    if "team_id" in played.columns:
        played = played[played["team_id"].astype(int).eq(int(team_id))]
    if "game_date" in played.columns:
        played = played[pd.to_datetime(played["game_date"]).dt.normalize().lt(cutoff)]
    played = played[pd.to_numeric(played["minutes"], errors="coerce").fillna(0).gt(0)]
    if played.empty:
        raise ValueError(f"team {team_id} has no played games before {cutoff.date()}")
    keyed = played.assign(name_key=played["player_name"].map(name_key))
    if "game_date" in keyed.columns:
        keyed = keyed.sort_values("game_date")
    if keyed.groupby("name_key", sort=False)["player_id"].nunique().gt(1).any():
        raise ValueError(f"team {team_id} history gives one name to two player ids")
    names = keyed.groupby("name_key", sort=False).tail(1)
    by_name = {
        row.name_key: int(row.player_id) for row in names.itertuples(index=False)
    }
    available = set(int(player) for player in played["player_id"].unique())

    scratches = []
    unmatched = []
    scratch_ids = set()
    for row in side.get("may_not_play") or []:
        badge = str(row.get("badge") or "").strip()
        if badge.lower() not in SCRATCH_BADGES:
            continue
        key = name_key(row.get("name"))
        player_id = by_name.get(key)
        if player_id is None:
            unmatched.append(str(row.get("name")))
            continue
        scratch_ids.add(player_id)
        scratches.append(
            {
                "player_id": player_id,
                "name": str(row.get("name")),
                "badge": badge,
            }
        )
    available -= scratch_ids

    starters = []
    for row in side["lineup"]:
        key = name_key(row.get("name"))
        player_id = by_name.get(key)
        if player_id is None:
            raise ValueError(
                f"announced starter {row.get('name')!r} has no appearance for "
                f"team {team_id} before {cutoff.date()}"
            )
        if player_id in scratch_ids:
            badge = next(
                item["badge"]
                for item in scratches
                if item["player_id"] == player_id
            )
            raise ValueError(
                f"announced starter {row.get('name')} is scratched ({badge}) "
                f"in the list pulled at {pulled}"
            )
        if player_id not in starters:
            starters.append(player_id)
    if len(starters) != 5:
        raise ValueError(
            f"team {team_id} needs five distinct announced starters, got {starters}"
        )
    if len(available) < 5 or not set(starters) <= available:
        raise ValueError(
            f"team {team_id} available list does not cover the announced starters"
        )
    return {
        "team_id": int(team_id),
        "available_player_ids": sorted(available),
        "starting_five": starters,
        "scratches": scratches,
        "unmatched_scratches": unmatched,
        "input_provenance": {
            "setting": "pregame",
            "source": "rotowire",
            "pulled_at": pulled,
            "lineup_status": str(side.get("status") or ""),
        },
    }
