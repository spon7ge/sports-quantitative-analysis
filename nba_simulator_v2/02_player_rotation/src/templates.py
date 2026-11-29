"""Empirical team-template store: donor pools, history ranks, and role-slot transfer.

A template is the regulation portion of one accepted team-game. Donor pools
hold the most recent ``donor_window_games`` templates of the same team and
season strictly before the cutoff date; the previous season is a flagged
fallback only. Templates are never borrowed from another team.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import REGULATION_PERIODS, L3Config
from src.reconstruct import PLAYER_COLUMNS

Segment = tuple[int, int, int, tuple[int, ...]]


@dataclass(frozen=True)
class Template:
    team_id: int
    game_id: str
    game_date: pd.Timestamp
    season: str
    segments: tuple[Segment, ...]
    starters: frozenset[int]
    participants: frozenset[int]
    seconds: dict[int, float] = field(compare=False, hash=False)

    @property
    def bench(self) -> frozenset[int]:
        return self.participants - self.starters

    @property
    def closing_lineup(self) -> tuple[int, ...]:
        return self.segments[-1][3]


class MissingRoleRanks(Exception):
    def __init__(self, players: list[int]) -> None:
        super().__init__(f"role ranks required for {players}")
        self.players = players


class TemplateStore:
    """In-memory donor templates and player-game history for one data build."""

    def __init__(
        self,
        segments: pd.DataFrame,
        quality: pd.DataFrame,
        player_games: pd.DataFrame,
        config: L3Config,
        data_version: str = "unversioned",
    ) -> None:
        self.config = config
        self.data_version = data_version
        accepted = quality.loc[quality["accepted"].astype(bool), ["game_id", "team_id"]].drop_duplicates()
        regulation = segments[segments["period"].le(REGULATION_PERIODS)].merge(accepted, on=["game_id", "team_id"])
        self._templates: dict[int, list[Template]] = {}
        for (game_id, team_id), rows in regulation.groupby(["game_id", "team_id"], sort=False):
            template = _template_from_rows(str(game_id), int(team_id), rows)
            self._templates.setdefault(int(team_id), []).append(template)
        for templates in self._templates.values():
            templates.sort(key=lambda item: (item.game_date, item.game_id))
        games = player_games.copy()
        games["game_date"] = pd.to_datetime(games["game_date"]).dt.normalize()
        games["season"] = games["season"].astype(str)
        self.player_games = games

    def pool(self, team_id: int, season: str, cutoff: pd.Timestamp) -> list[Template]:
        eligible = [t for t in self._templates.get(team_id, []) if t.season == season and t.game_date < cutoff]
        return eligible[-self.config.donor_window_games :]

    def history(self, team_id: int, season: str, cutoff: pd.Timestamp) -> pd.DataFrame:
        games = self.player_games
        mask = games["team_id"].eq(team_id) & games["season"].eq(season) & games["game_date"].lt(cutoff)
        return games.loc[mask]

    def minutes_rank_metric(self, team_id: int, season: str, cutoff: pd.Timestamp) -> dict[int, float]:
        """Mean minutes per appearance for this team in ``season`` before the cutoff.

        No available-but-unused labels exist in the box extract, so absences are
        not counted as zeros.
        """
        history = self.history(team_id, season, cutoff)
        played = history[history["seconds"].gt(0)]
        return (played.groupby("player_id")["seconds"].mean() / 60).to_dict()


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{(start + 1) % 100:02d}"


def _template_from_rows(game_id: str, team_id: int, rows: pd.DataFrame) -> Template:
    rows = rows.sort_values(["period", "start_cs"], kind="mergesort")
    segments = tuple(
        (int(row.period), int(row.start_cs), int(row.end_cs), tuple(sorted(int(getattr(row, c)) for c in PLAYER_COLUMNS)))
        for row in rows.itertuples(index=False)
    )
    seconds: dict[int, float] = {}
    for _period, start, end, lineup in segments:
        for player in lineup:
            seconds[player] = seconds.get(player, 0.0) + (end - start) / 100
    first = rows.iloc[0]
    return Template(
        team_id=team_id,
        game_id=game_id,
        game_date=pd.Timestamp(first["game_date"]).normalize(),
        season=str(first["season"]),
        segments=segments,
        starters=frozenset(segments[0][3]),
        participants=frozenset(seconds),
        seconds=seconds,
    )


def order_players(players: set[int], history: dict[int, float], role_ranks: dict[int, float] | None) -> list[int]:
    """Largest role first. Caller ranks win when they cover the whole group."""
    if role_ranks and all(player in role_ranks for player in players):
        return sorted(players, key=lambda player: (role_ranks[player], player))
    missing = sorted(player for player in players if player not in history)
    if missing:
        raise MissingRoleRanks(missing)
    return sorted(players, key=lambda player: (-history[player], player))


def _donor_order(template: Template, players: set[int]) -> list[int]:
    return sorted(players, key=lambda player: (-template.seconds[player], player))


def transfer_mapping(
    template: Template,
    starters: frozenset[int],
    available: frozenset[int],
    history: dict[int, float],
    role_ranks: dict[int, float] | None,
) -> dict[int, int] | None:
    """Donor id -> target id, or None when the donor needs more bench than is available.

    Identity is kept where a player has the same starter/bench status in both.
    Remaining donor starters map to remaining supplied starters, and remaining
    donor bench participants to the highest-ranked remaining available bench.
    Raises ``MissingRoleRanks`` when an ordering is needed and cannot be made.
    """
    bench = available - starters
    if len(template.bench) > len(bench):
        return None
    mapping = {player: player for player in template.starters & starters}
    mapping.update({player: player for player in template.bench & bench})
    donor_starters = set(template.starters - starters)
    target_starters = set(starters - template.starters)
    if len(donor_starters) > 1:
        targets = order_players(target_starters, history, role_ranks)
    else:
        targets = sorted(target_starters)
    mapping.update(zip(_donor_order(template, donor_starters), targets, strict=True))
    donor_bench = set(template.bench - bench)
    target_bench = set(bench - template.bench)
    if donor_bench:
        targets = order_players(target_bench, history, role_ranks) if len(target_bench) > 1 else sorted(target_bench)
        mapping.update(zip(_donor_order(template, donor_bench), targets[: len(donor_bench)], strict=True))
    if len(set(mapping.values())) != len(mapping) or set(mapping) != set(template.participants):
        raise AssertionError(f"identity mapping is not a bijection for donor {template.game_id}")
    return mapping
