"""Planned rotation schedules conditional on a supplied roster and starting five.

This is a stochastic planned schedule: one historical regulation schedule of
the same team, sampled uniformly from the exact templates and the transferable
ones together. A single template is returned and is not treated as a minutes
distribution. It does not react to
score, fouls, injuries, or legal substitution opportunities; ``src.adapter``
edits a drawn schedule for fouls and blowouts once a game simulator supplies
the in-game path. Overtime is a caller-supplied scenario.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import (
    OVERTIME_PERIOD_CS,
    REGULATION_PERIODS,
    L3Config,
    game_length_cs,
    period_length_cs,
)
from src.templates import (
    MissingRoleRanks,
    Segment,
    Template,
    TemplateStore,
    previous_season,
    transfer_mapping,
)

OVERTIME_POLICY = "regulation_closing_five_held"


class InvariantError(RuntimeError):
    """A generated schedule broke a structural invariant. This is a bug, not bad input."""


@dataclass
class Schedule:
    donor: Template
    mapping: dict[int, int]
    mode: str
    segments: list[Segment]

    def player_seconds(self) -> dict[int, float]:
        seconds: dict[int, float] = {}
        for _period, start, end, lineup in self.segments:
            for player in lineup:
                seconds[player] = seconds.get(player, 0.0) + (end - start) / 100
        return seconds


@dataclass
class Support:
    status: str
    mode: str | None
    schedules: list[Schedule]
    unsupported_reason: str | None = None
    missing_inputs: dict[str, list[int]] = field(default_factory=dict)
    previous_season_fallback: bool = False
    pool: list[Template] = field(default_factory=list)
    n_current_season_templates: int = 0
    n_exact: int = 0
    n_transfer_feasible: int = 0
    # One donor game is a lineup, not a minutes distribution. The 2025-26 exact
    # mode rested on a single game often enough that its 90% interval covered 23%.
    draw_trusted: bool = False
    history_season: str | None = None
    latest_included_game_date: pd.Timestamp | None = None


@dataclass(frozen=True)
class _Inputs:
    team_id: int
    cutoff: pd.Timestamp
    season: str
    available: frozenset[int]
    starters: frozenset[int]
    n_overtime_periods: int
    role_ranks: dict[int, float] | None


def _validate_inputs(team_id, as_of_date, season_year, available_player_ids, starting_five, n_overtime_periods, role_ranks) -> _Inputs:
    if not _is_int(team_id):
        raise ValueError("team_id must be an integer")
    if not isinstance(season_year, str) or not re.fullmatch(r"\d{4}-\d{2}", season_year):
        raise ValueError(f"season_year must look like '2025-26', got {season_year!r}")
    start_year = int(season_year[:4])
    if int(season_year[5:]) != (start_year + 1) % 100:
        raise ValueError(f"season_year {season_year!r} does not span consecutive years")
    cutoff = pd.Timestamp(as_of_date)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("America/New_York").tz_localize(None)
    cutoff = cutoff.normalize()
    if not pd.Timestamp(start_year, 8, 1) <= cutoff <= pd.Timestamp(start_year + 1, 7, 31):
        raise ValueError(f"as_of_date {cutoff.date()} is outside season {season_year}")
    available = list(available_player_ids)
    if not all(_is_int(player) for player in available):
        raise ValueError("available_player_ids must be integers")
    if len(set(available)) != len(available):
        raise ValueError("available_player_ids contains duplicates")
    if len(available) < 5:
        raise ValueError("at least five available players are required")
    starters = list(starting_five)
    if len(starters) != 5 or len(set(starters)) != 5 or not all(_is_int(player) for player in starters):
        raise ValueError("starting_five must be exactly five distinct player ids")
    if not set(starters) <= set(available):
        raise ValueError("every starter must be in available_player_ids")
    if not _is_int(n_overtime_periods) or n_overtime_periods < 0:
        raise ValueError("n_overtime_periods must be a nonnegative integer")
    if role_ranks is not None:
        if not all(_is_int(player) and isinstance(rank, (int, float)) and not isinstance(rank, bool) for player, rank in role_ranks.items()):
            raise ValueError("role_ranks must map player id to a numeric rank")
        role_ranks = {int(player): float(rank) for player, rank in role_ranks.items()}
    return _Inputs(int(team_id), cutoff, season_year, frozenset(int(p) for p in available), frozenset(int(p) for p in starters), int(n_overtime_periods), role_ranks)


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@lru_cache(maxsize=1)
def default_store() -> TemplateStore:
    from src.backtest import load_store

    return load_store()


def rotation_support(
    team_id,
    as_of_date,
    season_year,
    available_player_ids,
    starting_five,
    n_overtime_periods=0,
    role_ranks=None,
    store: TemplateStore | None = None,
) -> Support:
    """Every schedule the sampler can return, each with equal probability."""
    inputs = _validate_inputs(team_id, as_of_date, season_year, available_player_ids, starting_five, n_overtime_periods, role_ranks)
    store = store or default_store()
    current = store.pool(inputs.team_id, inputs.season, inputs.cutoff)
    support = _support_from_pool(current, inputs, store, inputs.season)
    support.n_current_season_templates = len(current)
    if support.status == "supported":
        return support
    fallback_season = previous_season(inputs.season)
    previous = store.pool(inputs.team_id, fallback_season, inputs.cutoff)
    if previous:
        fallback = _support_from_pool(previous, inputs, store, fallback_season)
        fallback.n_current_season_templates = len(current)
        if fallback.status == "supported":
            fallback.previous_season_fallback = True
            return fallback
        if not current:
            return fallback
    return support


def _support_from_pool(pool: list[Template], inputs: _Inputs, store: TemplateStore, season: str) -> Support:
    """Exact templates and role-slot transfers are one draw.

    A template that already matches the starters and the available list is kept
    as itself. Every other feasible template is relabeled and added to the same
    pool. The draw is a minutes distribution only when that pool has more than
    one template. A single real game is still returned; it is not replaced by
    an invented minute grid.
    """
    history_frame = store.history(inputs.team_id, season, inputs.cutoff)
    latest = max([t.game_date for t in pool] + list(history_frame["game_date"]), default=None)
    base = dict(pool=pool, history_season=season, latest_included_game_date=latest)
    if not pool:
        return Support("unsupported", None, [], "no_reliable_templates", {"templates_for_team_season": [inputs.team_id]}, **base)
    exact = [t for t in pool if t.starters == inputs.starters and t.participants <= inputs.available]
    exact_ids = {template.game_id for template in exact}
    schedules = [_build(template, {player: player for player in template.participants}, "exact", inputs) for template in exact]
    history = store.minutes_rank_metric(inputs.team_id, season, inputs.cutoff)
    missing: set[int] = set()
    for template in pool:
        if template.game_id in exact_ids:
            continue
        try:
            mapping = transfer_mapping(template, inputs.starters, inputs.available, history, inputs.role_ranks)
        except MissingRoleRanks as error:
            missing.update(error.players)
            continue
        if mapping is not None:
            schedules.append(_build(template, mapping, "transfer", inputs))
    n_transfer = len(schedules) - len(exact)
    if schedules:
        if exact and n_transfer:
            mode = "pooled"
        elif exact:
            mode = "exact"
        else:
            mode = "transfer"
        return Support(
            "supported",
            mode,
            schedules,
            n_exact=len(exact),
            n_transfer_feasible=n_transfer,
            draw_trusted=len(schedules) > 1,
            **base,
        )
    if missing:
        return Support("unsupported", None, [], "role_ranks_required", {"role_ranks_for": sorted(missing)}, **base)
    return Support("unsupported", None, [], "no_feasible_template", {"bench_players_needed": [max(len(t.bench) for t in pool)]}, **base)


def _build(template: Template, mapping: dict[int, int], mode: str, inputs: _Inputs) -> Schedule:
    segments = [(period, start, end, tuple(sorted(mapping[p] for p in lineup))) for period, start, end, lineup in template.segments]
    closing = segments[-1][3]
    for extra in range(inputs.n_overtime_periods):
        segments.append((REGULATION_PERIODS + 1 + extra, 0, OVERTIME_PERIOD_CS, closing))
    validate_schedule(segments, inputs.available, inputs.n_overtime_periods)
    return Schedule(template, mapping, mode, segments)


def validate_schedule(segments: list[Segment], available, n_overtime_periods: int) -> None:
    """Raise ``InvariantError`` unless the schedule is a legal planned schedule."""
    available = set(available)
    n_periods = REGULATION_PERIODS + n_overtime_periods
    by_period: dict[int, list[Segment]] = {}
    for segment in segments:
        by_period.setdefault(segment[0], []).append(segment)
    if sorted(by_period) != list(range(1, n_periods + 1)):
        raise InvariantError(f"periods {sorted(by_period)} != 1..{n_periods}")
    total_player_cs = 0
    for period, items in by_period.items():
        cursor = 0
        for _period, start, end, lineup in sorted(items, key=lambda item: item[1]):
            if start != cursor or end <= start:
                raise InvariantError(f"period {period} gap or overlap at {start}")
            if len(lineup) != 5 or len(set(lineup)) != 5 or not set(lineup) <= available:
                raise InvariantError(f"period {period} invalid five {lineup}")
            total_player_cs += 5 * (end - start)
            cursor = end
        if cursor != period_length_cs(period):
            raise InvariantError(f"period {period} ends at {cursor}")
    if total_player_cs != 5 * game_length_cs(n_periods):
        raise InvariantError("team player-seconds do not equal five times game seconds")


def schedule_spells(segments: list[Segment]) -> list[dict]:
    spells: list[dict] = []
    open_spells: dict[int, dict] = {}
    for period, start, end, lineup in sorted(segments):
        for player in list(open_spells):
            spell = open_spells[player]
            if player not in lineup or spell["period"] != period or spell["end_cs"] != start:
                spells.append(open_spells.pop(player))
        for player in lineup:
            if player in open_spells:
                open_spells[player]["end_cs"] = end
            else:
                open_spells[player] = {"player_id": player, "period": period, "start_cs": start, "end_cs": end}
    spells.extend(open_spells.values())
    for spell in spells:
        if spell["end_cs"] <= spell["start_cs"]:
            raise InvariantError(f"empty spell {spell}")
    spells.sort(key=lambda spell: (spell["player_id"], spell["period"], spell["start_cs"]))
    return [
        {
            "player_id": s["player_id"],
            "period": s["period"],
            "start_s": s["start_cs"] / 100,
            "end_s": s["end_cs"] / 100,
            "duration_s": (s["end_cs"] - s["start_cs"]) / 100,
        }
        for s in spells
    ]


def lineup_changes(segments: list[Segment]) -> list[dict]:
    changes = []
    ordered = sorted(segments)
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if previous[3] == current[3]:
            continue
        changes.append(
            {
                "period": current[0],
                "elapsed_s": current[1] / 100,
                "period_start": current[1] == 0,
                "out": sorted(set(previous[3]) - set(current[3])),
                "in": sorted(set(current[3]) - set(previous[3])),
            }
        )
    return changes


def summarize_minutes(schedules: list[Schedule], available) -> pd.DataFrame:
    """Minute distribution per available player over equally weighted schedules."""
    players = sorted(set(available))
    matrix = np.array([[schedule.player_seconds().get(p, 0.0) / 60 for p in players] for schedule in schedules])
    rows = []
    for index, player in enumerate(players):
        values = matrix[:, index]
        rows.append(
            {
                "player_id": player,
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "q10": float(np.quantile(values, 0.10)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
                "q90": float(np.quantile(values, 0.90)),
                "p_zero": float((values == 0).mean()),
                "n_schedules": len(values),
            }
        )
    return pd.DataFrame(rows)


def _profiles(pool: list[Template], available: frozenset[int]) -> list[dict]:
    profiles = []
    for player in sorted(available):
        used = [t for t in pool if player in t.participants]
        spells = [s for t in used for s in schedule_spells(list(t.segments)) if s["player_id"] == player]
        minutes = [t.seconds[player] / 60 for t in used]
        profiles.append(
            {
                "player_id": player,
                "games": len(used),
                "starts": sum(player in t.starters for t in used),
                "mean_minutes": float(np.mean(minutes)) if minutes else float("nan"),
                "n_spells": len(spells),
                "mean_spell_minutes": float(np.mean([s["duration_s"] for s in spells]) / 60) if spells else float("nan"),
            }
        )
    return profiles


def simulate_rotation(
    team_id,
    as_of_date,
    season_year,
    available_player_ids,
    starting_five,
    n_overtime_periods=0,
    role_ranks=None,
    random_state=None,
    *,
    store: TemplateStore | None = None,
    input_provenance: dict | None = None,
) -> dict:
    """Draw one planned team rotation schedule. See README for the contract."""
    provenance = input_provenance or {"setting": "unlabeled"}
    if provenance.get("setting") == "pregame" and not str(provenance.get("pulled_at") or "").strip():
        raise ValueError("pregame inputs need pulled_at, the time the available list and the starters were pulled")
    store = store or default_store()
    config: L3Config = store.config
    support = rotation_support(team_id, as_of_date, season_year, available_player_ids, starting_five, n_overtime_periods, role_ranks, store=store)
    inputs = _validate_inputs(team_id, as_of_date, season_year, available_player_ids, starting_five, n_overtime_periods, role_ranks)
    record = {
        "status": support.status,
        "unsupported_reason": support.unsupported_reason,
        "missing_inputs": support.missing_inputs,
        "team_id": inputs.team_id,
        "season_year": inputs.season,
        "forecast_cutoff": str(inputs.cutoff.date()),
        "cutoff_rule": "games dated on or after the cutoff date are excluded",
        "latest_included_game_date": None if support.latest_included_game_date is None else str(support.latest_included_game_date.date()),
        "model_version": config.model_version,
        "data_version": store.data_version,
        "random_state": random_state,
        "input_provenance": provenance,
        "starting_five": sorted(inputs.starters),
        "available_player_ids": sorted(inputs.available),
        "n_overtime_periods": inputs.n_overtime_periods,
        "overtime_policy": OVERTIME_POLICY if inputs.n_overtime_periods else None,
        "previous_season_fallback": support.previous_season_fallback,
        "support": {
            "n_pool_templates": len(support.pool),
            "n_current_season_templates": support.n_current_season_templates,
            "n_exact": support.n_exact,
            "n_transfer_feasible": support.n_transfer_feasible,
            "history_season": support.history_season,
        },
        "pool_mode": support.mode,
        "draw_trusted": support.draw_trusted,
        "mode": support.mode,
        "transferred": support.mode == "transfer",
        "donor": None,
        "identity_mapping": {},
        "segments": [],
        "lineup_changes": [],
        "spells": [],
        "minutes": {},
        "closing_lineup": [],
        "player_profiles": _profiles(support.pool, inputs.available),
    }
    if support.status != "supported":
        return record
    rng = np.random.default_rng(random_state)
    schedule = support.schedules[int(rng.integers(len(support.schedules)))]
    seconds = schedule.player_seconds()
    record.update(
        {
            "mode": schedule.mode,
            "transferred": schedule.mode == "transfer",
            "donor": {"game_id": schedule.donor.game_id, "game_date": str(schedule.donor.game_date.date()), "season": schedule.donor.season},
            "identity_mapping": dict(sorted(schedule.mapping.items())),
            "segments": [
                {"period": p, "start_s": s / 100, "end_s": e / 100, "duration_s": (e - s) / 100, "lineup": list(lineup)}
                for p, s, e, lineup in schedule.segments
            ],
            "lineup_changes": lineup_changes(schedule.segments),
            "spells": schedule_spells(schedule.segments),
            "minutes": {player: seconds.get(player, 0.0) / 60 for player in sorted(inputs.available)},
            "closing_lineup": sorted(schedule.mapping[p] for p in schedule.donor.closing_lineup),
        }
    )
    return record
