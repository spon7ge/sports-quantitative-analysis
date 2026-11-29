"""Rebuild continuous five-player intervals per team from cleaned PBP snapshots.

Snapshot semantics (verified against ``src/pbp_cleaning.py`` and examples):
``player_1..5`` belong to the row's ``teamTricode`` and ``opp_player_1..5`` to
the other team; both describe the five *after* the row is applied. Rows with
no team carry no snapshot.

The lineup in effect on ``[t, next_t)`` is the snapshot after the last event at
clock ``t``, so a batch of substitutions at one clock is one atomic transition
and intermediate fives never get positive duration.

The snapshots were produced by the same substitution replay that this module
reads, so they are not an independent source. Period-one openings are anchored
to box-score starters. Later openings are anchored when every opening player
records an action (or is substituted out) before first leaving the floor;
otherwise the opening is an inference that is accepted only if every player's
minutes reconcile with the box score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import REGULATION_PERIODS, L3Config, period_length_cs
from src.data import LINEUP_OPP, LINEUP_OWN, elapsed_cs

PLAYER_COLUMNS: tuple[str, ...] = ("p1", "p2", "p3", "p4", "p5")
# Off-ball fouls are often logged after the player has sat; they do not place him on the floor.
_OFF_COURT_FOUL_WORDS = ("technical", "flop", "bench", "delay")


@dataclass
class GameResult:
    segments: pd.DataFrame
    quality: pd.DataFrame
    reconciliation: pd.DataFrame


@dataclass
class _Row:
    elapsed: int
    lineup: tuple[int, ...] | None
    own_team: bool
    is_sub: bool
    person: int
    evidential: bool


def reconstruct_game(events: pd.DataFrame, box: pd.DataFrame, config: L3Config) -> GameResult:
    """Segments, per-team quality, and per-player reconciliation for one game."""
    game_id = str(box["game_id"].iloc[0]) if len(box) else str(events["gameId"].iloc[0])
    teams = box.drop_duplicates("team_id")[["team_id", "team_abbreviation"]].sort_values("team_id")
    meta = {
        "game_id": game_id,
        "season": str(box["season"].iloc[0]) if len(box) else "",
        "game_date": box["game_date"].iloc[0] if len(box) else pd.NaT,
    }
    if len(teams) != 2 or events.empty:
        reason = "box_team_count" if len(teams) != 2 else "missing_pbp"
        quality = pd.DataFrame([{**meta, "team_id": int(t), "accepted": False, "exclusion_reasons": reason} for t in teams["team_id"]])
        return GameResult(_empty_segments(), quality, pd.DataFrame())

    ordered = events.sort_values("actionId", kind="stable").reset_index(drop=True)
    elapsed = elapsed_cs(ordered["clock"], ordered["period"])
    game_reasons: list[str] = []
    if elapsed.isna().any():
        game_reasons.append("clock_out_of_bounds")
    elif elapsed.groupby(ordered["period"]).diff().lt(0).any():
        game_reasons.append("clock_not_monotone")
    if ordered["actionId"].duplicated().any():
        game_reasons.append("duplicate_action_id")
    n_periods = int(ordered["period"].max())

    segments, qualities, reconciliations = [], [], []
    for team_id, abbreviation in teams.itertuples(index=False):
        team_box = box[box["team_id"].eq(team_id)]
        segs, quality, recon = _reconstruct_team(
            ordered, elapsed, int(team_id), str(abbreviation), teams, team_box, n_periods, list(game_reasons), config
        )
        quality.update(meta)
        segs = segs.assign(**meta, team_id=int(team_id), team_abbreviation=str(abbreviation))
        segments.append(segs)
        qualities.append(quality)
        reconciliations.append(recon.assign(game_id=game_id, team_id=int(team_id)))
    segments_frame = pd.concat(segments, ignore_index=True) if segments else _empty_segments()
    quality_frame = pd.DataFrame(qualities)
    accepted = dict(zip(quality_frame["team_id"], quality_frame["accepted"], strict=True))
    if not segments_frame.empty:
        segments_frame["team_game_accepted"] = segments_frame["team_id"].map(accepted).astype(bool)
        inferred = segments_frame["opening_evidence"].eq("inferred")
        segments_frame.loc[inferred, "opening_evidence"] = np.where(
            segments_frame.loc[inferred, "team_game_accepted"], "inferred_validated", "inferred_unvalidated"
        )
    return GameResult(segments_frame, quality_frame, pd.concat(reconciliations, ignore_index=True))


def _reconstruct_team(ordered, elapsed, team_id, abbreviation, teams, team_box, n_periods, reasons, config):
    abbreviations = set(teams["team_abbreviation"])
    name_to_id = dict(zip(team_box["player_name"], team_box["player_id"], strict=True))
    roster = set(team_box["player_id"])
    starters = set(team_box.loc[team_box["starter"], "player_id"])

    box_total = float(team_box["seconds"].sum())
    box_overtimes = round((box_total / 5 - 2880) / 300)
    if REGULATION_PERIODS + box_overtimes != n_periods:
        reasons.append("period_count_mismatch_box")

    periods: dict[int, list[_Row]] = {}
    invalid_rows = 0
    team_text = ordered["teamTricode"].fillna("").astype(str).str.strip()
    own_values = ordered[list(LINEUP_OWN)].to_numpy(dtype=object)
    opp_values = ordered[list(LINEUP_OPP)].to_numpy(dtype=object)
    actions = ordered["actionType"].fillna("").astype(str).str.lower().to_numpy()
    subtypes = ordered["subType"].fillna("").astype(str).str.lower().to_numpy()
    persons = pd.to_numeric(ordered["personId"], errors="coerce").fillna(0).astype(int).to_numpy()
    period_values = ordered["period"].to_numpy()
    for index in range(len(ordered)):
        row_team = team_text.iat[index]
        if row_team not in abbreviations or pd.isna(elapsed.iat[index]):
            continue
        own = row_team == abbreviation
        names = own_values[index] if own else opp_values[index]
        ids = [name_to_id.get(name) if isinstance(name, str) else None for name in names]
        lineup = tuple(sorted(ids)) if None not in ids and len(set(ids)) == 5 and set(ids) <= roster else None
        invalid_rows += lineup is None
        action = actions[index]
        evidential = own and action not in ("ejection", "instant replay", "timeout", "period") and not (
            action == "foul" and any(word in subtypes[index] for word in _OFF_COURT_FOUL_WORDS)
        )
        periods.setdefault(int(period_values[index]), []).append(
            _Row(int(elapsed.iat[index]), lineup, own, own and action == "substitution", int(persons[index]), evidential)
        )
    if invalid_rows:
        reasons.append("invalid_lineup")
    if set(periods) != set(range(1, n_periods + 1)):
        reasons.append("missing_period")

    diagnostics = {"n_sub_rows": 0, "n_sub_disagreements": 0, "n_noop_subs": 0, "n_changes_without_sub": 0, "n_openings_inferred": 0, "n_unevidenced_opening_players": 0}
    max_gap = 0
    rows_out = []
    clock_broken = any(reason.startswith("clock_") for reason in reasons)
    for period in sorted(periods):
        rows = periods[period]
        if clock_broken or any(row.lineup is None for row in rows):
            continue
        length = period_length_cs(period)
        if rows[0].elapsed > 0 and rows[0].is_sub:
            reasons.append("opening_after_substitution")
            continue
        points: dict[int, tuple[int, ...]] = {0: rows[0].lineup} if rows[0].elapsed > 0 else {}
        for row in rows:
            points[row.elapsed] = row.lineup
        segments = _segments_from_points(points, length)
        times = [0, *sorted(points), length]
        max_gap = max(max_gap, int(np.max(np.diff(times))))
        _substitution_agreement(rows, diagnostics)
        evidence = _opening_evidence(period, rows, segments, starters, diagnostics, reasons)
        for start, end, lineup in segments:
            rows_out.append({"period": period, "start_cs": start, "end_cs": end, "lineup": lineup, "opening_evidence": evidence})

    seg_frame = _segment_frame(rows_out)
    recon = _reconcile(seg_frame, team_box)
    tolerance = config.minute_tolerance_seconds
    out_of_tolerance = int(recon["residual_seconds"].abs().gt(tolerance + 1e-9).sum()) if not recon.empty else 0
    if out_of_tolerance:
        reasons.append("minutes_mismatch")
    if seg_frame.empty:
        reasons.append("no_segments")
    covered = seg_frame.groupby("period")["duration_cs"].sum().to_dict() if not seg_frame.empty else {}
    if not reasons:
        # Invariants for an accepted team-game: every played period is fully covered.
        for period in range(1, n_periods + 1):
            if covered.get(period) != period_length_cs(period):
                raise AssertionError(f"period {period} coverage {covered.get(period)} for team {team_id}")
    unique_reasons = list(dict.fromkeys(reasons))
    quality = {
        "team_id": team_id,
        "team_abbreviation": abbreviation,
        "n_periods": n_periods,
        "n_overtime_periods": max(n_periods - REGULATION_PERIODS, 0),
        "accepted": not unique_reasons,
        "exclusion_reasons": ";".join(unique_reasons),
        "n_segments": int(len(seg_frame)),
        "n_lineup_changes": int(_count_changes(seg_frame)),
        "max_event_gap_seconds": max_gap / 100,
        "long_event_gap": max_gap / 100 > config.long_event_gap_seconds,
        "max_abs_minute_residual_seconds": float(recon["residual_seconds"].abs().max()) if not recon.empty else np.nan,
        "n_players_out_of_tolerance": out_of_tolerance,
        "box_team_seconds": box_total,
        "recon_team_seconds": float(recon["recon_seconds"].sum()) if not recon.empty else 0.0,
        **diagnostics,
    }
    return seg_frame, quality, recon


def _segments_from_points(points: dict[int, tuple[int, ...]], length: int) -> list[tuple[int, int, tuple[int, ...]]]:
    times = sorted(points)
    segments: list[tuple[int, int, tuple[int, ...]]] = []
    for position, start in enumerate(times):
        end = times[position + 1] if position + 1 < len(times) else length
        if end <= start:
            continue
        lineup = points[start]
        if segments and segments[-1][2] == lineup and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end, lineup)
        else:
            segments.append((start, end, lineup))
    return segments


def _substitution_agreement(rows: list[_Row], diagnostics: dict) -> None:
    # A substitution on the first team row has no observed pre-event five to compare with.
    previous = None if rows[0].is_sub else rows[0].lineup
    for row in rows:
        if previous is None:
            diagnostics["n_sub_rows"] += row.is_sub
            previous = row.lineup
            continue
        if row.is_sub:
            diagnostics["n_sub_rows"] += 1
            if row.lineup == previous:
                diagnostics["n_noop_subs"] += 1
            else:
                incoming = set(row.lineup) - set(previous)
                outgoing = set(previous) - set(row.lineup)
                if len(incoming) != 1 or outgoing != {row.person}:
                    diagnostics["n_sub_disagreements"] += 1
        elif row.lineup != previous:
            diagnostics["n_changes_without_sub"] += 1
        previous = row.lineup


def _opening_evidence(period, rows, segments, starters, diagnostics, reasons) -> str:
    opening = segments[0][2]
    if period == 1:
        if set(opening) != starters:
            reasons.append("period1_opening_differs_from_box_starters")
        return "box_starters"
    unevidenced = 0
    for player in opening:
        stint_end = next((start for start, _end, lineup in segments if player not in lineup), segments[-1][1])
        if not any(row.person == player and row.evidential and row.elapsed <= stint_end for row in rows):
            unevidenced += 1
    if unevidenced:
        diagnostics["n_openings_inferred"] += 1
        diagnostics["n_unevidenced_opening_players"] += unevidenced
        return "inferred"
    return "action"


def _segment_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return _empty_segments()
    frame = pd.DataFrame(rows)
    players = pd.DataFrame(frame.pop("lineup").tolist(), columns=list(PLAYER_COLUMNS), index=frame.index)
    frame = pd.concat([frame, players], axis=1)
    frame["duration_cs"] = frame["end_cs"] - frame["start_cs"]
    frame["segment_id"] = np.arange(len(frame))
    frame["lineup_id"] = frame[list(PLAYER_COLUMNS)].astype(str).agg("-".join, axis=1)
    return frame


def _empty_segments() -> pd.DataFrame:
    columns = ["period", "start_cs", "end_cs", "opening_evidence", *PLAYER_COLUMNS, "duration_cs", "segment_id", "lineup_id"]
    return pd.DataFrame(columns=columns)


def _count_changes(segments: pd.DataFrame) -> int:
    if segments.empty:
        return 0
    same_period = segments["period"].eq(segments["period"].shift())
    return int((same_period & segments["lineup_id"].ne(segments["lineup_id"].shift())).sum())


def player_seconds(segments: pd.DataFrame) -> pd.Series:
    if segments.empty:
        return pd.Series(dtype=float)
    long = segments.melt(id_vars=["duration_cs"], value_vars=list(PLAYER_COLUMNS), value_name="player_id")
    return long.groupby("player_id")["duration_cs"].sum() / 100


def _reconcile(segments: pd.DataFrame, team_box: pd.DataFrame) -> pd.DataFrame:
    recon = player_seconds(segments).rename("recon_seconds")
    box_seconds = team_box.set_index("player_id")["seconds"].rename("box_seconds")
    frame = pd.concat([recon, box_seconds], axis=1).fillna(0.0)
    frame.index.name = "player_id"
    frame = frame.reset_index()
    frame["residual_seconds"] = frame["recon_seconds"] - frame["box_seconds"]
    return frame


def build_spells(segments: pd.DataFrame) -> pd.DataFrame:
    """Continuous on-court spells. Spells end at period boundaries by definition."""
    keys = ["game_id", "team_id", "period"] if "game_id" in segments.columns else ["team_id", "period"]
    if segments.empty:
        return pd.DataFrame(columns=[*keys, "player_id", "spell_id", "start_cs", "end_cs", "duration_cs"])
    long = segments.melt(id_vars=[*keys, "start_cs", "end_cs"], value_vars=list(PLAYER_COLUMNS), value_name="player_id")
    long = long.sort_values([*keys, "player_id", "start_cs"], kind="mergesort").reset_index(drop=True)
    group = [*keys, "player_id"]
    previous_end = long.groupby(group)["end_cs"].shift()
    new_spell = previous_end.isna() | previous_end.ne(long["start_cs"])
    long["spell_id"] = new_spell.groupby([long[key] for key in group]).cumsum().astype(int) - 1
    spells = long.groupby([*group, "spell_id"], as_index=False).agg(start_cs=("start_cs", "min"), end_cs=("end_cs", "max"))
    spells["duration_cs"] = spells["end_cs"] - spells["start_cs"]
    return spells


def reconstruct_all(events: pd.DataFrame, box: pd.DataFrame, config: L3Config) -> GameResult:
    """Reconstruct every game that has both PBP and box rows."""
    box_games = {game_id: frame for game_id, frame in box.groupby("game_id", sort=False)}
    segments, quality, recon = [], [], []
    for game_id, game_events in events.groupby("gameId", sort=False):
        game_box = box_games.get(str(game_id))
        if game_box is None:
            quality.append(pd.DataFrame([{"game_id": str(game_id), "team_id": -1, "accepted": False, "exclusion_reasons": "missing_box"}]))
            continue
        result = reconstruct_game(game_events, game_box, config)
        segments.append(result.segments)
        quality.append(result.quality)
        recon.append(result.reconciliation)
    pbp_games = set(events["gameId"].astype(str))
    missing_pbp = box[~box["game_id"].isin(pbp_games)].drop_duplicates(["game_id", "team_id"])
    if not missing_pbp.empty:
        quality.append(missing_pbp[["game_id", "team_id", "season", "game_date"]].assign(accepted=False, exclusion_reasons="missing_pbp"))
    segments_frame = pd.concat(segments, ignore_index=True)
    order = ["game_id", "season", "game_date", "team_id", "team_abbreviation", "period", "segment_id", "lineup_id", *PLAYER_COLUMNS,
             "start_cs", "end_cs", "duration_cs", "opening_evidence", "team_game_accepted"]
    segments_frame = segments_frame[order]
    for column in ("start_s", "end_s", "duration_s"):
        segments_frame[column] = segments_frame[column.replace("_s", "_cs")] / 100
    return GameResult(segments_frame, pd.concat(quality, ignore_index=True), pd.concat(recon, ignore_index=True))
