"""One pregame Monte Carlo path through pace, minutes, attempts, and makes.

Layer 5 scores shooting conditional on attempts. Layer 4 scores attempts
conditional on a possession total and a rotation. The predictive distribution
of a box score is the mixture of those conditionals, so each draw here
resamples every layer that still has uncertainty:

- one paired Layer 1 possession sample
- one Layer 3 template, then one inverse-CDF minutes draw when quantiles exist
- one Layer 4 budget, with usage-rate posteriors drawn once
- one Layer 5 shooting draw, with conversion betas drawn once

The five layer packages are all named ``src`` and cannot import each other.
Callers pass the already-loaded functions in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Regulation only. Layer 1 draws no overtime possessions, so a fifth period
# on a rotation schedule has nowhere to put them.
PERIOD_SECONDS = 12 * 60
REGULATION_PERIODS = 4
REGULATION_SECONDS = PERIOD_SECONDS * REGULATION_PERIODS
_PERIOD_CS = PERIOD_SECONDS * 100
_REGULATION_CS = REGULATION_SECONDS * 100
_OFF_COLS = [f"off_{i}" for i in range(1, 6)]
_DEF_COLS = [f"def_{i}" for i in range(1, 6)]

QUANTILE_COLUMNS = ("q10", "q25", "q50", "q75", "q90")
LIMITATIONS = (
    "Each completed draw is one regulation shooting score. Rebounds, assists, turnovers, steals, and blocks are not sampled.",
    "Layer 1 samples are a paired possession cloud. Draws use each cloud member once when the cloud is at least as large as n_draws.",
    "Minutes quantiles are marginal. The retarget scales a draw so the team still fills the game clock.",
    "Without quantiles, minutes stay on the sampled template schedule.",
    "Layer 4 draws one historical attempt-rate donor and one gamma or beta usage draw. Layer 5 draws one beta and one binomial.",
    "A finite sample has Monte Carlo error. That error is not a calibration result.",
    "The official score, including overtime, is a different settlement than this regulation total.",
)


def simulate_pregame(
    *,
    n_draws: int,
    random_state: int,
    pace_home,
    pace_away,
    environment_at,
    draw_rotation,
    draw_opportunities,
    scenario_from_opportunities,
    draw_outcome,
    home_team_id: int,
    away_team_id: int,
    player_ids,
    retarget_rotation=None,
    minutes_quantiles: pd.DataFrame | None = None,
) -> dict:
    """Return paired score and player arrays for ``n_draws`` pregame paths."""
    draws = _positive_int(n_draws, "n_draws")
    seed = _positive_int(random_state, "random_state", allow_zero=True)
    home_id = _team_id(home_team_id, "home_team_id")
    away_id = _team_id(away_team_id, "away_team_id")
    if home_id == away_id:
        raise ValueError("home_team_id and away_team_id must differ")
    players = _player_ids(player_ids)
    home_pace, away_pace = _pace_cloud(pace_home, pace_away)
    quantile_rows = _quantiles(minutes_quantiles, retarget_rotation, home_id, away_id)
    indexes = _pace_indexes(draws, len(home_pace), seed)
    streams = np.random.SeedSequence(seed).spawn(draws)

    home_score, away_score = [], []
    points = {player_id: [] for player_id in players}
    threes = {player_id: [] for player_id in players}
    skipped: list[str] = []
    for draw_index, (pace_index, stream) in enumerate(zip(indexes, streams, strict=True)):
        children = stream.spawn(6)
        seeds = [_stream_seed(child) for child in children]
        rotations = {}
        failed = None
        for team_id, team_seed, minute_seed in (
            (home_id, seeds[0], seeds[2]),
            (away_id, seeds[1], seeds[3]),
        ):
            rotation = draw_rotation(team_id, team_seed)
            if rotation.get("status") != "supported":
                failed = str(rotation.get("unsupported_reason") or "rotation unsupported")
                break
            if quantile_rows is not None:
                rows = quantile_rows[quantile_rows["team_id"].eq(team_id)]
                try:
                    rotation = retarget_rotation(rotation, rows, random_state=minute_seed, mode="draw")
                except ValueError as error:
                    failed = str(error)
                    break
            rotations[team_id] = rotation
        if failed is not None:
            skipped.append(failed)
            continue
        opportunities = draw_opportunities(
            environment_at(int(pace_index)),
            rotations,
            seeds[4],
            sample_parameters=True,
        )
        if opportunities.get("status") != "supported":
            skipped.append(str(opportunities.get("unsupported_reason") or "opportunities unsupported"))
            continue
        outcome = draw_outcome(
            scenario_from_opportunities(opportunities, draw_index),
            seeds[5],
            n_draws=1,
            sample_parameters=True,
        )
        if outcome.get("status") != "supported":
            skipped.append(str(outcome.get("unsupported_reason") or "outcome unsupported"))
            continue
        draw = outcome["draws"][0]
        try:
            home_score.append(float(draw["teams"][home_id]["points"]))
            away_score.append(float(draw["teams"][away_id]["points"]))
        except (KeyError, TypeError) as error:
            raise ValueError("outcome draw is missing a team points total") from error
        present = draw.get("players") or {}
        for player_id in players:
            row = present.get(player_id)
            points[player_id].append(0.0 if row is None else float(row["points"]))
            threes[player_id].append(0.0 if row is None else float(row["fg3m"]))
    if not home_score:
        raise RuntimeError(f"no pregame draw completed; skipped {skipped[:5]}")
    return {
        "n_requested": draws,
        "n_completed": len(home_score),
        "skipped": skipped,
        "minutes_source": "minutes_quantile_draw" if quantile_rows is not None else "template_schedule",
        "parameter_source": "usage_posterior_and_shooting_beta_once_per_draw",
        "home_score": np.asarray(home_score, dtype=float),
        "away_score": np.asarray(away_score, dtype=float),
        "player_points": {player_id: np.asarray(values, dtype=float) for player_id, values in points.items()},
        "player_fg3m": {player_id: np.asarray(values, dtype=float) for player_id, values in threes.items()},
        "limitations": list(LIMITATIONS),
    }


def possession_schedule(pace_draw, home_schedule, away_schedule) -> pd.DataFrame:
    """Lay one pace draw across the two rotation schedules.

    ``pace_draw`` maps ``home`` and ``away`` to regulation possession counts.
    A fractional count is rounded to the nearest integer, with halves rounded
    away from zero. Each team's possessions sit on the midpoints of equal
    shares of the 48-minute clock, so a lineup's share of the possessions
    matches its share of the clock. The row is the five players on each side
    at that start, in the column order ``simulate_game`` already accepts.
    Rows are ordered by start time. Home goes first when both sides share a
    start, which is every row when the two counts are equal.
    """
    counts = _pace_draw(pace_draw)
    home = _schedule_segments(home_schedule, "home")
    away = _schedule_segments(away_schedule, "away")
    _reject_shared_players(home, away)
    rows = []
    for side, count, offense, defense in (
        ("home", counts["home"], home, away),
        ("away", counts["away"], away, home),
    ):
        other = "away" if side == "home" else "home"
        for index in range(count):
            elapsed_cs = (2 * index + 1) * _REGULATION_CS // (2 * count)
            period, local_cs = divmod(elapsed_cs, _PERIOD_CS)
            off = _lineup_at(offense, period + 1, local_cs, side)
            deff = _lineup_at(defense, period + 1, local_cs, other)
            row = {"offense_side": side, "period": period + 1, "_elapsed_cs": elapsed_cs}
            row.update(zip(_OFF_COLS, off, strict=True))
            row.update(zip(_DEF_COLS, deff, strict=True))
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["_side_order"] = frame["offense_side"].map({"home": 0, "away": 1})
    frame = frame.sort_values(["_elapsed_cs", "_side_order"], kind="mergesort")
    frame = frame.drop(columns=["_elapsed_cs", "_side_order"]).reset_index(drop=True)
    frame["period"] = frame["period"].astype(int)
    frame[_OFF_COLS + _DEF_COLS] = frame[_OFF_COLS + _DEF_COLS].astype(np.int64)
    return frame


def _pace_draw(pace_draw) -> dict[str, int]:
    if not isinstance(pace_draw, dict) or not {"home", "away"} <= set(pace_draw):
        raise ValueError("pace draw must map home and away to possession counts")
    return {side: _possession_count(pace_draw[side], side) for side in ("home", "away")}


def _possession_count(value, side: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"pace draw {side} possessions must be a positive finite number")
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"pace draw {side} possessions must be a positive finite number")
    # Halves round away from zero. A draw of 100.5 is 101 possessions, not 100.
    count = int(np.floor(number + 0.5))
    if count < 1:
        raise ValueError(f"pace draw {side} possessions round to nothing")
    return count


def _schedule_segments(schedule, side: str) -> list[tuple[int, int, int, tuple[int, ...]]]:
    if not isinstance(schedule, dict) or "segments" not in schedule:
        raise ValueError(f"{side} schedule must include segments")
    if schedule.get("status") not in (None, "supported"):
        reason = schedule.get("unsupported_reason") or "unsupported"
        raise ValueError(f"{side} schedule is unsupported: {reason}")
    by_period: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {}
    for segment in schedule["segments"]:
        period = int(segment["period"])
        if period < 1 or period > REGULATION_PERIODS:
            continue
        lineup = tuple(sorted(int(player) for player in segment["lineup"]))
        if len(lineup) != 5 or len(set(lineup)) != 5 or any(player <= 0 for player in lineup):
            raise ValueError(f"{side} schedule has a segment without five unique players")
        start_cs = int(round(float(segment["start_s"]) * 100.0))
        end_cs = int(round(float(segment["end_s"]) * 100.0))
        if end_cs <= start_cs or start_cs < 0 or end_cs > _PERIOD_CS:
            raise ValueError(f"{side} schedule has a segment outside period {period}")
        by_period.setdefault(period, []).append((start_cs, end_cs, lineup))
    missing = set(range(1, REGULATION_PERIODS + 1)) - set(by_period)
    if missing:
        raise ValueError(f"{side} schedule does not cover period {min(missing)}")
    covered = []
    for period in range(1, REGULATION_PERIODS + 1):
        cursor = 0
        for start_cs, end_cs, lineup in sorted(by_period[period]):
            if start_cs != cursor:
                raise ValueError(f"{side} schedule does not cover period {period}")
            cursor = end_cs
            covered.append((period, start_cs, end_cs, lineup))
        if cursor != _PERIOD_CS:
            raise ValueError(f"{side} schedule does not cover period {period}")
    return covered


def _lineup_at(segments, period: int, local_cs: int, side: str) -> tuple[int, ...]:
    for seg_period, start_cs, end_cs, lineup in segments:
        if seg_period == period and start_cs <= local_cs < end_cs:
            return lineup
    raise ValueError(f"{side} schedule has no lineup at period {period}")


def _reject_shared_players(home, away) -> None:
    overlap = {player for *_, lineup in home for player in lineup} & {player for *_, lineup in away for player in lineup}
    if overlap:
        raise ValueError(f"both schedules use player ids {sorted(overlap)}")


def _pace_indexes(n_draws: int, cloud_size: int, random_state: int) -> np.ndarray:
    sequence = np.random.SeedSequence([random_state, cloud_size, n_draws])
    rng = np.random.default_rng(sequence)
    return rng.choice(cloud_size, size=n_draws, replace=n_draws > cloud_size)


def _stream_seed(sequence) -> int:
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _pace_cloud(pace_home, pace_away):
    home = np.asarray(pace_home, dtype=float)
    away = np.asarray(pace_away, dtype=float)
    if home.ndim != 1 or away.ndim != 1 or home.shape != away.shape or home.size == 0:
        raise ValueError("pace_home and pace_away must be nonempty paired vectors")
    if not np.isfinite(home).all() or not np.isfinite(away).all():
        raise ValueError("pace samples must be finite")
    return home, away


def _quantiles(frame, retarget_rotation, home_id: int, away_id: int):
    if frame is None:
        return None
    if retarget_rotation is None:
        raise ValueError("retarget_rotation is required when minutes quantiles are supplied")
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("minutes_quantiles must be a DataFrame")
    required = {"team_id", "player_id", *QUANTILE_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"minutes quantiles are missing {sorted(missing)}")
    rows = frame.copy()
    rows["team_id"] = rows["team_id"].astype(int)
    rows["player_id"] = rows["player_id"].astype(int)
    if rows.duplicated(["team_id", "player_id"]).any():
        raise ValueError("minutes quantiles have duplicate team and player rows")
    present = set(rows["team_id"])
    if not {home_id, away_id} <= present:
        raise ValueError("minutes quantiles must include both teams")
    values = rows.loc[:, QUANTILE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("minutes quantiles must be finite")
    return rows


def _player_ids(player_ids) -> list[int]:
    players = [int(player_id) for player_id in player_ids]
    if any(not _is_int(player_id) for player_id in player_ids):
        raise ValueError("player_ids must be integers")
    if len(set(players)) != len(players):
        raise ValueError("player_ids contains duplicates")
    return players


def _team_id(value, name: str) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _positive_int(value, name: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if int(value) < 0 or (int(value) == 0 and not allow_zero):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)
