"""Team possessions and the per-event game state they sit in.

A possession ends on a made field goal (or the last free throw of an and-one),
a defensive rebound, a turnover, a made last free throw of a regular trip, or
the end of the period. An offensive rebound stays on the same possession.

Rules that are not obvious from the feed:

- A rebound after a missed non-final free throw is the lane placeholder the
  feed logs between free throws. It is not a live rebound.
- Technical free throws do not move the ball. Their points are tracked as
  neutral points, outside any possession.
- Flagrant and clear-path free throws keep the ball with the shooting team.
- A free throw by the team that just scored, at the same clock, before the
  other team has done anything, is an and-one and reopens the scoring trip.
- When the offense changes with no ending event between, the trip is split and
  marked ``implicit``. Those are counted per game in the quality table.
- A possession with no offensive action (only fouls, subs, timeouts) when the
  period ends is not counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_OFFENSE_ACTIONS = {"made_shot", "missed_shot", "heave", "turnover", "free_throw"}
_POSSESSION_COLUMNS = (
    "game_id",
    "possession_id",
    "period",
    "half",
    "offense_side",
    "offense_team_id",
    "defense_team_id",
    "start_event_seq",
    "end_event_seq",
    "start_elapsed",
    "end_elapsed",
    "duration_s",
    "start_period_remaining",
    "score_home_start",
    "score_away_start",
    "offense_margin_start",
    "points",
    "fga",
    "fgm",
    "fg3a",
    "fg3m",
    "fta",
    "ftm",
    "tov",
    "oreb",
    "end_reason",
    "start_reason",
    "and_one",
    "relabeled",
)


@dataclass
class _Trip:
    offense: str
    period: int
    start_index: int
    start_elapsed: float
    start_reason: str
    end_index: int = -1
    end_elapsed: float = np.nan
    end_reason: str = ""
    has_action: bool = False
    and_one: bool = False
    relabeled: bool = False
    stats: dict = field(
        default_factory=lambda: dict.fromkeys(
            ("points", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "tov", "oreb"), 0
        )
    )


def _other(side: str) -> str:
    return "away" if side == "home" else "home"


def build_possessions(
    events: pd.DataFrame, games: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(team_possessions, game_state_history)`` for canonical events."""

    teams = games.set_index("game_id")[["home_team_id", "away_team_id"]]
    possessions: list[pd.DataFrame] = []
    states: list[pd.DataFrame] = []
    for game_id, game in events.groupby("game_id", sort=False):
        trips, owner, neutral = _walk_game(game)
        state = _game_state(game, trips, owner, neutral)
        states.append(state)
        possessions.append(
            _possession_frame(str(game_id), game, trips, teams.loc[game_id])
        )
    team_possessions = (
        pd.concat(possessions, ignore_index=True)
        if possessions
        else pd.DataFrame(columns=list(_POSSESSION_COLUMNS))
    )
    return team_possessions, pd.concat(states, ignore_index=True)


def _walk_game(game: pd.DataFrame) -> tuple[list[_Trip], np.ndarray, np.ndarray]:
    kind = game["event_type"].to_numpy()
    side = game["side"].to_numpy()
    period = game["period"].to_numpy()
    elapsed = game["elapsed_s"].to_numpy(dtype=float)
    points = game["points"].to_numpy()
    shot_value = game["shot_value"].fillna(0).to_numpy()
    shot_made = game["shot_made"].fillna(False).to_numpy(dtype=bool)
    ft_kind = game["ft_kind"].fillna("").to_numpy()
    ft_final = (
        (game["ft_number"] == game["ft_total"]).fillna(False).to_numpy(dtype=bool)
    )
    ft_made = game["ft_made"].fillna(False).to_numpy(dtype=bool)

    trips: list[_Trip] = []
    owner = np.full(len(game), -1)
    neutral = np.zeros(len(game), dtype=bool)
    current: _Trip | None = None
    period_start = 0.0
    lane_rebound_next = False

    def close(trip: _Trip, index: int, reason: str) -> None:
        trip.end_index, trip.end_elapsed, trip.end_reason = (
            index,
            elapsed[index],
            reason,
        )
        if trip.has_action:
            trips.append(trip)

    def open_after(index: int, offense: str, reason: str) -> _Trip:
        return _Trip(offense, int(period[index]), index, elapsed[index], reason)

    for i in range(len(game)):
        k, s = kind[i], side[i]
        if k == "period_start":
            current, period_start, lane_rebound_next = None, elapsed[i], False
            continue
        if k == "period_end":
            if current is not None:
                close(current, i, "period_end")
                owner[i] = len(trips) - 1 if current.has_action else -1
            current = None
            continue
        if k == "free_throw" and ft_kind[i] == "technical":
            neutral[i] = True
            continue
        if k == "rebound" and s is not None:
            if lane_rebound_next or current is None:
                lane_rebound_next = False
                continue
            if s == current.offense:
                current.stats["oreb"] += 1
            else:
                close(current, i, "def_rebound")
                current = open_after(i, s, "def_rebound")
            continue
        if k not in _OFFENSE_ACTIONS or s is None:
            continue

        if current is None:
            current = _Trip(s, int(period[i]), i, period_start, "period_start")
        elif s != current.offense:
            last = trips[-1] if trips else None
            if (
                not current.has_action
                and k == "free_throw"
                and last is not None
                and last.offense == s
                and last.end_reason == "made_fg"
                and elapsed[last.end_index] == elapsed[i]
            ):
                trips.pop()
                last.and_one = True
                current = last
            elif not current.has_action:
                current.offense, current.relabeled = s, True
            else:
                close(current, i, "implicit")
                current = open_after(i, s, "implicit")

        current.has_action = True
        stats = current.stats
        owner[i] = len(trips)
        if k in ("made_shot", "missed_shot", "heave"):
            stats["fga"] += 1
            stats["fg3a"] += int(shot_value[i] == 3)
            lane_rebound_next = False
            if shot_made[i]:
                stats["fgm"] += 1
                stats["fg3m"] += int(shot_value[i] == 3)
                stats["points"] += int(points[i])
                close(current, i, "made_fg")
                current = open_after(i, _other(s), "after_made_fg")
        elif k == "turnover":
            stats["tov"] += 1
            close(current, i, "turnover")
            current = open_after(i, _other(s), "after_turnover")
        else:
            stats["fta"] += 1
            stats["ftm"] += int(ft_made[i])
            stats["points"] += int(points[i])
            lane_rebound_next = not ft_final[i] and not ft_made[i]
            if ft_final[i] and ft_made[i] and ft_kind[i] == "regular":
                close(current, i, "ft")
                current = open_after(i, _other(s), "after_ft")
    if current is not None and current.has_action:
        close(current, len(game) - 1, "game_end")
    return trips, owner, neutral


def _possession_frame(
    game_id: str, game: pd.DataFrame, trips: list[_Trip], teams
) -> pd.DataFrame:
    seq = game["event_seq"].to_numpy()
    remaining = game["period_remaining_s"].to_numpy(dtype=float)
    points = game["points"].to_numpy()
    side = game["side"].to_numpy()
    home_after = np.cumsum(np.where(side == "home", points, 0))
    away_after = np.cumsum(np.where(side == "away", points, 0))
    records = []
    for number, trip in enumerate(trips, start=1):
        start = trip.start_index
        # A trip opened by the period start has not seen its first row yet.
        before = trip.start_reason == "period_start"
        home = home_after[start] - (
            points[start] if before and side[start] == "home" else 0
        )
        away = away_after[start] - (
            points[start] if before and side[start] == "away" else 0
        )
        offense_id = (
            teams["home_team_id"] if trip.offense == "home" else teams["away_team_id"]
        )
        defense_id = (
            teams["away_team_id"] if trip.offense == "home" else teams["home_team_id"]
        )
        records.append(
            {
                "game_id": game_id,
                "possession_id": number,
                "period": trip.period,
                "half": 1 if trip.period <= 2 else 2,
                "offense_side": trip.offense,
                "offense_team_id": offense_id,
                "defense_team_id": defense_id,
                "start_event_seq": int(seq[start]),
                "end_event_seq": int(seq[trip.end_index]),
                "start_elapsed": trip.start_elapsed,
                "end_elapsed": trip.end_elapsed,
                "duration_s": trip.end_elapsed - trip.start_elapsed,
                "start_period_remaining": remaining[start]
                if not before
                else (720.0 if trip.period <= 4 else 300.0),
                "score_home_start": int(home),
                "score_away_start": int(away),
                "offense_margin_start": int(home - away)
                if trip.offense == "home"
                else int(away - home),
                **trip.stats,
                "end_reason": trip.end_reason,
                "start_reason": trip.start_reason,
                "and_one": trip.and_one,
                "relabeled": trip.relabeled,
            }
        )
    frame = pd.DataFrame.from_records(records, columns=list(_POSSESSION_COLUMNS))
    for column in ("offense_team_id", "defense_team_id"):
        frame[column] = frame[column].astype("Int64")
    return frame


def _game_state(
    game: pd.DataFrame, trips: list[_Trip], owner: np.ndarray, neutral: np.ndarray
) -> pd.DataFrame:
    side = game["side"].to_numpy()
    points = game["points"].to_numpy()
    home_after = np.cumsum(np.where(side == "home", points, 0))
    away_after = np.cumsum(np.where(side == "away", points, 0))
    home_before = home_after - np.where(side == "home", points, 0)
    away_before = away_after - np.where(side == "away", points, 0)
    possession = pd.array(np.where(owner >= 0, owner + 1, 0), dtype="Int64")
    possession[owner < 0] = pd.NA
    # Between possession-owning rows (fouls, subs, timeouts), the trip in play
    # is the last one that took an offensive action in the same period.
    filled = pd.Series(possession).groupby(game["period"].to_numpy()).ffill()
    offense = filled.map(
        lambda number: trips[int(number) - 1].offense if pd.notna(number) else None
    )
    feed_home = game["score_home_feed"].to_numpy(dtype=float, na_value=np.nan)
    feed_away = game["score_away_feed"].to_numpy(dtype=float, na_value=np.nan)
    mismatch = (
        np.isfinite(feed_home)
        & np.isfinite(feed_away)
        & ((feed_home != home_after) | (feed_away != away_after))
    )
    return pd.DataFrame(
        {
            "game_id": game["game_id"].to_numpy(),
            "event_seq": game["event_seq"].to_numpy(),
            "period": game["period"].to_numpy(),
            "period_remaining_s": game["period_remaining_s"].to_numpy(),
            "elapsed_s": game["elapsed_s"].to_numpy(),
            "score_home_before": home_before,
            "score_away_before": away_before,
            "score_home_after": home_after,
            "score_away_after": away_after,
            "margin_home_after": home_after - away_after,
            "feed_score_mismatch": mismatch,
            "possession_id": filled.to_numpy(),
            "offense_side": offense.to_numpy(),
            "neutral_points": np.where(neutral, points, 0),
        }
    )
