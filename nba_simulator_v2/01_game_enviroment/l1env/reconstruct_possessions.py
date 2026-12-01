"""Possession reconstruction from NBA live play-by-play.

A possession is a maximal span in which one team controls the ball within a
period. Offensive rebounds continue a possession, which matches the box-score
estimate ``FGA - OREB + TOV + 0.44 * FTA``.

The reconstruction is a state machine over events in feed order:

* *Reveal* events (FGA, heave, turnover, non-technical free throw) show which
  team has the ball.
* *Transfer* events (made FG, turnover, made final free throw of a regular
  trip, jump ball, foul by the offense) record the moment the ball would
  change hands. The transfer only takes effect when the other team reveals
  possession, so an and-one free throw or a retained ball cancels it.
* A *live* rebound after a missed FG or a missed final regular free throw is
  offensive (same team) or defensive (other team, immediate change). Rebounds
  after missed non-final, technical, or flagrant free throws are dead-ball
  bookkeeping and are ignored.
* If the other team reveals possession with no transfer recorded, the change
  is inferred and both adjacent possessions are marked duration-invalid.

See docs/possession_reconstruction.md for the full rule list.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from l1env.config import (
    OT_SECONDS,
    PERIOD_SECONDS,
    REGULATION_PERIODS,
    ReconstructionConfig,
)

log = logging.getLogger(__name__)

_CLOCK = re.compile(r"^PT(\d+)M(\d+(?:\.\d+)?)S$")
_FT_OF = re.compile(r"(\d+) of (\d+)")
_TEAM_ID_MIN = 1610612000
_TEAM_ID_MAX = 1610612999
_SIDE = {"h": "home", "v": "away"}
_OTHER = {"home": "away", "away": "home"}


def parse_clock(clock: str) -> float:
    """Seconds remaining in the period from an ISO-8601 feed clock."""
    match = _CLOCK.match(clock)
    if match is None:
        raise ValueError(f"unparseable clock {clock!r}")
    return int(match.group(1)) * 60 + float(match.group(2))


def period_length(period: int) -> float:
    return PERIOD_SECONDS if period <= REGULATION_PERIODS else OT_SECONDS


def period_start_elapsed(period: int) -> float:
    if period <= REGULATION_PERIODS:
        return (period - 1) * PERIOD_SECONDS
    return REGULATION_PERIODS * PERIOD_SECONDS + (period - REGULATION_PERIODS - 1) * OT_SECONDS


def elapsed_seconds(period: int, remaining: float) -> float:
    """Game seconds elapsed since tipoff."""
    return period_start_elapsed(period) + period_length(period) - remaining


# ---------------------------------------------------------------------------
# fact_pbp_events
# ---------------------------------------------------------------------------


def _ft_kind(sub_type: pd.Series) -> pd.Series:
    kind = pd.Series("regular", index=sub_type.index, dtype="object")
    kind[sub_type.str.contains("Technical", na=False)] = "technical"
    kind[sub_type.str.contains("Flagrant", na=False)] = "flagrant"
    kind[sub_type.str.contains("Clear Path", na=False)] = "clear_path"
    return kind


def _team_ids(raw: pd.DataFrame) -> pd.DataFrame:
    """Home/away team ids per game from feed ``location`` codes."""
    person_is_team = raw["personId"].between(_TEAM_ID_MIN, _TEAM_ID_MAX)
    team = raw["teamId"].where(raw["teamId"] > 0, raw["personId"].where(person_is_team))
    known = raw.assign(_team=team)[team.notna() & raw["location"].isin(["h", "v"])]
    counts = known.groupby(["gameId", "location", "_team"]).size().rename("n").reset_index()
    top = counts.sort_values("n", ascending=False).drop_duplicates(["gameId", "location"])
    wide = top.pivot(index="gameId", columns="location", values="_team")
    wide = wide.reindex(index=raw["gameId"].unique(), columns=["h", "v"])
    return wide.rename(columns={"h": "home_team_id", "v": "away_team_id"}).astype("Int64")


def standardize_events(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per feed event with typed, side-resolved fields."""
    frame = raw.sort_values(["gameId", "actionId"], kind="stable").reset_index(drop=True)
    ids = _team_ids(frame)
    remaining = frame["clock"].map(parse_clock)
    period = frame["period"].astype(int)
    starts = period.map(period_start_elapsed)
    lengths = period.map(period_length)
    side = frame["location"].map(_SIDE)
    action = frame["actionType"].fillna("")
    sub = frame["subType"].fillna("")
    desc = frame["description"].fillna("")
    is_ft = action.eq("Free Throw")
    ft_of = sub.str.extract(_FT_OF).astype("float")
    is_fga = action.isin(["Made Shot", "Missed Shot"])
    made = action.eq("Made Shot") | (is_ft & ~desc.str.startswith("MISS"))

    out = pd.DataFrame(
        {
            "game_id": frame["gameId"].astype(str),
            "event_seq": frame.groupby("gameId").cumcount().astype(int),
            "action_id": frame["actionId"].astype(int),
            "period": period,
            "clock_remaining": remaining,
            "elapsed": starts + lengths - remaining,
            "side": side,
            "action_type": action,
            "sub_type": sub,
            "description": desc,
            "person_id": frame["personId"].astype("Int64"),
            "is_fga": is_fga,
            "is_heave": action.eq("Heave"),
            "is_ft": is_ft,
            "made": made,
            "shot_value": frame["shotValue"].fillna(0).astype(int),
            "ft_kind": _ft_kind(sub).where(is_ft),
            "ft_index": ft_of[0].where(is_ft).fillna(1).where(is_ft),
            "ft_total": ft_of[1].where(is_ft).fillna(1).where(is_ft),
            "is_steal": action.eq("") & desc.str.contains("STEAL", na=False),
            "score_home": frame["scoreHome"].astype("Int64"),
            "score_away": frame["scoreAway"].astype("Int64"),
        }
    )
    out = out.join(ids, on="game_id")
    team = np.where(side.eq("home"), out["home_team_id"], np.where(side.eq("away"), out["away_team_id"], pd.NA))
    out["team_id"] = pd.array(team, dtype="Int64")
    out["points"] = np.where(out["made"] & out["is_fga"], out["shot_value"], 0) + np.where(
        out["made"] & out["is_ft"], 1, 0
    )
    return out


# ---------------------------------------------------------------------------
# Possession state machine
# ---------------------------------------------------------------------------


@dataclass
class _Transfer:
    elapsed: float
    reason: str
    next_start: str


@dataclass
class _Acc:
    start_elapsed: float
    start_reason: str
    start_seq: int
    score_home: int
    score_away: int
    inferred_start: bool = False
    points: int = 0
    tech_points: dict = field(default_factory=lambda: {"home": 0, "away": 0})
    fga: int = 0
    fgm: int = 0
    fg3a: int = 0
    fta: int = 0
    ftm: int = 0
    tov: int = 0
    n_oreb: int = 0
    shooting_foul_sides: set = field(default_factory=set)


_START_REASON = {
    "made_fg": "made_fg",
    "made_ft": "made_ft",
    "def_rebound": "def_rebound",
    "jump_ball": "jump_ball",
    "foul_change": "foul_change",
    "inferred": "inferred",
}


class _GameReconstructor:
    def __init__(self, cfg: ReconstructionConfig) -> None:
        self.cfg = cfg
        self.rows: list[dict] = []

    def run(self, ev: pd.DataFrame) -> list[dict]:
        # The running score is rebuilt from event points rather than the feed's
        # scoreHome/scoreAway, which are corrupted in a handful of games while
        # event points reconcile to box scores.
        self.score = (0, 0)
        for period, block in ev.groupby("period", sort=True):
            self._period(int(period), block)
        return self.rows

    def _period(self, period: int, block: pd.DataFrame) -> None:
        self.period = period
        self.period_end = period_start_elapsed(period) + period_length(period)
        self.cur: str | None = None
        self.pending: _Transfer | None = None
        self.last_miss: str | None = None
        self.last_t = period_start_elapsed(period)
        first_seq = int(block["event_seq"].iloc[0])
        self.acc = _Acc(period_start_elapsed(period), "period_start", first_seq, *self.score)
        for row in block.itertuples(index=False):
            if row.action_type != "period":
                self._event(row)
                if row.action_type not in ("Substitution", "Timeout", "Instant Replay", "Ejection"):
                    self.last_t = row.elapsed
            if row.points:
                h, a = self.score
                self.score = (h + row.points, a) if row.side == "home" else (h, a + row.points)
        self._close_period(int(block["event_seq"].iloc[-1]))

    # -- event handling ---------------------------------------------------

    def _event(self, row) -> None:
        a, side = row.action_type, row.side
        if side not in ("home", "away"):
            return
        if a == "Rebound":
            self._rebound(row)
        elif a in ("Made Shot", "Missed Shot", "Heave", "Turnover"):
            self._reveal(side, row)
            self._own_action(row)
        elif a == "Free Throw":
            if row.ft_kind == "technical":
                self.acc.tech_points[side] += int(row.points)
            else:
                self._reveal(side, row)
                self._free_throw(row)
        elif a == "Foul":
            self._foul(row)
        elif a == "Jump Ball":
            if self.cur is not None and self.pending is None:
                self.pending = _Transfer(row.elapsed, "jump_ball", "jump_ball")
        elif row.is_steal:
            if self.pending is not None and self.pending.reason == "turnover":
                self.pending.next_start = "turnover_live"

    def _reveal(self, side: str, row) -> None:
        if self.cur is None:
            self.cur = side
        elif side != self.cur:
            if self.pending is not None:
                p = self.pending
                self._change(p.elapsed, p.reason, p.next_start, int(row.event_seq), inferred=False)
            else:
                self._change(self.last_t, "inferred", "inferred", int(row.event_seq), inferred=True)
        self.pending = None

    def _own_action(self, row) -> None:
        acc = self.acc
        if row.action_type == "Turnover":
            acc.tov += 1
            self.last_miss = None
            self.pending = _Transfer(row.elapsed, "turnover", "turnover_dead")
        elif row.action_type == "Heave":
            self.last_miss = "fg"
        else:
            acc.fga += 1
            acc.fg3a += int(row.shot_value == 3)
            if row.made:
                acc.fgm += 1
                acc.points += int(row.points)
                self.last_miss = None
                self.pending = _Transfer(row.elapsed, "made_fg", "made_fg")
            else:
                self.last_miss = "fg"

    def _free_throw(self, row) -> None:
        acc = self.acc
        acc.fta += 1
        acc.ftm += int(row.made)
        acc.points += int(row.points)
        final = row.ft_index >= row.ft_total
        if row.ft_kind in ("flagrant", "clear_path"):
            # Shooting team keeps the ball after the trip.
            self.last_miss = None
        elif not final:
            self.last_miss = None if row.made else "ft_dead"
        elif row.made:
            self.last_miss = None
            self.pending = _Transfer(row.elapsed, "made_ft", "made_ft")
        else:
            self.last_miss = "ft_live"

    def _rebound(self, row) -> None:
        if self.last_miss not in ("fg", "ft_live"):
            return
        self.last_miss = None
        if self.cur is None:
            self.cur = row.side
        elif row.side == self.cur:
            self.acc.n_oreb += 1
            self.pending = None
        else:
            self._change(row.elapsed, "def_rebound", "def_rebound", int(row.event_seq), inferred=False)
            self.pending = None

    def _foul(self, row) -> None:
        sub = row.sub_type
        if "Technical" in sub or "Double" in sub:
            return
        if "Shooting" in sub:
            self.acc.shooting_foul_sides.add(row.side)
        if self.cur is not None and row.side == self.cur and self.pending is None:
            self.pending = _Transfer(row.elapsed, "foul_change", "foul_change")

    # -- possession bookkeeping ------------------------------------------

    def _emit(self, end_elapsed: float, outcome: str, end_seq: int, end_period: bool, inferred_end: bool) -> None:
        acc, side = self.acc, self.cur
        if side is None:
            return
        duration = end_elapsed - acc.start_elapsed
        margin = acc.score_home - acc.score_away
        self.rows.append(
            {
                "period": self.period,
                "offense_side": side,
                "start_elapsed": acc.start_elapsed,
                "end_elapsed": end_elapsed,
                "start_clock": self.period_end - acc.start_elapsed,
                "end_clock": self.period_end - end_elapsed,
                "duration_s": duration,
                "score_home_start": acc.score_home,
                "score_away_start": acc.score_away,
                "score_margin_start": margin if side == "home" else -margin,
                "points": acc.points,
                "technical_points_off": acc.tech_points[side],
                "technical_points_def": acc.tech_points[_OTHER[side]],
                "fga": acc.fga,
                "fgm": acc.fgm,
                "fg3a": acc.fg3a,
                "fta": acc.fta,
                "ftm": acc.ftm,
                "tov": acc.tov,
                "n_oreb": acc.n_oreb,
                "outcome": outcome,
                "start_reason": acc.start_reason,
                "turnover_flag": acc.tov > 0,
                "shooting_foul_flag": bool(acc.shooting_foul_sides - {side}),
                "offensive_rebound_flag": acc.n_oreb > 0,
                "end_period_flag": end_period,
                "change_inferred": acc.inferred_start or inferred_end,
                "start_event_seq": acc.start_seq,
                "end_event_seq": end_seq,
            }
        )

    def _change(self, at: float, outcome: str, next_start: str, seq: int, inferred: bool) -> None:
        self._emit(at, outcome, seq, end_period=False, inferred_end=inferred)
        self.cur = _OTHER[self.cur]
        self.acc = _Acc(at, next_start, seq, *self.score, inferred_start=inferred)

    def _close_period(self, last_seq: int) -> None:
        if self.cur is None:
            return
        p = self.pending
        if p is not None and p.elapsed < self.period_end:
            self._change(p.elapsed, p.reason, p.next_start, last_seq, inferred=False)
            self._emit(self.period_end, "period_end", last_seq, end_period=True, inferred_end=False)
        elif p is not None:
            self._emit(p.elapsed, p.reason, last_seq, end_period=False, inferred_end=False)
        else:
            self._emit(self.period_end, "period_end", last_seq, end_period=True, inferred_end=False)


def _validity(poss: pd.DataFrame, cfg: ReconstructionConfig) -> pd.DataFrame:
    reason = pd.Series("", index=poss.index, dtype="object")
    reason[poss["duration_s"] > cfg.max_valid_duration_s] = "too_long"
    reason[poss["duration_s"] <= 0] = "zero_duration"
    reason[poss["change_inferred"] | poss["outcome"].eq("inferred")] = "inferred"
    reason[poss["end_period_flag"]] = "period_end"
    poss["invalid_reason"] = reason
    poss["duration_valid_flag"] = reason.eq("")
    return poss


_POSSESSION_COLUMNS = [
    "period", "offense_side", "start_elapsed", "end_elapsed", "start_clock", "end_clock",
    "duration_s", "score_home_start", "score_away_start", "score_margin_start", "points",
    "technical_points_off", "technical_points_def", "fga", "fgm", "fg3a", "fta", "ftm",
    "tov", "n_oreb", "outcome", "start_reason", "turnover_flag", "shooting_foul_flag",
    "offensive_rebound_flag", "end_period_flag", "change_inferred", "start_event_seq",
    "end_event_seq",
]


def reconstruct_game(events: pd.DataFrame, cfg: ReconstructionConfig | None = None) -> pd.DataFrame:
    """Possessions for a single game's standardized events."""
    cfg = cfg or ReconstructionConfig()
    if events["game_id"].nunique() != 1:
        raise ValueError("reconstruct_game expects exactly one game")
    rows = _GameReconstructor(cfg).run(events.sort_values("event_seq"))
    poss = pd.DataFrame(rows, columns=_POSSESSION_COLUMNS)
    poss.insert(0, "game_id", events["game_id"].iloc[0])
    poss.insert(1, "possession_id", np.arange(1, len(poss) + 1))
    home, away = events["home_team_id"].iloc[0], events["away_team_id"].iloc[0]
    is_home = poss["offense_side"].eq("home")
    poss["offensive_team_id"] = pd.array(np.where(is_home, home, away), dtype="Int64")
    poss["defensive_team_id"] = pd.array(np.where(is_home, away, home), dtype="Int64")
    poss["home_team_id"] = home
    poss["away_team_id"] = away
    poss["is_overtime"] = poss["period"] > REGULATION_PERIODS
    return _validity(poss, cfg)


def reconstruct_possessions(events: pd.DataFrame, cfg: ReconstructionConfig | None = None) -> pd.DataFrame:
    """fact_possessions for every game in ``events`` (standardized)."""
    cfg = cfg or ReconstructionConfig()
    parts = []
    for i, (_, game) in enumerate(events.groupby("game_id", sort=True)):
        parts.append(reconstruct_game(game, cfg))
        if (i + 1) % 1000 == 0:
            log.info("reconstructed %d games", i + 1)
    return pd.concat(parts, ignore_index=True)
