"""Cleaned play-by-play to chance-level and rebound-level records.

Possession boundaries come from Layer 1's state machine (offensive rebounds
continue a possession). Inside a possession, a *chance* is one terminal
action by the offense: a field-goal attempt, a free-throw trip that has no
FGA (a fouled miss or a bonus foul), or a turnover. An offensive rebound
starts a new chance in the same possession.

The live feed in this repo has no assist person id, so the assister is
resolved from the description's "(Name N AST)" token against the shooter's
on-court teammates, then against the team's game roster.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import SHOT_AREA_ZONE, STATS, GameStateBins, ensure_l1_importable

_AST = re.compile(r"\(([^()]+?) \d+ AST\)")
_INITIAL = re.compile(r"^([a-z]+)\.\s+(.+)$")
_TEAM_ID_MIN = 1610612000
_TEAM_ID_MAX = 1610612999
_LINEUP = [f"player_{i}" for i in range(1, 6)]
_OPP = [f"opp_player_{i}" for i in range(1, 6)]
HOME_COLS = [f"home_{i}" for i in range(1, 6)]
AWAY_COLS = [f"away_{i}" for i in range(1, 6)]
OFF_COLS = [f"off_{i}" for i in range(1, 6)]
DEF_COLS = [f"def_{i}" for i in range(1, 6)]
_OTHER = {"home": "away", "away": "home"}
_CHANCE_INT_COLS = ["actor", "assister", "stealer", "blocker"]


@dataclass(frozen=True)
class Records:
    possessions: pd.DataFrame
    chances: pd.DataFrame
    rebounds: pd.DataFrame


def _fold(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(ascii_text.lower().split())


def resolve_name(token: str, candidates: dict[int, str]) -> int | None:
    """Player id whose full name matches a feed surname token, if unique.

    Handles initials ("E. Davis", "Jal. Williams"), suffixes ("Porter Jr."),
    multi-word surnames ("da Silva"), and accents ("Jokic" vs "Jokić").
    """
    folded = _fold(token)
    match = _INITIAL.match(folded)
    prefix, surname = (match.group(1), match.group(2)) if match else (None, folded)
    hits = []
    for pid, name in candidates.items():
        full = _fold(name)
        if not (full.endswith(" " + surname) or full == surname):
            continue
        if prefix is not None and not full.startswith(prefix):
            continue
        hits.append(pid)
    return hits[0] if len(hits) == 1 else None


def state_index(margin, period, bins: GameStateBins):
    """Game-state bucket: 2 * margin_bin + period_bin (see GameStateBins.labels)."""
    m = np.abs(np.asarray(margin))
    margin_bin = np.where(m <= bins.close_max, 0, np.where(m >= bins.blowout_min, 2, 1))
    period_bin = (np.asarray(period) >= bins.late_period).astype(int)
    out = 2 * margin_bin + period_bin
    return int(out) if out.ndim == 0 else out.astype(np.int64)


def _is_player(person) -> bool:
    return not pd.isna(person) and person != 0 and not (_TEAM_ID_MIN <= person <= _TEAM_ID_MAX)


def _lineup_ids(pbp: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    """Home/away on-court player ids for every event, carried through team events."""
    ids = {(str(g), n): int(p) for g, n, p in roster[["game_id", "player_name", "player_id"]].itertuples(index=False)}
    game = pbp["gameId"].astype(str)
    home_row = pbp["location"].eq("h")
    away_row = pbp["location"].eq("v")
    out = pd.DataFrame({"game_id": game, "action_id": pbp["actionId"].astype(int)})
    for i in range(5):
        own = [ids.get(k) for k in zip(game, pbp[_LINEUP[i]].astype(object), strict=True)]
        opp = [ids.get(k) for k in zip(game, pbp[_OPP[i]].astype(object), strict=True)]
        own_s = pd.Series(own, index=pbp.index, dtype="Float64")
        opp_s = pd.Series(opp, index=pbp.index, dtype="Float64")
        out[HOME_COLS[i]] = own_s.where(home_row, opp_s.where(away_row))
        out[AWAY_COLS[i]] = own_s.where(away_row, opp_s.where(home_row))
    cols = HOME_COLS + AWAY_COLS
    out[cols] = out.groupby("game_id")[cols].transform(lambda s: s.ffill().bfill())
    for side_cols in (HOME_COLS, AWAY_COLS):
        values = out[side_cols].fillna(-1).to_numpy(dtype=np.int64)
        out[side_cols] = np.sort(values, axis=1)
    return out


class _GameParser:
    def __init__(self, names_by_side: dict[str, dict[int, str]], id_to_name: dict[int, str]) -> None:
        self.names_by_side = names_by_side
        self.id_to_name = id_to_name
        self.chances: list[dict] = []
        self.rebounds: list[dict] = []
        self.live_miss: tuple[int, str] | None = None
        self.trip: int | None = None
        self.unresolved_assists = 0

    def _lineups(self, row, side: str) -> tuple[list[int], list[int]]:
        home = [getattr(row, c) for c in HOME_COLS]
        away = [getattr(row, c) for c in AWAY_COLS]
        return (home, away) if side == "home" else (away, home)

    def _new_chance(self, row, kind: str, actor) -> dict:
        off, deff = self._lineups(row, row.side)
        chance = {
            "game_id": row.game_id, "event_seq": int(row.event_seq), "offense_side": row.side, "kind": kind,
            "actor": int(actor) if _is_player(actor) else None, "assister": None, "assist_token": None,
            "zone": -1, "is3": False, "made": False, "and1": False, "fta": 0, "ftm": 0,
            "stealer": None, "blocker": None,
            **dict(zip(OFF_COLS, off, strict=True)), **dict(zip(DEF_COLS, deff, strict=True)),
        }
        self.chances.append(chance)
        return chance

    def _assister(self, row, shooter: int, off: list[int]) -> tuple[int | None, str | None]:
        match = _AST.search(row.description)
        if match is None:
            return None, None
        token = match.group(1)
        on_court = {p: self.id_to_name[p] for p in off if p != shooter and p in self.id_to_name}
        pid = resolve_name(token, on_court)
        if pid is None:
            team = {p: n for p, n in self.names_by_side.get(row.side, {}).items() if p != shooter}
            pid = resolve_name(token, team)
        if pid is None:
            self.unresolved_assists += 1
        return pid, token

    def run(self, game: pd.DataFrame) -> None:
        for row in game.itertuples(index=False):
            if row.action_type == "period":
                self.live_miss, self.trip = None, None
                continue
            if row.side not in ("home", "away"):
                continue
            self._event(row)

    def _event(self, row) -> None:
        action, desc = row.action_type, row.description
        if row.is_fga:
            self._shot(row)
        elif row.is_heave:
            self.live_miss = None
        elif row.is_ft:
            self._free_throw(row)
        elif action == "Turnover":
            kind = "tov" if _is_player(row.person_id) else "team_tov"
            self._new_chance(row, kind, row.person_id)
            self.live_miss, self.trip = None, None
        elif action == "" and "STEAL" in desc:
            self._credit_defender(row, "tov", "stealer")
        elif action == "" and "BLOCK" in desc:
            self._credit_defender(row, "fga", "blocker")
        elif action == "Rebound":
            self._rebound(row)

    def _shot(self, row) -> None:
        chance = self._new_chance(row, "fga", row.person_id)
        three = int(row.shot_value) == 3
        chance["is3"] = three
        chance["zone"] = SHOT_AREA_ZONE.get(row.shot_area, 4 if three else 2)
        chance["made"] = bool(row.made)
        if row.made and chance["actor"] is not None:
            off = [chance[c] for c in OFF_COLS]
            chance["assister"], chance["assist_token"] = self._assister(row, chance["actor"], off)
        self.live_miss = None if row.made else (len(self.chances) - 1, "fg")
        self.trip = None

    def _free_throw(self, row) -> None:
        if row.ft_kind != "regular":
            return
        k, n = int(row.ft_index), int(row.ft_total)
        last = self.chances[-1] if self.chances else None
        person = int(row.person_id) if _is_player(row.person_id) else None
        and_one = (
            n == 1 and last is not None and last["kind"] == "fga" and last["made"] and not last["and1"]
            and last["actor"] == person and last["offense_side"] == row.side
        )
        if and_one:
            last["and1"] = True
            self.trip = len(self.chances) - 1
        elif k == 1 or self.trip is None or self.chances[self.trip]["actor"] != person:
            self._new_chance(row, "ft_trip", row.person_id)
            self.trip = len(self.chances) - 1
        chance = self.chances[self.trip]
        chance["fta"] += 1
        chance["ftm"] += int(bool(row.made))
        if k == n:
            self.live_miss = None if row.made else (self.trip, "ft")
            self.trip = None

    def _credit_defender(self, row, kind: str, field: str) -> None:
        last = self.chances[-1] if self.chances else None
        if last is None or last["offense_side"] != _OTHER[row.side] or last[field] is not None:
            return
        if last["kind"] != kind or (kind == "fga" and last["made"]):
            return
        if _is_player(row.person_id):
            last[field] = int(row.person_id)

    def _rebound(self, row) -> None:
        if self.live_miss is None:
            return
        idx, miss_kind = self.live_miss
        self.live_miss = None
        miss_side = self.chances[idx]["offense_side"]
        off, deff = self._lineups(row, miss_side)
        self.rebounds.append({
            "game_id": row.game_id, "chance_idx": idx, "event_seq": int(row.event_seq), "miss_kind": miss_kind,
            "offense_side": miss_side, "oreb": row.side == miss_side,
            "rebounder": int(row.person_id) if _is_player(row.person_id) else None,
            **dict(zip(OFF_COLS, off, strict=True)), **dict(zip(DEF_COLS, deff, strict=True)),
        })


def _attach_possessions(chances: pd.DataFrame, poss: pd.DataFrame) -> pd.DataFrame:
    left = chances.reset_index().sort_values("event_seq")
    right = poss[["game_id", "offense_side", "possession_id", "start_event_seq"]].sort_values("start_event_seq")
    merged = pd.merge_asof(left, right, left_on="event_seq", right_on="start_event_seq",
                           by=["game_id", "offense_side"], direction="backward")
    return merged.sort_values("index").set_index("index").drop(columns="start_event_seq").rename_axis(None)


def _possession_state(poss: pd.DataFrame, bins: GameStateBins) -> pd.DataFrame:
    home = poss["offense_side"].eq("home")
    lead = poss["score_home_start"] - poss["score_away_start"]
    out = poss.copy()
    out["off_margin"] = np.where(home, lead, -lead)
    out["state"] = state_index(out["off_margin"].to_numpy(), out["period"].to_numpy(), bins)
    return out


def _possession_lineups(poss: pd.DataFrame, chances: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    first = chances.drop_duplicates(["game_id", "possession_id"])[["game_id", "possession_id", *OFF_COLS, *DEF_COLS]]
    out = poss.merge(first, on=["game_id", "possession_id"], how="left")
    missing = out["off_1"].isna()
    if missing.any():
        at_start = out.loc[missing, ["game_id", "start_event_seq", "offense_side"]].merge(
            events[["game_id", "event_seq", *HOME_COLS, *AWAY_COLS]],
            left_on=["game_id", "start_event_seq"], right_on=["game_id", "event_seq"], how="left")
        at_start.index = out.index[missing]
        home = at_start["offense_side"].eq("home").to_numpy()[:, None]
        h, a = at_start[HOME_COLS].to_numpy(), at_start[AWAY_COLS].to_numpy()
        out.loc[missing, OFF_COLS] = np.where(home, h, a)
        out.loc[missing, DEF_COLS] = np.where(home, a, h)
    out[OFF_COLS + DEF_COLS] = out[OFF_COLS + DEF_COLS].fillna(-1).astype(np.int64)
    counts = chances.groupby(["game_id", "possession_id"]).size().rename("n_chances")
    out = out.join(counts, on=["game_id", "possession_id"])
    out["n_chances"] = out["n_chances"].fillna(0).astype(int)
    return out


def build_records(pbp: pd.DataFrame, roster: pd.DataFrame, bins: GameStateBins) -> Records:
    """Possession, chance, and rebound tables for every game in ``pbp``.

    ``roster`` maps (game_id, player_name) to player_id and team_id; the
    cleaned lineup columns hold full names that match it exactly.
    """
    ensure_l1_importable()
    from l1env.reconstruct_possessions import reconstruct_possessions, standardize_events

    events = standardize_events(pbp)
    possessions = _possession_state(reconstruct_possessions(events), bins)
    events = events.merge(_lineup_ids(pbp, roster), on=["game_id", "action_id"], how="left")
    area = pbp.assign(game_id=pbp["gameId"].astype(str), action_id=pbp["actionId"].astype(int))
    events = events.merge(area[["game_id", "action_id", "shotArea"]].rename(columns={"shotArea": "shot_area"}),
                          on=["game_id", "action_id"], how="left")

    id_to_name = {int(p): n for p, n in roster[["player_id", "player_name"]].itertuples(index=False)}
    home_team = events.drop_duplicates("game_id").set_index("game_id")["home_team_id"]
    chance_rows: list[dict] = []
    rebound_rows: list[dict] = []
    unresolved = 0
    for game_id, game in events.groupby("game_id", sort=True):
        game_roster = roster[roster["game_id"].astype(str).eq(game_id)]
        is_home = game_roster["team_id"].eq(home_team[game_id])
        names_by_side = {
            side: dict(zip(game_roster.loc[mask, "player_id"], game_roster.loc[mask, "player_name"], strict=True))
            for side, mask in (("home", is_home), ("away", ~is_home))
        }
        parser = _GameParser(names_by_side, id_to_name)
        parser.run(game)
        offset = len(chance_rows)
        for rb in parser.rebounds:
            rb["chance_idx"] += offset
        chance_rows += parser.chances
        rebound_rows += parser.rebounds
        unresolved += parser.unresolved_assists

    chances = pd.DataFrame(chance_rows)
    for col in _CHANCE_INT_COLS:
        chances[col] = pd.array(chances[col], dtype="Int64")
    chances = _attach_possessions(chances, possessions)
    state_cols = possessions[["game_id", "possession_id", "period", "off_margin", "state"]]
    chances = chances.merge(state_cols, on=["game_id", "possession_id"], how="left")
    chances.attrs["unresolved_assists"] = unresolved

    rebounds = pd.DataFrame(rebound_rows)
    if rebounds.empty:
        rebounds = pd.DataFrame(columns=["game_id", "chance_idx", "miss_kind", "offense_side", "oreb", "rebounder",
                                         *OFF_COLS, *DEF_COLS, "possession_id", "state"])
    else:
        rebounds["rebounder"] = pd.array(rebounds["rebounder"], dtype="Int64")
        rebounds = rebounds.join(chances[["possession_id", "state"]], on="chance_idx")

    possessions = _possession_lineups(possessions, chances, events)
    return Records(possessions=possessions, chances=chances, rebounds=rebounds)


def player_lines(records: Records) -> pd.DataFrame:
    """Per (game_id, player_id) box counts implied by the parsed records."""
    ch, rb = records.chances, records.rebounds
    fga = ch[ch["kind"].eq("fga") & ch["actor"].notna()]
    shooter = fga.assign(
        fga=1, fgm=fga["made"].astype(int), fg3a=fga["is3"].astype(int),
        fg3m=(fga["made"] & fga["is3"]).astype(int),
    )
    parts = [
        shooter.rename(columns={"actor": "player_id"})[["game_id", "player_id", "fga", "fgm", "fg3a", "fg3m"]],
        ch[ch["fta"].gt(0) & ch["actor"].notna()].rename(columns={"actor": "player_id"})[
            ["game_id", "player_id", "fta", "ftm"]],
        ch[ch["assister"].notna()].assign(ast=1).rename(columns={"assister": "player_id"})[
            ["game_id", "player_id", "ast"]],
        ch[ch["kind"].eq("tov")].assign(tov=1).rename(columns={"actor": "player_id"})[["game_id", "player_id", "tov"]],
        ch[ch["stealer"].notna()].assign(stl=1).rename(columns={"stealer": "player_id"})[
            ["game_id", "player_id", "stl"]],
        ch[ch["blocker"].notna()].assign(blk=1).rename(columns={"blocker": "player_id"})[
            ["game_id", "player_id", "blk"]],
    ]
    if not rb.empty:
        credited = rb[rb["rebounder"].notna()]
        parts.append(credited.assign(oreb=credited["oreb"].astype(int), dreb=(~credited["oreb"]).astype(int))
                     .rename(columns={"rebounder": "player_id"})[["game_id", "player_id", "oreb", "dreb"]])
    stacked = pd.concat(parts, ignore_index=True)
    stacked["player_id"] = stacked["player_id"].astype(np.int64)
    lines = stacked.groupby(["game_id", "player_id"], as_index=False).sum(min_count=1)
    for stat in STATS:
        if stat not in lines:
            lines[stat] = 0
    lines = lines.fillna(0)
    lines["reb"] = lines["oreb"] + lines["dreb"]
    lines["pts"] = 2 * (lines["fgm"] - lines["fg3m"]) + 3 * lines["fg3m"] + lines["ftm"]
    lines[list(STATS)] = lines[list(STATS)].astype(int)
    return lines[["game_id", "player_id", *STATS]]
