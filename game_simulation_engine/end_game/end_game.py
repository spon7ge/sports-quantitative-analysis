"""End of game: late fouling, clock use and catch-up threes, fit from events."""

from pathlib import Path

import numpy as np
import pandas as pd

END_SECONDS = 120
# Seconds-left bins inside the final two minutes, finest where behavior turns.
END_EDGES = (0, 3, 12, 24, 36, 48, 60, 90, 120)
# Margins past this share one row each way: the game is no longer close.
MAX_MARGIN = 10
DELIBERATE_SECONDS = 36
# Under this many seconds the shot clock is off: a team can hold to the end.
SHOT_CLOCK = 24
MIN_SECONDS = 1.0
# Shot shifts come from shots taken within this margin, where every shot is
# contested. Up 4 to 8, a defense playing for the foul concedes easy twos.
CLOSE_MARGIN = 3
POLICY_PRIOR = 20
SHOT_PRIOR = 100
POLICY_PATH = Path(__file__).with_name("end_game_policy.csv")
_TABLE_COLUMNS = [
    "margin",
    "low",
    "high",
    "p_foul",
    "p_three",
    "seconds",
    "p_last",
    "foul_seconds",
    "n",
    "n_shots",
    "shift2",
    "shift3",
]
_EVENT_COLUMNS = [
    "gameId",
    "period",
    "sec_left",
    "side",
    "actionType",
    "subType",
    "shotValue",
    "score_h",
    "score_v",
    "reb_type",
    "actionNumber",
]


def end_game_possessions(events):
    """One row per possession, rebuilt from cleaned play-by-play.

    A possession ends on a made field goal (or the and-one free throw after
    it), a made last free throw, a turnover or a defensive rebound. The first
    possession of each period has no known owner and is dropped.
    Columns: game_id, period, offense ('h' or 'v'), start and stop in seconds
    left in the period, dur, margin (offense minus defense at the start),
    pts scored, fga, fg3a, foul and last. foul marks a trip to the line off a
    defensive non-shooting foul with no shot, the shape of a deliberate late
    foul. last marks the final possession of the period.
    """
    missing = [column for column in _EVENT_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError(f"events missing {', '.join(missing)}")
    e = events.loc[events["side"].isin(["h", "v"]), _EVENT_COLUMNS].copy()
    e = e.sort_values(
        ["gameId", "period", "sec_left", "actionNumber"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)
    sub = e["subType"].fillna("").astype(str)
    action = e["actionType"]
    period_keys = [e["gameId"], e["period"]]

    free_throw = (action == "Free Throw") & ~sub.str.contains(
        "Technical|Flagrant", case=False
    )
    count = sub.str.extract(r"(\d) of (\d)")
    scored = (e["score_h"] + e["score_v"]).groupby(period_keys).diff().fillna(0) > 0
    and_one = (
        (e["gameId"].shift(-1) == e["gameId"])
        & (e["sec_left"].shift(-1) == e["sec_left"])
        & (action.shift(-1) == "Free Throw")
        & (e["side"].shift(-1) == e["side"])
        & sub.shift(-1).fillna("").str.contains("1 of 1")
    )
    defensive_rebound = e["reb_type"].eq("def")
    e["end"] = (
        ((action == "Made Shot") & ~and_one)
        | (action == "Turnover")
        | (free_throw & (count[0] == count[1]) & scored)
        | defensive_rebound
    )
    other = np.where(e["side"] == "h", "v", "h")
    e["next_offense"] = np.where(defensive_rebound, e["side"], other)
    e["fga"] = action.isin(["Made Shot", "Missed Shot"])
    e["fg3a"] = e["fga"] & (e["shotValue"] == 3)
    e["trip"] = free_throw & sub.str.contains("1 of")
    away_foul = (action == "Foul") & ~sub.str.contains(
        "Offensive|Technical|Shooting|Flagrant", case=False
    )
    e["foul_h"] = away_foul & (e["side"] == "h")
    e["foul_v"] = away_foul & (e["side"] == "v")
    ended = e.groupby(period_keys)["end"].shift(fill_value=False).astype(int)
    e["possession"] = ended.groupby(period_keys).cumsum()

    keys = ["gameId", "period", "possession"]
    grouped = e.groupby(keys)
    poss = pd.DataFrame(
        {
            "stop": grouped["sec_left"].last(),
            "fga": grouped["fga"].any(),
            "fg3a": grouped["fg3a"].any(),
            "trip": grouped["trip"].any(),
            "foul_h": grouped["foul_h"].any(),
            "foul_v": grouped["foul_v"].any(),
            "end_h": grouped["score_h"].last(),
            "end_v": grouped["score_v"].last(),
            "next_offense": e[e["end"]].groupby(keys)["next_offense"].last(),
        }
    ).reset_index()
    by_period = poss.groupby(["gameId", "period"])
    poss["offense"] = by_period["next_offense"].shift(1)
    poss["start"] = by_period["stop"].shift(1)
    start_h, start_v = by_period["end_h"].shift(1), by_period["end_v"].shift(1)
    poss = poss.dropna(subset=["offense", "start"]).copy()
    lead = (start_h - start_v).loc[poss.index]
    poss["margin"] = np.where(poss["offense"] == "h", lead, -lead).astype(int)
    poss["dur"] = poss["start"] - poss["stop"]
    scored_h = poss["end_h"] - start_h.loc[poss.index]
    scored_v = poss["end_v"] - start_v.loc[poss.index]
    poss["pts"] = np.where(poss["offense"] == "h", scored_h, scored_v).astype(int)
    fouled_by_defense = np.where(poss["offense"] == "h", poss["foul_v"], poss["foul_h"])
    poss["foul"] = poss["trip"] & ~poss["fga"] & fouled_by_defense
    poss["last"] = poss.groupby(["gameId", "period"]).cumcount(ascending=False) == 0
    columns = ["gameId", "period", "offense", "start", "stop", "dur", "margin"]
    return (
        poss[[*columns, "pts", "fga", "fg3a", "foul", "last"]]
        .rename(columns={"gameId": "game_id"})
        .reset_index(drop=True)
    )


def _time_bin(seconds_left):
    edges = np.asarray(END_EDGES, dtype=float)
    return np.searchsorted(
        edges[1:-1], np.asarray(seconds_left, dtype=float), side="left"
    )


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_shot_shifts(shots, prior=SHOT_PRIOR):
    """Logit make-rate shift for twos and threes by seconds left at the shot.

    shots: one row per field goal attempt with period, sec_left, margin
    before the shot (either sign), shotValue and made. Late shots in close
    games are compared with every shot in the frame and shrunk toward no
    shift with `prior` attempts. Returns one row per time bin with shift2
    and shift3.
    """
    shots = shots.assign(made=shots["made"].astype(bool))
    n_bins = len(END_EDGES) - 1
    late = shots[
        (shots["period"] >= 4)
        & (shots["sec_left"] <= END_EDGES[-1])
        & (shots["margin"].abs() <= CLOSE_MARGIN)
    ]
    late = late.assign(bin=_time_bin(late["sec_left"]))
    columns = {}
    for value, name in ((2, "shift2"), (3, "shift3")):
        base = shots.loc[shots["shotValue"] == value, "made"].mean()
        cells = (
            late[late["shotValue"] == value]
            .groupby("bin")["made"]
            .agg(["sum", "count"])
            .reindex(range(n_bins), fill_value=0)
        )
        total = cells["count"].to_numpy(dtype=float)
        rate = np.where(
            total + prior > 0,
            (cells["sum"].to_numpy(dtype=float) + prior * base)
            / np.maximum(total + prior, 1e-9),
            base,
        )
        columns[name] = _logit(rate) - _logit(base)
    return pd.DataFrame(columns)


def fit_end_game_policy(possessions, prior=POLICY_PRIOR, shot_shifts=None):
    """Policy table from end_game_possessions rows in the final two minutes.

    One row per margin (offense view, clipped at MAX_MARGIN + 1 each way) and
    seconds-left bin: the chance the offense is fouled before it shoots, the
    share of its shots that are threes, and the seconds an unfouled possession
    takes. Each rate is shrunk toward its time bin's pooled rate with `prior`
    possessions. A trailing team's seconds are fit per cell. A leader or tied
    team's come from possessions starting with more than 24 left, one value
    per margin. Once the shot clock is off, p_last is the chance an unfouled
    possession holds to the end of the period (from a `last` column; none
    if it is absent) and seconds is how long the others take.
    shot_shifts: fit_shot_shifts output, by time bin. None means no shift.
    """
    n_bins = len(END_EDGES) - 1
    if shot_shifts is None:
        shot_shifts = pd.DataFrame(
            {"shift2": np.zeros(n_bins), "shift3": np.zeros(n_bins)}
        )
    if len(shot_shifts) != n_bins:
        raise ValueError(f"shot_shifts needs one row per time bin ({n_bins})")
    edges = np.asarray(END_EDGES, dtype=float)
    late = possessions[(possessions["start"] > 0) & (possessions["start"] <= edges[-1])]
    if late.empty:
        raise ValueError("no possessions inside the final two minutes")
    late = late.assign(
        margin=late["margin"].clip(-MAX_MARGIN - 1, MAX_MARGIN + 1).astype(int),
        bin=_time_bin(late["start"]),
    )
    open_play = late[~late["foul"]]
    shots = open_play[open_play["fga"]]
    margins = np.arange(-MAX_MARGIN - 1, MAX_MARGIN + 2)
    bins = np.arange(len(edges) - 1)

    def shrunk(frame, column):
        cells = frame.groupby(["margin", "bin"])[column].agg(["sum", "count"])
        pooled = frame.groupby("bin")[column].mean()
        overall = frame[column].mean() if len(frame) else 0.0
        grid = pd.MultiIndex.from_product([margins, bins], names=["margin", "bin"])
        cells = cells.reindex(grid, fill_value=0)
        base = cells.index.get_level_values("bin").map(pooled).to_numpy(dtype=float)
        base = np.where(np.isfinite(base), base, overall)
        total = cells["count"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = (cells["sum"].to_numpy(dtype=float) + prior * base) / (
                total + prior
            )
        return np.where(total + prior > 0, value, base), total

    p_foul, n = shrunk(late, "foul")
    p_three, n_shots = shrunk(shots, "fg3a")
    early = open_play[open_play["start"] > 24]
    by_margin = early.groupby("margin")["dur"].mean().reindex(margins)
    fallback = early["dur"].mean() if len(early) else open_play["dur"].mean()
    held = np.repeat(by_margin.fillna(fallback).to_numpy(dtype=float), len(bins))
    cells = open_play.groupby(["margin", "bin"])["dur"].agg(["sum", "count"])
    cells = cells.reindex(pd.MultiIndex.from_product([margins, bins]), fill_value=0)
    total = cells["count"].to_numpy(dtype=float)
    hurried = np.where(
        total + prior > 0,
        (cells["sum"].to_numpy(dtype=float) + prior * held)
        / np.maximum(total + prior, 1e-9),
        held,
    )
    # A trailing team picks its pace, so its late possessions shorten as time
    # runs down. A leader or a tied team holds the ball and the clock ends it.
    trailing = np.repeat(margins < 0, len(bins))
    seconds = np.where(trailing, hurried, held)
    last = (
        open_play["last"].astype(bool)
        if "last" in open_play
        else pd.Series(False, index=open_play.index)
    )
    p_last, _ = shrunk(open_play.assign(last=last.astype(float)), "last")
    no_clock = np.repeat([edges[1:] <= SHOT_CLOCK], len(margins), axis=0).ravel()
    p_last = np.where(no_clock, p_last, 0.0)
    returned, _ = shrunk(open_play[~last], "dur")
    seconds = np.where(no_clock & np.isfinite(returned), returned, seconds)
    # Deliberate fouls come in the last 36 seconds; earlier trips are bonus
    # fouls in a normal possession and take longer.
    fouls = late.loc[late["foul"] & (late["start"] <= DELIBERATE_SECONDS), "dur"]

    grid = pd.MultiIndex.from_product([margins, bins]).to_frame(
        index=False, name=["margin", "bin"]
    )
    table = grid.assign(
        low=edges[grid["bin"]],
        high=edges[grid["bin"] + 1],
        p_foul=p_foul,
        p_three=p_three,
        seconds=np.maximum(seconds, MIN_SECONDS),
        p_last=p_last,
        foul_seconds=fouls.mean() if len(fouls) else 0.0,
        n=n.astype(int),
        n_shots=n_shots.astype(int),
        shift2=shot_shifts["shift2"].to_numpy(dtype=float)[grid["bin"]],
        shift3=shot_shifts["shift3"].to_numpy(dtype=float)[grid["bin"]],
    )
    return table[_TABLE_COLUMNS]


class EndGamePolicy:
    """Lookups the simulation makes on every possession of the final two minutes."""

    def __init__(self, table):
        missing = set(_TABLE_COLUMNS) - set(table.columns)
        if missing:
            raise ValueError(f"policy table missing {sorted(missing)}")
        self.table = table[_TABLE_COLUMNS].reset_index(drop=True)
        self.edges = np.asarray(END_EDGES, dtype=float)
        n_bins = len(self.edges) - 1
        margins = np.arange(-MAX_MARGIN - 1, MAX_MARGIN + 2)
        indexed = self.table.assign(
            bin=np.searchsorted(
                self.edges[1:], self.table["low"].to_numpy(), side="right"
            )
        ).set_index(["margin", "bin"])
        grid = pd.MultiIndex.from_product([margins, np.arange(n_bins)])
        if not grid.isin(indexed.index).all():
            raise ValueError("policy table must cover every margin and time bin")
        shape = (len(margins), n_bins)
        self._p_foul = indexed.loc[grid, "p_foul"].to_numpy(dtype=float).reshape(shape)
        self._p_three = (
            indexed.loc[grid, "p_three"].to_numpy(dtype=float).reshape(shape)
        )
        self._seconds = (
            indexed.loc[grid, "seconds"].to_numpy(dtype=float).reshape(shape)
        )
        self._p_last = indexed.loc[grid, "p_last"].to_numpy(dtype=float).reshape(shape)
        by_bin = indexed.xs(0, level="margin").sort_index()
        self._shift2 = by_bin["shift2"].to_numpy(dtype=float)
        self._shift3 = by_bin["shift3"].to_numpy(dtype=float)
        self.foul_seconds = float(self.table["foul_seconds"].iloc[0])
        top = indexed.xs(n_bins - 1, level="bin")
        weights = top["n_shots"].to_numpy(dtype=float)
        three = top["p_three"].to_numpy(dtype=float)
        self.base_three = (
            float(np.average(three, weights=weights))
            if weights.sum() > 0
            else float(three.mean())
        )

    def lookup(self, margin, seconds_left):
        """(chance of a deliberate foul, open possession seconds, three share)."""
        row, col = self._cell(margin, seconds_left)
        return (
            float(self._p_foul[row, col]),
            float(self._seconds[row, col]),
            float(self._p_three[row, col]),
        )

    def p_last(self, margin, seconds_left):
        """Chance an unfouled possession holds the ball to the end of the period."""
        return float(self._p_last[self._cell(margin, seconds_left)])

    def _cell(self, margin, seconds_left):
        row = int(np.clip(margin, -MAX_MARGIN - 1, MAX_MARGIN + 1)) + MAX_MARGIN + 1
        return row, self._bin(seconds_left)

    def shot_shift(self, seconds_left):
        """(two-point, three-point) logit make shift for a shot this late."""
        col = self._bin(seconds_left)
        return float(self._shift2[col]), float(self._shift3[col])

    def _bin(self, seconds_left):
        clock = min(max(float(seconds_left), 0.0), self.edges[-1])
        return int(np.searchsorted(self.edges[1:-1], clock, side="left"))

    def force_three(self, p_three):
        """Chance a shot is forced to a three so the share reaches p_three.

        Shots keep the shooter's own mix, about base_three of them threes, so
        only the gap above that is forced. A share below base is left alone.
        """
        if p_three <= self.base_three or self.base_three >= 1:
            return 0.0
        return (p_three - self.base_three) / (1 - self.base_three)

    def save(self, path=None):
        path = POLICY_PATH if path is None else Path(path)
        self.table.to_csv(path, index=False)
        return path

    @classmethod
    def load(cls, path=None):
        path = POLICY_PATH if path is None else Path(path)
        return cls(pd.read_csv(path))
