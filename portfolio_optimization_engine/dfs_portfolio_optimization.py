"""PrizePicks and Underdog entries priced from SimulateGame results and sized with the portfolio engine."""

import itertools
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from src.scrapers.snapshot_io import read_snapshot

# ---------------------------------------------------------------- payout tables
# Entry multipliers by platform and mode: {picks: {hits: multiplier}}. A Power entry only pays on a
# perfect slip; Flex pays tiers. THESE ARE NOT VERIFIED AGAINST THE LIVE APPS. PrizePicks Power 4 and 6
# picks (10x, 37.5x) were read from a July 2026 article; everything else is from memory. Payouts change,
# so replace them with what each app shows before sizing real money. Underdog's real multipliers also
# depend on the per-pick multiplier in its feed (see UNDERDOG_COMPOUNDS_PICK_MULTIPLIERS).
PAYOUTS = {
    "prizepicks": {
        "power": {2: {2: 3.0}, 3: {3: 5.0}, 4: {4: 10.0}, 5: {5: 20.0}, 6: {6: 37.5}},
        "flex": {
            3: {3: 2.25, 2: 1.25},
            4: {4: 5.0, 3: 1.5},
            5: {5: 10.0, 4: 2.0, 3: 0.4},
            6: {6: 25.0, 5: 2.0, 4: 0.4},
        },
    },
    "underdog": {  # UNVERIFIED placeholders: standard entries only
        "power": {2: {2: 3.0}, 3: {3: 6.0}, 4: {4: 10.0}, 5: {5: 20.0}},
        "flex": {},
    },
}
# True: an Underdog entry pays table multiplier times the product of its picks' payout_multiplier values.
UNDERDOG_COMPOUNDS_PICK_MULTIPLIERS = True

# ---------------------------------------------------------------- stat names -> sim columns
# Expressions over the simulated box score columns. "dd" and "td" are double and triple doubles from
# pts, reb and ast. Steals, blocks, fantasy score, dunks, fouls and anything by quarter are not simulated.
PRIZEPICKS_STATS = {
    "Points": "pts", "Rebounds": "reb", "Assists": "ast", "3-PT Made": "fg3m",
    "Pts+Rebs": "pts+reb", "Pts+Asts": "pts+ast", "Rebs+Asts": "reb+ast", "Pts+Rebs+Asts": "pts+reb+ast",
    "FG Attempted": "fga", "FG Made": "fgm", "3-PT Attempted": "fg3a",
    "Two Pointers Attempted": "fga-fg3a", "Two Pointers Made": "fgm-fg3m",
    "Free Throws Made": "ftm", "Free Throws Attempted": "fta", "Turnovers": "tov",
    "Offensive Rebounds": "oreb", "Defensive Rebounds": "dreb", "Double-Double": "dd", "Triple-Double": "td",
}
UNDERDOG_STATS = {
    "points": "pts", "rebounds": "reb", "assists": "ast", "three_points_made": "fg3m",
    "pts_rebs_asts": "pts+reb+ast", "rebs_asts": "reb+ast", "pts_rebs": "pts+reb", "pts_asts": "pts+ast",
    "double_doubles": "dd", "triple_doubles": "td",
}

LEG_COLUMNS = ["platform", "player", "stat_raw", "stat", "line", "side", "odds_type", "mult", "market_p", "updated_at"]
PRICED_COLUMNS = [*LEG_COLUMNS, "game", "team", "p_win", "p_void", "p_cond"]


def name_key(name):
    """Lowercase, accent-free name without punctuation or Jr/Sr/II/III suffixes."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[.'’\-]", " ", text)
    return " ".join(w for w in text.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _american_prob(price):
    price = float(price)
    return -price / (100 - price) if price < 0 else 100 / (price + 100)


def _snapshot_rows(source, key):
    """Rows under ``key`` from a snapshot path, a snapshot dict, or a one-row snapshot DataFrame."""
    if isinstance(source, (str, os.PathLike)):
        payload = read_snapshot(source)
    elif isinstance(source, pd.DataFrame):
        payload = source.iloc[0].to_dict()
    else:
        payload = source
    return pd.DataFrame(list(payload.get(key) or []))


def load_prizepicks(source):
    """Legs from a PrizePicks snapshot. Standard lines offer More and Less; demons and goblins More only.

    Demon and goblin payouts are not in the feed, so those legs carry mult = NaN and are left out of
    entries until a multiplier is supplied (see build_entries(extra_mult=...)).
    """
    rows = _snapshot_rows(source, "projections")
    if rows.empty:
        return pd.DataFrame(columns=LEG_COLUMNS)
    rows["stat"] = rows["stat_type"].map(PRIZEPICKS_STATS)
    legs = []
    for side in ("over", "under"):
        part = rows if side == "over" else rows[rows["odds_type"] == "standard"]
        legs.append(part.assign(side=side))
    legs = pd.concat(legs, ignore_index=True)
    legs["platform"] = "prizepicks"
    legs["mult"] = np.where(legs["odds_type"] == "standard", 1.0, np.nan)
    legs["market_p"] = np.nan
    legs["updated_at"] = pd.to_datetime(legs["updated_at"], utc=True)
    legs = legs.rename(columns={"stat_type": "stat_raw", "line_score": "line"})
    return legs[LEG_COLUMNS]


def load_underdog(source):
    """Legs from an Underdog snapshot. market_p is the de-vigged probability when both sides are listed."""
    rows = _snapshot_rows(source, "picks")
    if rows.empty:
        return pd.DataFrame(columns=LEG_COLUMNS)
    rows["line"] = pd.to_numeric(rows["stat_value"], errors="coerce")
    rows["mult"] = pd.to_numeric(rows["payout_multiplier"], errors="coerce")
    rows["raw_p"] = pd.to_numeric(rows["american_price"], errors="coerce").map(_american_prob)
    keys = ["full_name", "stat_name", "line"]
    rows = rows.sort_values("updated_at").drop_duplicates(keys + ["choice"], keep="last")
    other = rows.assign(choice=rows["choice"].map({"over": "under", "under": "over"}))
    rows = rows.merge(other[keys + ["choice", "raw_p"]].rename(columns={"raw_p": "other_p"}), on=keys + ["choice"], how="left")
    rows["market_p"] = rows["raw_p"] / (rows["raw_p"] + rows["other_p"])
    rows["platform"] = "underdog"
    rows["odds_type"] = "standard"
    rows["stat"] = rows["stat_name"].map(UNDERDOG_STATS)
    rows["updated_at"] = pd.to_datetime(rows["updated_at"], utc=True)
    rows = rows.rename(columns={"full_name": "player", "stat_name": "stat_raw", "choice": "side"})
    return rows[LEG_COLUMNS]


# ---------------------------------------------------------------- legs priced from simulations
class Slate:
    """TeamOutcome results for tonight's games, looked up by player name. All games need the same n."""

    def __init__(self, outcomes):
        sizes = {len(o.games) for o in outcomes}
        if len(sizes) != 1:
            raise ValueError("every game needs the same number of simulations")
        self.n = sizes.pop()
        self.outcomes = outcomes
        self.index = {}
        for g, o in enumerate(outcomes):
            for pid, name in o.names.items():
                self.index[name_key(name)] = (g, pid)
        self._cache = {}

    def player(self, name):
        """(game index, per-simulation box score indexed by sim) or None when the player isn't simulated."""
        found = self.index.get(name_key(name))
        if found is None:
            return None
        if found not in self._cache:
            g, pid = found
            p = self.outcomes[g].players
            self._cache[found] = p[p["player_id"] == pid].set_index("sim").sort_index()
        return found[0], self._cache[found]


def _stat_values(box, expr):
    if expr in ("dd", "td"):
        hits = (box["pts"] >= 10).astype(int) + (box["reb"] >= 10) + (box["ast"] >= 10)
        return (hits >= (2 if expr == "dd" else 3)).astype(float).to_numpy()
    return box.eval(expr).to_numpy(dtype=float)


def price_legs(legs, slate):
    """Add game, team, p_win, p_void and p_cond (win chance given the leg isn't void) to each leg.

    A leg is void when the player has 0 minutes in the simulation or lands exactly on the line.
    Returns (legs, win, void): boolean arrays of shape (n_sims, n_legs) aligned to legs.
    Legs that can't be simulated (unsupported stat, player not in the slate) are dropped.
    """
    legs = legs[legs["stat"].notna()].reset_index(drop=True)
    keep, wins, voids, games, teams = [], [], [], [], []
    for i, leg in legs.iterrows():
        found = slate.player(leg["player"])
        if found is None:
            continue
        g, box = found
        if len(box) != slate.n:
            continue
        v = _stat_values(box, leg["stat"])
        played = box["min"].to_numpy() > 0
        beat = v > leg["line"] if leg["side"] == "over" else v < leg["line"]
        keep.append(i), wins.append(played & beat), voids.append(~played | (v == leg["line"]))
        games.append(g), teams.append(box["team"].iloc[0])
    if not keep:
        empty = np.zeros((slate.n, 0), dtype=bool)
        return pd.DataFrame(columns=PRICED_COLUMNS), empty, empty.copy()
    out = legs.loc[keep].reset_index(drop=True)
    win, void = np.column_stack(wins), np.column_stack(voids)
    out["game"] = games
    out["team"] = teams
    out["p_win"] = win.mean(axis=0)
    out["p_void"] = void.mean(axis=0)
    out["p_cond"] = out["p_win"] / (1 - out["p_void"]).clip(lower=1e-9)
    return out, win, void


# ---------------------------------------------------------------- entries
def _payout_array(table, max_picks=6):
    """T[alive, hits] = multiplier. A slip left with too few picks refunds the stake."""
    t = np.zeros((max_picks + 1, max_picks + 1))
    min_picks = min(table)
    for alive in range(0, max_picks + 1):
        if alive < min_picks:
            t[alive, : alive + 1] = 1.0  # refunded whatever happened to the rest
            continue
        spec = table.get(alive)
        if spec is None:  # fewer picks than the entry had: use the smaller entry's table
            spec = table[max(k for k in table if k <= alive)]
        for hits, mult in spec.items():
            t[alive, hits] = mult
    return t


def build_entries(
    legs, win, void, *, sizes=(2, 3, 4, 5, 6), top_legs=14, per_group=8, min_p_cond=0.5,
    leg_haircut=0.04, same_game=True, min_teams=2, payouts=None, extra_mult=None,
):
    """Enumerate entries from each platform's best legs and keep the best few of each kind.

    min_teams: fewest distinct teams an entry may use. PrizePicks and Underdog both reject
    slips drawn from a single team.

    Returns (entries, payoff): entries has one row per entry (platform, mode, picks, legs, p_all, ev, ev_adj)
    and payoff is (n_sims, n_entries) multiplier on the stake (0 = loss, 1 = push or refund).
    ev_adj shrinks ev by (1 - leg_haircut) per pick, since model error compounds across legs.
    extra_mult: optional {leg row number: payout multiplier} for legs whose mult is NaN (PrizePicks demons/goblins).
    """
    payouts = payouts or PAYOUTS
    legs = legs.copy()
    if extra_mult:
        for row, m in extra_mult.items():
            legs.loc[row, "mult"] = m
    # Team labels are "home"/"away" within a game, so a team is the (game, side) pair.
    team_of = dict(zip(legs.index, zip(legs["game"], legs["team"])))
    rows, columns = [], []
    for platform, group in legs.groupby("platform"):
        ok = group[group["mult"].notna() & (group["p_cond"] >= min_p_cond)]
        ok = ok.sort_values("p_cond", ascending=False).drop_duplicates("player").head(top_legs)
        pool = list(ok.index)
        for mode, tables in payouts[platform].items():
            if not tables:
                continue
            arr = _payout_array(tables)
            for k in sizes:
                if k not in tables:
                    continue
                best = []
                for combo in itertools.combinations(pool, k):
                    if not same_game and len({legs.at[i, "game"] for i in combo}) < k:
                        continue
                    if len({team_of[i] for i in combo}) < min_teams:
                        continue
                    alive = ~void[:, combo]
                    n_alive, n_hit = alive.sum(axis=1), win[:, combo].sum(axis=1)
                    pay = arr[n_alive, n_hit]
                    if platform == "underdog" and UNDERDOG_COMPOUNDS_PICK_MULTIPLIERS:
                        pay = pay * np.where(alive, legs.loc[list(combo), "mult"].to_numpy(), 1.0).prod(axis=1)
                    best.append((pay.mean(), combo, pay))
                best.sort(key=lambda b: -b[0])
                for ev, combo, pay in best[:per_group]:
                    description = "; ".join(
                        f"{legs.at[i, 'player']} {legs.at[i, 'side']} {legs.at[i, 'line']:g} {legs.at[i, 'stat_raw']}"
                        for i in combo
                    )
                    rows.append({
                        "platform": platform, "mode": mode, "picks": k, "legs": description, "leg_rows": combo,
                        "p_all": float((pay > 0).mean()), "ev": ev - 1.0,
                        "ev_adj": ev * (1 - leg_haircut) ** k - 1.0,
                        "players": tuple(legs.at[i, "player"] for i in combo),
                        "games": tuple(sorted({int(legs.at[i, "game"]) for i in combo})),
                    })
                    columns.append(pay)
    entries = pd.DataFrame(rows)
    if entries.empty:
        return entries, np.empty((win.shape[0], 0))
    entries.index = [f"{r.platform[:2]}-{r.mode}-{r.picks}-{i}" for i, r in enumerate(entries.itertuples())]
    return entries, np.column_stack(columns)


def size_portfolio(
    entries, payoff, engine, *, bankroll, risk_aversion=3.0, max_entry_fraction=0.02, max_total_fraction=0.25,
    max_player_fraction=0.04, max_game_fraction=0.08, min_ev_adj=0.0,
):
    """Stakes from the portfolio engine, using haircut returns and the simulated covariance.

    risk_aversion is 1 / Kelly fraction (3 is about third Kelly). Stakes are fractions of the bankroll;
    player and game limits count a stake against every player and game in the entry.
    Returns entries (those considered) with stake and weight columns, plus the engine's result.
    """
    use = entries["ev_adj"] > min_ev_adj
    if not use.any():
        raise ValueError("no entry has a positive haircut edge; nothing to size")
    entries, payoff = entries[use], payoff[:, use.to_numpy()]
    returns = payoff - 1.0
    mu = pd.Series(returns.mean(axis=0), index=entries.index)
    mu = mu - (entries["ev"] - entries["ev_adj"])  # haircut: lower each return to its ev_adj
    cov = pd.DataFrame(np.cov(returns.T), index=entries.index, columns=entries.index)
    exposure = pd.DataFrame(index=entries.index)
    for name in sorted({p for ps in entries["players"] for p in ps}):
        exposure[f"player:{name}"] = [float(name in ps) for ps in entries["players"]]
    for g in sorted({g for gs in entries["games"] for g in gs}):
        exposure[f"game:{g}"] = [float(g in gs) for gs in entries["games"]]
    limits = {c: (None, max_player_fraction) for c in exposure if c.startswith("player:")}
    limits |= {c: (None, max_game_fraction) for c in exposure if c.startswith("game:")}
    result = engine.optimize(
        mu, cov, bankroll=bankroll, risk_aversion=risk_aversion, max_total_fraction=max_total_fraction,
        max_position_fraction=max_entry_fraction, factor_exposures=exposure, factor_limits=limits,
    )
    out = entries.assign(weight=result.weights, stake=result.positions)
    return out[out["stake"] > 1e-6].sort_values("stake", ascending=False), result