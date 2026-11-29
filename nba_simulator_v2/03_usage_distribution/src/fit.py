"""Fit the two-step possession parameters from parsed chance records.

Every player-level rate is shrunk toward the league (empirical-Bayes pseudo
counts), and every state-level rate toward the player's pooled rate tilted by
the league's state effect. Players missing from the fit data get league values.

On-ball share, keep, and pass target. The only passes visible in PBP are
assists on made shots. In a lineup, let u_j be player j's share of terminal
actions (FGA, FT trips, turnovers), a_j the assisted share of j's makes, and
pi(h | j) the share of j's assisted makes that h passed. Each of j's actions is
split into a kept part u_j (1 - a_j) and a passed-in part u_j a_j credited to
passers by pi. pi(h | j) is proportional to h's credit *rate* on j's assisted
makes while both were on the floor, so a starter's larger raw pair count from
shared minutes does not crowd out a bench passer in a mixed lineup. Then

    on-ball share  w_h = u_h (1 - a_h) + sum_j u_j a_j pi(h | j)
    P(keep | h)        = u_h (1 - a_h) / w_h
    P(target j | h)   ~ u_j a_j pi(h | j)

When every action is a make this is exactly "on-ball share = unassisted makes
+ assists" and "P(keep) = unassisted makes / (unassisted makes + assists)".
Done in rate space, it also reproduces every player's share of shots and
turnovers, so a high-assist guard does not pass away his own misses.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.bundles import DefenseBundle, OffenseBundle
from src.config import TERMINALS, ZONES, GameStateBins, Shrinkage
from src.parse import DEF_COLS, OFF_COLS

_FG_CLIP = (0.01, 0.99)
_PROB_CLIP = (1e-4, 1 - 1e-4)


def _shrink(count, total, prior, m: float):
    count, total, prior = np.asarray(count, float), np.asarray(total, float), np.asarray(prior, float)
    denom = total + m
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (count + m * prior) / denom
    return np.where(denom > 0, out, prior)


def _tilt_logit(p, league_s, league):
    """Shift a player's probability by the league's logit difference for a state."""
    p = np.clip(p, *_PROB_CLIP)
    return expit(logit(p) + logit(np.clip(league_s, *_PROB_CLIP)) - logit(np.clip(league, *_PROB_CLIP)))


def _crosstab(ids: np.ndarray, cols: np.ndarray, n_cols: int, weights: np.ndarray | None = None) -> pd.DataFrame:
    frame = pd.DataFrame({"id": ids, "col": cols, "w": 1.0 if weights is None else weights})
    table = frame.groupby(["id", "col"])["w"].sum().unstack(fill_value=0.0)
    return table.reindex(columns=range(n_cols), fill_value=0.0)


def _on_floor(frame: pd.DataFrame, cols: list[str], by: np.ndarray, n_by: int) -> pd.DataFrame:
    ids = frame[cols].to_numpy(dtype=np.int64).ravel()
    return _crosstab(ids, np.repeat(by, len(cols)), n_by)


def two_step_from_shares(actor: np.ndarray, assisted: np.ndarray, source: np.ndarray):
    """On-ball share, P(keep | handler), and P(target | handler) for one state.

    ``actor`` and ``assisted`` are (5,); ``source[h, j]`` = P(passer h |
    assisted make by j), columns summing to 1 with a zero diagonal.
    """
    kept = actor * (1.0 - assisted)
    flow = source * (actor * assisted)[None, :]
    handler = kept + flow.sum(axis=1)
    keep = np.divide(kept, handler, out=np.ones_like(kept), where=handler > 0)
    out_flow = flow.sum(axis=1, keepdims=True)
    others = 1.0 - np.eye(len(actor))
    uniform = others / others.sum(axis=1, keepdims=True)
    pass_to = np.divide(flow, out_flow, out=uniform.copy(), where=out_flow > 0)
    return handler / handler.sum(), keep, pass_to


def _weights(rates: np.ndarray) -> np.ndarray:
    total = rates.sum()
    return rates / total if total > 0 else np.full(len(rates), 1.0 / len(rates))


def _strength(rates: np.ndarray, league_rate: float) -> float:
    """Lineup rate relative to five league-average players."""
    return float(rates.sum() / (len(rates) * league_rate)) if league_rate > 0 else 1.0


def _state_cols(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_s{s}" for s in range(n)]


@dataclass
class UsageParams:
    players: pd.DataFrame
    pairs: pd.DataFrame
    lineups: pd.DataFrame
    league: dict
    shrink: Shrinkage = field(default_factory=Shrinkage)
    n_states: int = 6

    def __post_init__(self) -> None:
        self._default = self._league_row()
        self._pair_map = {
            (int(h), int(j)): (float(n), float(opp))
            for h, j, n, opp in self.pairs[["passer", "target", "n", "opp"]].itertuples(index=False)
        }
        n_cols = [f"n_{i}" for i in range(1, 6)]
        self._lineup_map = {
            tuple(int(x) for x in key): (np.asarray(n, float), float(total))
            for key, n, total in zip(self.lineups[OFF_COLS].to_numpy(), self.lineups[n_cols].to_numpy(),
                                     self.lineups["n_total"].to_numpy(), strict=True)
        }
        self.offense_bundle = lru_cache(maxsize=4096)(self._offense_bundle)
        self.defense_bundle = lru_cache(maxsize=4096)(self._defense_bundle)

    def _league_row(self) -> pd.Series:
        lg, s = self.league, self.n_states
        values = {"usage_rate": lg["usage_rate"], "assisted": lg["assisted"], "pass_credit": lg["pass_credit"],
                  "and1": lg["and1"], "ft_pct": lg["ft_pct"], "stolen": lg["stolen"], "stl_rate": lg["stl_rate"],
                  "blk_rate": lg["blk_rate"], "oreb_rate": lg["oreb_rate"], "dreb_rate": lg["dreb_rate"]}
        for i in range(s):
            values[f"usage_s{i}"] = lg["usage_rate"]
            values[f"assisted_s{i}"] = lg["assisted_s"][i]
            for t, name in enumerate(TERMINALS):
                values[f"term_{name}_s{i}"] = lg["terminal_s"][i][t]
        for z, name in enumerate(ZONES):
            values[f"zone_{name}"] = lg["zone"][z]
            values[f"fg_{name}"] = lg["fg"][z]
        for k in range(3):
            values[f"trip_{k + 1}"] = lg["trip"][k]
        return pd.Series(values)

    def _rows(self, ids: tuple[int, ...]) -> pd.DataFrame:
        rows = self.players.reindex(list(ids))
        return rows.reindex(columns=self._default.index).fillna(self._default)

    def _source_matrix(self, ids: tuple[int, ...], credit: np.ndarray) -> np.ndarray:
        """source[h, j] = P(passer h | assisted make by j), restricted to this lineup."""
        n = len(ids)
        m = self.shrink.pass_source
        source = np.zeros((n, n))
        for j in range(n):
            others = np.arange(n) != j
            rate = np.zeros(n)
            for h in np.flatnonzero(others):
                count, opp = self._pair_map.get((ids[h], ids[j]), (0.0, 0.0))
                rate[h] = _shrink(count, opp, credit[h], m)
            source[:, j] = rate / rate.sum() if rate.sum() > 0 else others / others.sum()
        return source

    def pass_sources(self, lineup: tuple[int, ...]) -> pd.DataFrame:
        """P(passer row | assisted make by column) for a lineup, for inspection."""
        ids = tuple(sorted(int(x) for x in lineup))
        source = self._source_matrix(ids, self._rows(ids)["pass_credit"].to_numpy())
        return pd.DataFrame(source, index=list(ids), columns=list(ids))

    def _actor_share(self, ids: tuple[int, ...], rows: pd.DataFrame) -> np.ndarray:
        rate = rows["usage_rate"].to_numpy()
        rate_s = rows[_state_cols("usage", self.n_states)].to_numpy().T
        prior = rate / rate.sum()
        n, total = self._lineup_map.get(ids, (np.zeros(5), 0.0))
        share = _shrink(n, total, prior, self.shrink.usage_lineup)
        tilted = share[None, :] * rate_s / rate[None, :]
        return tilted / tilted.sum(axis=1, keepdims=True)

    def _offense_bundle(self, lineup: tuple[int, ...]) -> OffenseBundle:
        ids = tuple(sorted(int(x) for x in lineup))
        rows = self._rows(ids)
        s, lg = self.n_states, self.league
        assisted = rows[_state_cols("assisted", s)].to_numpy().T
        source = self._source_matrix(ids, rows["pass_credit"].to_numpy())
        actor = self._actor_share(ids, rows)
        handler, keep, pass_to = (np.stack(x) for x in zip(
            *(two_step_from_shares(actor[i], assisted[i], source) for i in range(s)), strict=True))
        terminal = np.stack([
            np.stack([rows[f"term_{t}_s{i}"].to_numpy() for t in TERMINALS], axis=1) for i in range(s)
        ])
        terminal /= terminal.sum(axis=2, keepdims=True)
        zone = rows[[f"zone_{z}" for z in ZONES]].to_numpy()
        zone /= zone.sum(axis=1, keepdims=True)
        fg_base = logit(np.clip(rows[[f"fg_{z}" for z in ZONES]].to_numpy(), *_FG_CLIP))
        shift = np.asarray(lg["fg_state_shift"])[:, None, None]
        trip = rows[["trip_1", "trip_2", "trip_3"]].to_numpy()
        return OffenseBundle(
            ids=np.asarray(ids), handler=handler, keep=keep, pass_to=pass_to, actor_share=actor,
            terminal=terminal, team_tov=np.asarray(lg["team_tov_s"]), zone=zone,
            fg=np.clip(expit(fg_base[None] + shift), *_FG_CLIP), and1=rows["and1"].to_numpy(),
            trip=trip / trip.sum(axis=1, keepdims=True), ft_pct=rows["ft_pct"].to_numpy(),
            stolen=rows["stolen"].to_numpy(), oreb=rows["oreb_rate"].to_numpy(), team_oreb=float(lg["team_oreb"]),
            reb_kind_factor=np.asarray(lg["reb_kind_factor"]), p_empty=float(lg["p_empty"]),
        )

    def _defense_bundle(self, lineup: tuple[int, ...]) -> DefenseBundle:
        ids = tuple(sorted(int(x) for x in lineup))
        rows = self._rows(ids)
        lg = self.league
        stl = rows["stl_rate"].to_numpy()
        blk = rows["blk_rate"].to_numpy()
        return DefenseBundle(
            ids=np.asarray(ids), steal_factor=_strength(stl, lg["stl_rate"]), steal_w=_weights(stl),
            block_given_miss=np.clip(np.asarray(lg["block_given_miss"]) * _strength(blk, lg["blk_rate"]), 0.0, 0.5),
            block_w=_weights(blk), dreb=rows["dreb_rate"].to_numpy(), team_dreb=float(lg["team_dreb"]),
        )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.players.to_parquet(directory / "players.parquet")
        self.pairs.to_parquet(directory / "pairs.parquet", index=False)
        self.lineups.to_parquet(directory / "lineups.parquet", index=False)
        meta = {"league": self.league, "shrink": asdict(self.shrink), "n_states": self.n_states}
        (directory / "params.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path) -> UsageParams:
        meta = json.loads((directory / "params.json").read_text())
        return cls(
            players=pd.read_parquet(directory / "players.parquet"),
            pairs=pd.read_parquet(directory / "pairs.parquet"),
            lineups=pd.read_parquet(directory / "lineups.parquet"),
            league=meta["league"], shrink=Shrinkage(**meta["shrink"]), n_states=int(meta["n_states"]),
        )


def _usage(ch: pd.DataFrame, acted: pd.DataFrame, n_s: int, sh: Shrinkage, out: dict, league: dict) -> pd.DataFrame:
    expo = _on_floor(ch, OFF_COLS, ch["state"].to_numpy(), n_s)
    used = _crosstab(acted["actor"].to_numpy(np.int64), acted["state"].to_numpy(), n_s).reindex(expo.index,
                                                                                                fill_value=0.0)
    league["usage_rate"] = float(used.to_numpy().sum() / expo.to_numpy().sum())
    pooled = _shrink(used.sum(axis=1), expo.sum(axis=1), league["usage_rate"], sh.usage_player)
    out["usage_rate"] = pd.Series(pooled, index=expo.index)
    out["expo"] = expo.sum(axis=1)
    for s in range(n_s):
        out[f"usage_s{s}"] = pd.Series(_shrink(used[s], expo[s], pooled, sh.usage_state), index=expo.index)
    return expo


def _assisted(made: pd.DataFrame, n_s: int, sh: Shrinkage, out: dict, league: dict) -> None:
    """Assisted share of each shooter's makes, by state."""
    fgm = _crosstab(made["actor"].to_numpy(np.int64), made["state"].to_numpy(), n_s)
    is_ast = made["assister"].notna().to_numpy()
    ast = _crosstab(made["actor"].to_numpy(np.int64), made["state"].to_numpy(), n_s, is_ast.astype(float))
    ast = ast.reindex(fgm.index, fill_value=0.0)
    lg = ast.to_numpy().sum() / fgm.to_numpy().sum()
    state_fgm = fgm.sum(axis=0)
    lg_s = np.where(state_fgm > 0, ast.sum(axis=0) / state_fgm.clip(lower=1), lg)
    league["assisted"], league["assisted_s"] = float(lg), lg_s.tolist()
    pooled = _shrink(ast.sum(axis=1), fgm.sum(axis=1), lg, sh.assisted)
    out["assisted"] = pd.Series(pooled, index=fgm.index)
    for s in range(n_s):
        prior = _tilt_logit(pooled, lg_s[s], lg)
        out[f"assisted_s{s}"] = pd.Series(_shrink(ast[s], fgm[s], prior, sh.assisted_state), index=fgm.index)


def _pass_pairs(made: pd.DataFrame, sh: Shrinkage, out: dict, league: dict) -> pd.DataFrame:
    """Passer->shooter credit counts and opportunities (shooter's assisted makes with passer on floor)."""
    assisted = made[made["assister"].notna()]
    lineup = assisted[OFF_COLS].to_numpy(np.int64)
    shooter = assisted["actor"].to_numpy(np.int64)
    teammate = lineup != shooter[:, None]
    opp = pd.DataFrame({"passer": lineup[teammate], "target": np.repeat(shooter, 5)[teammate.ravel()]})
    opp = opp.groupby(["passer", "target"]).size().rename("opp")
    credit = pd.DataFrame({"passer": assisted["assister"].astype(np.int64).to_numpy(), "target": shooter})
    credit = credit.groupby(["passer", "target"]).size().rename("n")
    pairs = pd.concat([credit, opp], axis=1).fillna(0.0).reset_index()

    per_passer = pairs.groupby("passer")[["n", "opp"]].sum()
    league["pass_credit"] = float(per_passer["n"].sum() / per_passer["opp"].sum()) if len(per_passer) else 0.25
    out["pass_credit"] = pd.Series(_shrink(per_passer["n"], per_passer["opp"], league["pass_credit"], sh.pass_credit),
                                   index=per_passer.index)
    return pairs.astype({"passer": np.int64, "target": np.int64, "n": float, "opp": float})


def _terminal(acted: pd.DataFrame, n_s: int, sh: Shrinkage, out: dict, league: dict) -> None:
    t_index = acted["kind"].map({name: i for i, name in enumerate(TERMINALS)}).to_numpy()
    cell = acted["state"].to_numpy() * len(TERMINALS) + t_index
    table = _crosstab(acted["actor"].to_numpy(np.int64), cell, n_s * len(TERMINALS))
    idx = table.index
    counts = table.to_numpy().reshape(-1, n_s, len(TERMINALS))
    lg = counts.sum(axis=(0, 1)) / counts.sum()
    state_totals = counts.sum(axis=(0, 2))[:, None]
    lg_s = np.where(state_totals > 0, counts.sum(axis=0) / np.maximum(state_totals, 1), lg[None, :])
    league["terminal_s"], league["terminal"] = lg_s.tolist(), lg.tolist()
    pooled_counts = counts.sum(axis=1)
    pooled = _shrink(pooled_counts, pooled_counts.sum(axis=1, keepdims=True), lg[None, :], sh.terminal)
    for s in range(n_s):
        prior = pooled * (lg_s[s] / lg)[None, :]
        prior /= prior.sum(axis=1, keepdims=True)
        p = _shrink(counts[:, s, :], counts[:, s, :].sum(axis=1, keepdims=True), prior, sh.terminal_state)
        for t, name in enumerate(TERMINALS):
            out[f"term_{name}_s{s}"] = pd.Series(p[:, t], index=idx)


def _shooting(ch: pd.DataFrame, n_s: int, sh: Shrinkage, out: dict, league: dict) -> None:
    fga = ch[ch["kind"].eq("fga") & ch["actor"].notna()]
    actor, zone = fga["actor"].to_numpy(np.int64), fga["zone"].to_numpy()
    att = _crosstab(actor, zone, len(ZONES))
    made = _crosstab(actor, zone, len(ZONES), fga["made"].to_numpy(float)).reindex(att.index, fill_value=0.0)
    lg_zone = att.sum(axis=0).to_numpy() / att.to_numpy().sum()
    zone_att = att.sum(axis=0).to_numpy()
    overall = made.to_numpy().sum() / att.to_numpy().sum()
    lg_fg = np.where(zone_att > 0, made.sum(axis=0).to_numpy() / np.maximum(zone_att, 1), overall)
    league["zone"], league["fg"] = lg_zone.tolist(), lg_fg.tolist()
    zone_p = _shrink(att.to_numpy(), att.to_numpy().sum(axis=1, keepdims=True), lg_zone[None, :], sh.zone)
    fg_p = _shrink(made.to_numpy(), att.to_numpy(), lg_fg[None, :], sh.fg_zone)
    for z, name in enumerate(ZONES):
        out[f"zone_{name}"] = pd.Series(zone_p[:, z], index=att.index)
        out[f"fg_{name}"] = pd.Series(fg_p[:, z], index=att.index)

    expected = lg_fg[zone]
    shift = []
    for s in range(n_s):
        in_s = fga["state"].to_numpy() == s
        if not in_s.any():
            shift.append(0.0)
            continue
        actual = fga["made"].to_numpy()[in_s].mean()
        shift.append(float(logit(np.clip(actual, *_PROB_CLIP)) - logit(np.clip(expected[in_s].mean(), *_PROB_CLIP))))
    league["fg_state_shift"] = shift

    makes = fga[fga["made"]]
    fgm = makes.groupby("actor").size()
    and1 = makes.groupby("actor")["and1"].sum()
    league["and1"] = float(and1.sum() / fgm.sum())
    out["and1"] = pd.Series(_shrink(and1.reindex(fgm.index, fill_value=0), fgm, league["and1"], sh.and1),
                            index=fgm.index.astype(np.int64))


def _free_throws(ch: pd.DataFrame, sh: Shrinkage, out: dict, league: dict) -> None:
    trips = ch[ch["kind"].eq("ft_trip") & ch["actor"].notna()]
    size = trips["fta"].clip(1, 3).to_numpy() - 1
    sizes = _crosstab(trips["actor"].to_numpy(np.int64), size, 3)
    lg_trip = sizes.sum(axis=0).to_numpy() / sizes.to_numpy().sum()
    league["trip"] = lg_trip.tolist()
    trip_p = _shrink(sizes.to_numpy(), sizes.to_numpy().sum(axis=1, keepdims=True), lg_trip[None, :], sh.trip)
    for k in range(3):
        out[f"trip_{k + 1}"] = pd.Series(trip_p[:, k], index=sizes.index)

    shots = ch[ch["fta"].gt(0) & ch["actor"].notna()].groupby("actor")[["fta", "ftm"]].sum()
    league["ft_pct"] = float(shots["ftm"].sum() / shots["fta"].sum())
    out["ft_pct"] = pd.Series(_shrink(shots["ftm"], shots["fta"], league["ft_pct"], sh.ft_pct),
                              index=shots.index.astype(np.int64))


def _defense(ch: pd.DataFrame, sh: Shrinkage, out: dict, league: dict) -> None:
    tov = ch[ch["kind"].eq("tov")]
    n_tov = tov.groupby("actor").size()
    n_stolen = tov[tov["stealer"].notna()].groupby("actor").size().reindex(n_tov.index, fill_value=0)
    league["stolen"] = float(n_stolen.sum() / n_tov.sum())
    out["stolen"] = pd.Series(_shrink(n_stolen, n_tov, league["stolen"], sh.stolen), index=n_tov.index.astype(np.int64))

    zero = np.zeros(len(ch), dtype=int)
    expo_def = _on_floor(ch, DEF_COLS, zero, 1)[0]
    steals = ch["stealer"].dropna().astype(np.int64).value_counts().reindex(expo_def.index, fill_value=0)
    league["stl_rate"] = float(steals.sum() / expo_def.sum())
    out["stl_rate"] = pd.Series(_shrink(steals, expo_def, league["stl_rate"], sh.defense_rate), index=expo_def.index)

    fga = ch[ch["kind"].eq("fga")]
    expo_fga = _on_floor(fga, DEF_COLS, np.zeros(len(fga), dtype=int), 1)[0]
    blocks = fga["blocker"].dropna().astype(np.int64).value_counts().reindex(expo_fga.index, fill_value=0)
    league["blk_rate"] = float(blocks.sum() / expo_fga.sum())
    out["blk_rate"] = pd.Series(_shrink(blocks, expo_fga, league["blk_rate"], sh.defense_rate), index=expo_fga.index)

    missed = fga[~fga["made"]]
    by_zone = missed.groupby("zone").agg(n=("made", "size"), blk=("blocker", lambda s: s.notna().sum()))
    by_zone = by_zone.reindex(range(len(ZONES)), fill_value=0)
    league["block_given_miss"] = (by_zone["blk"] / by_zone["n"].clip(lower=1)).tolist()


def _rebounding(rb: pd.DataFrame, sh: Shrinkage, out: dict, league: dict) -> None:
    n = len(rb)
    zero = np.zeros(n, dtype=int)
    credited = rb[rb["rebounder"].notna()]
    for side, cols, is_off in (("oreb", OFF_COLS, True), ("dreb", DEF_COLS, False)):
        expo = _on_floor(rb, cols, zero, 1)[0]
        own = credited[credited["oreb"].eq(is_off)]["rebounder"].astype(np.int64).value_counts()
        own = own.reindex(expo.index, fill_value=0)
        league[f"{side}_rate"] = float(own.sum() / (5 * n))
        out[f"{side}_rate"] = pd.Series(_shrink(own, expo, league[f"{side}_rate"], sh.rebound), index=expo.index)
    team = rb[rb["rebounder"].isna()]
    league["team_oreb"] = float(team["oreb"].sum() / n)
    league["team_dreb"] = float((~team["oreb"].astype(bool)).sum() / n)
    p_all = rb["oreb"].mean()
    factors = []
    for kind in ("fg", "ft"):
        p_k = rb.loc[rb["miss_kind"].eq(kind), "oreb"].mean() if rb["miss_kind"].eq(kind).any() else p_all
        p_k, p_a = np.clip([p_k, p_all], *_PROB_CLIP)
        factors.append(float((p_k / (1 - p_k)) / (p_a / (1 - p_a))))
    league["reb_kind_factor"] = factors


def _lineup_counts(acted: pd.DataFrame) -> pd.DataFrame:
    lineup = acted[OFF_COLS].to_numpy(dtype=np.int64)
    pos = np.argmax(lineup == acted["actor"].to_numpy(np.int64)[:, None], axis=1)
    on_court = (lineup == acted["actor"].to_numpy(np.int64)[:, None]).any(axis=1)
    frame = pd.DataFrame(lineup[on_court], columns=OFF_COLS).assign(pos=pos[on_court])
    table = frame.groupby([*OFF_COLS, "pos"]).size().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)
    table.columns = [f"n_{i}" for i in range(1, 6)]
    table["n_total"] = table.sum(axis=1)
    return table.reset_index()


def fit_params(chances: pd.DataFrame, rebounds: pd.DataFrame, possessions: pd.DataFrame,
               bins: GameStateBins, shrink: Shrinkage) -> UsageParams:
    """Fit every Layer 3 parameter from parsed records (see module docstring)."""
    n_s = bins.n_states
    ch = chances[(chances[OFF_COLS + DEF_COLS] >= 0).all(axis=1)]
    acted = ch[ch["kind"].isin(TERMINALS) & ch["actor"].notna()]
    acted = acted.assign(actor=acted["actor"].astype(np.int64))
    out: dict[str, pd.Series] = {}
    league: dict = {}

    _usage(ch, acted, n_s, shrink, out, league)
    made = acted[acted["kind"].eq("fga") & acted["made"]]
    _assisted(made, n_s, shrink, out, league)
    pairs = _pass_pairs(made, shrink, out, league)
    _terminal(acted, n_s, shrink, out, league)
    _shooting(ch, n_s, shrink, out, league)
    _free_throws(ch, shrink, out, league)
    _defense(ch, shrink, out, league)
    _rebounding(rebounds[(rebounds[OFF_COLS + DEF_COLS] >= 0).all(axis=1)], shrink, out, league)

    team_tov = ch.groupby("state")["kind"].apply(lambda k: k.eq("team_tov").mean()).reindex(range(n_s))
    league["team_tov_s"] = team_tov.fillna(ch["kind"].eq("team_tov").mean()).tolist()
    league["p_empty"] = float(possessions["n_chances"].eq(0).mean())

    players = pd.DataFrame(out)
    players.index = players.index.astype(np.int64).rename("player_id")
    return UsageParams(players=players, pairs=pairs, lineups=_lineup_counts(acted), league=league,
                       shrink=shrink, n_states=n_s)
