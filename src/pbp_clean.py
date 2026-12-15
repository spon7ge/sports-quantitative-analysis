"""Play-by-play -> model-ready tables.

usage: python clean_pbp.py s27_pbp_cleaned.parquet out_dir [player_gamelogs.parquet]
writes: events, stints, player_game, team_game, qa_report (parquet)
"""
import sys, re, collections, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

P = [f"player_{i}" for i in range(1, 6)]
O = [f"opp_player_{i}" for i in range(1, 6)]
H = [f"home_{i}" for i in range(1, 6)]
A = [f"away_{i}" for i in range(1, 6)]
TEAM_ID_MIN = 1_610_000_000


def norm(x):
    """Strip diacritics: the feed writes both Jokic and Jokić."""
    return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode()


def name_match(full, last, initial=""):
    """full='Jalen Williams' matches last='Williams' or 'Jal. Williams'."""
    suffix = r"\s+(Jr|Sr|II|III|IV)\.?$"  # the feed adds and drops these freely
    full, last = re.sub(suffix, "", norm(full)), re.sub(suffix, "", norm(last))
    m = re.match(r"^([A-Z][a-z]{0,3})\. (.+)$", last)
    if m:
        initial, last = m[1], m[2]
    return (full == last or full.endswith(" " + last)) and full.startswith(initial)


def load(path):
    d = pd.read_parquet(path).sort_values(["gameId", "actionId"]).reset_index(drop=True)
    c = d.clock.str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    d["sec_left"] = c[0] * 60 + c[1]
    plen = np.where(d.period <= 4, 720, 300)
    start = np.where(d.period <= 4, (d.period - 1) * 720, 2880 + (d.period - 5) * 300)
    d["elapsed"] = start + plen - d.sec_left
    d["is_bare_desc"] = (d.description == d.subType) & d.actionType.isin(
        ["Made Shot", "Missed Shot", "Free Throw", "Rebound", "Turnover"])
    # STEAL / BLOCK rows arrive with an empty actionType
    d.loc[(d.actionType == "") & d.description.str.contains(" STEAL "), "actionType"] = "Steal"
    d.loc[(d.actionType == "") & d.description.str.contains(" BLOCK "), "actionType"] = "Block"
    is_team = d.personId >= TEAM_ID_MIN
    d["team_id"] = np.where(is_team, d.personId, d.teamId)
    d["player_id"] = np.where(is_team, 0, d.personId)
    return d


def orient_lineups(d):
    """Raw lineup columns are relative to the acting team. Re-orient to home/away."""
    loc = d.location.where(d.location.isin(["h", "v"]))
    own, opp = d[P].astype(object).values, d[O].astype(object).values
    home = np.where((loc == "h").values[:, None], own, opp)
    away = np.where((loc == "h").values[:, None], opp, own)
    home[loc.isna().values] = np.nan
    away[loc.isna().values] = np.nan
    lu = pd.DataFrame(np.hstack([home, away]), columns=H + A, index=d.index)
    lu = lu.where(lu.notna(), np.nan)
    d = pd.concat([d.drop(columns=P + O), lu], axis=1)
    g = [d.gameId, d.period]
    d[H + A] = d[H + A].groupby(g).ffill()
    d[H + A] = d[H + A].groupby(g).bfill()

    teams = (d[loc.notna() & (d.team_id > 0)].assign(side=loc)
             .groupby(["gameId", "side"]).team_id.first().unstack())
    d["home_team_id"] = d.gameId.map(teams.h)
    d["away_team_id"] = d.gameId.map(teams.v)
    d["side"] = np.select([d.team_id == d.home_team_id, d.team_id == d.away_team_id], ["h", "v"], "")
    return d


def build_id_map(d, logs=None):
    """(team_id, full name) -> personId. Never join on name alone."""
    named = d.playerName.fillna("").ne("") & d.playerNameI.fillna("").ne("")
    acts = d[(d.player_id > 0) & named]
    actors = collections.defaultdict(set)
    for t, last, ni, i in acts[["team_id", "playerName", "playerNameI", "player_id"]].drop_duplicates().values:
        actors[t].add((last, ni.split(".")[0], i))
    # strongest evidence: on a sub row, personId is the player who just left the lineup
    from_sub = collections.defaultdict(collections.Counter)
    prev = d[H + A].shift()
    for k in d.index[(d.actionType == "Substitution") & d.side.ne("")]:
        cols = H if d.at[k, "side"] == "h" else A
        left = set(prev.loc[k, cols]) - set(d.loc[k, cols])
        if len(left) == 1:
            full = left.pop()
            if isinstance(full, str) and name_match(full, d.at[k, "playerName"]):
                from_sub[(d.at[k, "team_id"], full)][d.at[k, "player_id"]] += 1
    pairs = set()
    for side, cols, tc in (("h", H, "home_team_id"), ("v", A, "away_team_id")):
        for c in cols:
            pairs |= set(map(tuple, d[[tc, c]].dropna().drop_duplicates().values))
    mapping, unresolved = {}, []
    roster = collections.defaultdict(set)
    if logs is not None:  # official ids beat anything inferred from the events
        for t, n, i in logs[["team_id", "player_name", "player_id"]].drop_duplicates().values:
            roster[(t, norm(n))].add(i)
    for k, (t, full) in enumerate(sorted(pairs)):
        if len(roster.get((t, norm(full)), ())) == 1:
            mapping[(t, full)] = next(iter(roster[(t, norm(full))]))
            continue
        if from_sub.get((t, full)):
            ids = {from_sub[(t, full)].most_common(1)[0][0]}
        else:
            ids = {i for last, ini, i in actors[t] if name_match(full, last, ini)}
        if not ids:  # family name listed first, e.g. Yang Hansen
            ids = {i for last, _, i in actors[t] if norm(full).startswith(norm(last) + " ")}
        if not ids:  # traded player with no event for this team
            ids = {i for v in actors.values() for last, ini, i in v if name_match(full, last, ini)}
        if len(ids) == 1:
            mapping[(t, full)] = next(iter(ids))
        else:  # placeholder id, reported in QA; fix with a roster table
            mapping[(t, full)] = -(k + 1)
            unresolved.append(f"{t}:{full}")
    return mapping, unresolved


# wrong player listed for all of the first overtime; confirmed against box-score minutes
LINEUP_FIXES = [  # gameId, period, listed, actually on court
    ("0022500001", 5, "Aaron Wiggins", "Isaiah Hartenstein"),
    ("0022500095", 5, "Carter Bryant", "Luke Kornet"),
    ("0022500955", 5, "Bub Carrington", "Will Riley"),
    ("0022501058", 5, "Rudy Gobert", "Bones Hyland"),
]


def fix_lineups(d, idmap):
    ids = {full: (t, i) for (t, full), i in idmap.items()}
    for game, period, wrong, right in LINEUP_FIXES:
        rows = (d.gameId == game) & (d.period == period)
        if not rows.any():
            continue
        for c in H + A:
            hit = rows & (d[c] == wrong)
            d.loc[hit, c] = right
            d.loc[hit, c + "_id"] = ids[right][1]
    return d


def fix_orphan_blocks(d):
    """Some BLOCK rows arrive with personId 0 and only a surname. Resolve it from the lineups."""
    n = 0
    for i in d.index[(d.actionType == "Block") & (d.player_id == 0)]:
        who = re.match(r"^(.+?) BLOCK \(", d.at[i, "description"])  # playerName is blank on these rows
        if not who:
            continue
        hits = [(side, d.at[i, c + "_id"]) for side, cols in (("h", H), ("v", A)) for c in cols
                if name_match(d.at[i, c], who[1])]
        if len(hits) == 1:
            side, pid = hits[0]
            d.at[i, "player_id"], d.at[i, "side"] = pid, side
            d.at[i, "team_id"] = d.at[i, "home_team_id" if side == "h" else "away_team_id"]
            n += 1
    print("blocks recovered from lineups:", n)
    return d


def score_events(d):
    """Derive points, FT results, rebound type and assister from the event stream."""
    ft = d.actionType == "Free Throw"
    d["ft_made"] = ft & ~d.description.str.startswith("MISS") & ~d.is_bare_desc
    # bare free throws: recover result from the scoreboard
    for i in d.index[ft & d.is_bare_desc]:
        col = "scoreHome" if d.at[i, "side"] == "h" else "scoreAway"
        d.at[i, "ft_made"] = bool(d.at[i, col] > d.at[i - 1, col])
    d["fga"] = d.actionType.isin(["Made Shot", "Missed Shot"])
    d["fgm"] = d.actionType == "Made Shot"
    d["pts"] = np.where(d.fgm, d.shotValue, d.ft_made.astype(int))
    for s in "hv":
        d[f"score_{s}"] = d.pts.where(d.side == s, 0).groupby(d.gameId).cumsum()

    d["reb_type"] = ""
    last_miss, gid = None, None
    for i, g, at, sub, side, pid, made in d[["gameId", "actionType", "subType", "side",
                                             "player_id", "ft_made"]].itertuples():
        if g != gid:
            last_miss, gid = None, g
        if at in ("Missed Shot", "Heave"):
            last_miss = (side, False)
        elif at == "Free Throw" and not made:
            m = re.search(r"(\d) of (\d)", sub)
            dead = (m is None or m[1] != m[2] or "Flagrant" in sub
                    or "Clear Path" in sub or "Technical" in sub)
            last_miss = (side, dead)
        elif at == "Rebound" and last_miss:
            miss_side, dead = last_miss
            if dead and pid == 0:
                d.at[i, "reb_type"] = "dead"
            else:
                d.at[i, "reb_type"] = "off" if side == miss_side else "def"
    return d


def add_assists(d):
    d["assist_id"] = 0
    unresolved = 0
    pat = re.compile(r"\(([^()]+?) \d+ AST\)")
    for i in d.index[d.fgm]:
        m = pat.search(d.at[i, "description"])
        if not m:
            continue
        cols = H if d.at[i, "side"] == "h" else A
        ids_cols = [c + "_id" for c in cols]
        hits = [pid for c, pid in zip(cols, d.loc[i, ids_cols])
                if pid != d.at[i, "player_id"]
                and name_match(d.at[i, c], m[1])]
        if len(hits) > 1:  # "Jackson Jr." must not also match "GG Jackson"
            exact = [pid for c, pid in zip(cols, d.loc[i, ids_cols])
                     if pid in hits and norm(d.at[i, c]).endswith(" " + norm(m[1]))]
            hits = exact or hits
        if len(hits) == 1:
            d.at[i, "assist_id"] = hits[0]
        else:
            unresolved += 1
    return d, unresolved


def build_stints(d):
    d["next_elapsed"] = d.groupby(["gameId", "period"]).elapsed.shift(-1)
    end = np.where(d.period <= 4, d.period * 720, 2880 + (d.period - 4) * 300)
    d["dur"] = d.next_elapsed.fillna(pd.Series(end, index=d.index)) - d.elapsed
    key = pd.util.hash_pandas_object(d[[c + "_id" for c in H + A]], index=False)
    new = (key != key.shift()) | (d.gameId != d.gameId.shift()) | (d.period != d.period.shift())
    d["stint_id"] = new.cumsum()
    keep = ["gameId", "period", "home_team_id", "away_team_id"] + [c + "_id" for c in H + A]
    s = d.groupby("stint_id")[keep].first()
    s["start"] = d.groupby("stint_id").elapsed.min()
    s["seconds"] = d.groupby("stint_id").dur.sum()
    first = d.groupby("stint_id")[["score_h", "score_v"]].first()
    s["start_margin_home"] = first.score_h - first.score_v
    return d, s.reset_index()


def player_game(d):
    on = collections.defaultdict(lambda: collections.Counter())
    cols = [c + "_id" for c in H + A]
    fields = ["gameId", "period", "actionType", "side", "player_id", "assist_id", "shotValue",
              "fgm", "fga", "ft_made", "pts", "reb_type", "dur", "subType"] + cols
    for r in d[fields].itertuples(index=False):
        five = {"h": r[14:19], "v": r[19:24]}
        g = r.gameId
        for s in "hv":
            for p in five[s]:
                c = on[(g, s, p)]
                c["seconds"] += r.dur
                c[f"seconds_p{min(r.period, 5)}"] += r.dur
                mine = r.side == s
                # opportunities while on court (denominators for rate models)
                if mine:
                    c["on_fga"] += r.fga
                    c["on_fta"] += r.actionType == "Free Throw"
                    c["on_tov"] += r.actionType == "Turnover"
                    c["on_tm_fgm"] += r.fgm and r.player_id != p
                if r.reb_type in ("off", "def"):
                    kind = r.reb_type if mine else ("def" if r.reb_type == "off" else "off")
                    c[f"{kind[0]}reb_chances"] += 1
        if r.assist_id:
            on[(g, r.side, r.assist_id)]["ast"] += 1
        if r.player_id and r.side:
            c = on[(g, r.side, r.player_id)]
            if r.fga:
                c["fga"] += 1
                c["fgm"] += r.fgm
                c["fg3a"] += r.shotValue == 3
                c["fg3m"] += r.fgm and r.shotValue == 3
            if r.actionType == "Free Throw":
                c["fta"] += 1
                c["ftm"] += r.ft_made
            c["pts"] += r.pts
            c["oreb"] += r.actionType == "Rebound" and r.reb_type == "off"
            c["dreb"] += r.actionType == "Rebound" and r.reb_type == "def"
            c["tov"] += r.actionType == "Turnover"
            c["stl"] += r.actionType == "Steal"
            c["blk"] += r.actionType == "Block"
            c["pf"] += r.actionType == "Foul" and "Technical" not in r.subType and r.subType not in ("Defense 3 Second", "Flopping", "Double Technical")
    pg = pd.DataFrame.from_dict(on, orient="index").fillna(0)
    pg.index.names = ["gameId", "side", "player_id"]
    pg = pg.reset_index()
    pg["minutes"] = pg.seconds / 60
    pg["reb"] = pg.oreb + pg.dreb
    starters = set()
    for r in d.groupby("gameId").head(10).groupby("gameId").first()[cols].itertuples():
        starters |= {(r.Index, p) for p in r[1:]}
    pg["starter"] = [(g, p) in starters for g, p in zip(pg.gameId, pg.player_id)]
    used = pg.fga + 0.44 * pg.fta + pg.tov
    avail = pg.on_fga + 0.44 * pg.on_fta + pg.on_tov
    pg["usage"] = used / avail.replace(0, np.nan)
    return pg


def team_game(d, pg):
    cols = ["fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "pts", "oreb", "dreb", "ast", "tov"]
    tg = pg.groupby(["gameId", "side"])[cols].sum()
    x = d[d.side != ""]
    tg["team_oreb"] = x[(x.player_id == 0) & (x.reb_type == "off")].groupby(["gameId", "side"]).size()
    tg["team_dreb"] = x[(x.player_id == 0) & (x.reb_type == "def")].groupby(["gameId", "side"]).size()
    tg["team_tov"] = x[(x.player_id == 0) & (x.actionType == "Turnover")].groupby(["gameId", "side"]).size()
    tg["heaves"] = x[x.actionType == "Heave"].groupby(["gameId", "side"]).size()
    tg = tg.fillna(0)
    tg["poss"] = tg.fga + 0.44 * tg.fta - tg.oreb - tg.team_oreb + tg.tov + tg.team_tov
    info = d.groupby("gameId")[["home_team_id", "away_team_id"]].first()
    info["periods"] = d.groupby("gameId").period.max()
    return tg.reset_index().join(info, on="gameId")


def qa(d, pg, tg):
    out = pd.DataFrame(index=sorted(d.gameId.unique()))
    exp = 240 + 25 * (d.groupby("gameId").period.max() - 4)
    mins = pg.groupby(["gameId", "side"]).minutes.sum().unstack()
    out["bad_minutes"] = ((mins.sub(exp, axis=0)).abs() > 0.1).any(axis=1)
    out["bad_score"] = False
    for s, col in (("h", "scoreHome"), ("v", "scoreAway")):
        # "End of period" rows can carry a stale score
        last = d[d.actionType != "period"].groupby("gameId")[col].last()
        out["bad_score"] |= d.groupby("gameId")[f"score_{s}"].last() != last
    # running counters printed in the descriptions are an independent check
    # max, not running: and-one baskets print the total including the later free throw
    tag = d.description.str.extract(r"\((\d+) PTS\)")[0].astype(float)
    t = d.assign(tag=tag).groupby(["gameId", "player_id"]).agg(tag=("tag", "max"), pts=("pts", "sum"))
    out["pts_counter_errors"] = (t.tag.notna() & (t.tag != t.pts)).groupby("gameId").sum()
    reb = d.description.str.extract(r"\(Off:(\d+) Def:(\d+)\)").astype(float)
    bad = pd.Series(False, index=d.index)
    for j, kind in enumerate(["off", "def"]):
        r = (d.reb_type == kind).astype(int).groupby([d.gameId, d.player_id]).cumsum()
        bad |= reb[j].notna() & (reb[j] != r)
    out["reb_counter_errors"] = bad.groupby(d.gameId).sum()
    out["bare_desc_share"] = d.groupby("gameId").is_bare_desc.mean()
    out["assists_usable"] = out.bare_desc_share < 0.02
    out.index.name = "gameId"
    return out.reset_index()


LABELS = {"minutes": "minutes", "pts": "pts", "fgm": "fgm", "fga": "fga", "fg3_m": "fg3m",
          "fg3_a": "fg3a", "ftm": "ftm", "fta": "fta", "oreb": "oreb", "dreb": "dreb", "reb": "reb",
          "ast": "ast", "tov": "tov", "stl": "stl", "blk": "blk", "pf": "pf"}


def merge_logs(pg, logs):
    """Official box score supplies the labels; play-by-play supplies on-court context."""
    info = ["game_id", "player_id", "team_id", "player_name", "game_date", "matchup", "pos",
            "start_position", "game_total", "player_team_spread"]
    lg = logs[info + list(LABELS)].rename(columns={**LABELS, "game_id": "gameId"})
    old = pg.drop(columns=["team_id", "player_name"])
    m = lg.merge(old, on=["gameId", "player_id"], how="outer", suffixes=("", "_pbp"), indicator=True)
    # zero-second lineup appearances that the box score does not count as playing
    m = m[~((m._merge == "right_only") & (m.minutes_pbp == 0))].copy()
    m["has_pbp"] = m.gameId.isin(set(pg.gameId))
    both = m._merge == "both"
    stats = [c for c in LABELS.values() if c != "minutes"]
    m["stat_disagrees"] = both & np.logical_or.reduce(
        [m[c + "_pbp"].notna() & (m[c] != m[c + "_pbp"]) for c in stats])
    # a minutes gap means the lineup was wrong, so on-court denominators are suspect
    m["lineup_suspect"] = both & ((m.minutes - m.minutes_pbp).abs() > 0.5)
    m["is_home"] = m.matchup.str.contains("vs.", regex=False)
    # PBP starters are complete; logs leave start_position blank for one whole game
    m["starter"] = m.starter.where(m.starter.notna(), m.start_position.fillna("") != "")
    m["starter"] = m.starter.astype("boolean")
    listed = m.start_position.fillna("").ne("").groupby(m.gameId).transform("any")
    m.loc[~m.has_pbp & ~listed, "starter"] = pd.NA  # unknown, not "came off the bench"
    drop = [c for c in m if c.endswith("_pbp") and c != "has_pbp"] + ["_merge", "side", "seconds", "matchup"]
    return m.drop(columns=drop)


def main(src, out, logs_path=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = orient_lineups(load(src))
    logs = pd.read_parquet(logs_path) if logs_path else None
    idmap, bad_ids = build_id_map(d, logs)
    for cols, tc in ((H, "home_team_id"), (A, "away_team_id")):
        for c in cols:
            d[c + "_id"] = [idmap.get((t, n), 0) for t, n in zip(d[tc], d[c])]
    d = fix_lineups(d, idmap)
    d = fix_orphan_blocks(d)
    d = score_events(d)
    d, bad_ast = add_assists(d)
    d, stints = build_stints(d)
    pg = player_game(d)
    tg = team_game(d, pg)
    pg["team_id"] = pg.set_index(["gameId", "side"]).index.map(
        tg.assign(t=np.where(tg.side == "h", tg.home_team_id, tg.away_team_id))
        .set_index(["gameId", "side"]).t)
    names = {v: k[1] for k, v in idmap.items()}
    pg["player_name"] = pg.player_id.map(names)
    report = qa(d, pg, tg)
    pg = pg.merge(report[["gameId", "assists_usable"]], on="gameId")
    pg.loc[~pg.assists_usable, "ast"] = np.nan  # unknown, not zero

    if logs is not None:
        pg = merge_logs(pg, logs)
        print("player-games w/ logs:", len(pg), "games:", pg.gameId.nunique(),
              "without pbp:", pg.gameId[~pg.has_pbp].nunique())
        print("stat disagreements:", int(pg.stat_disagrees.sum()),
              "lineup suspects:", int(pg.lineup_suspect.sum()),
              "games:", sorted(pg.gameId[pg.lineup_suspect].unique()))

    for name, t in (("events", d), ("stints", stints), ("player_game", pg),
                    ("team_game", tg), ("qa_report", report)):
        t.to_parquet(out / f"{name}.parquet", index=False)

    print("unresolved lineup ids:", len(bad_ids), bad_ids[:10])
    print("unresolved assists:", bad_ast)
    for c in ["bad_minutes", "bad_score"]:
        print(c, int(report[c].sum()), report.gameId[report[c]].tolist()[:10])
    for c in ["pts_counter_errors", "reb_counter_errors"]:
        print(c, int(report[c].sum()), "games:", int((report[c] > 0).sum()))
    print("games w/o assists:", report.gameId[~report.assists_usable].tolist())
    print("player-games:", len(pg), "dtypes ok; starters/game:", pg.starter.sum() / report.shape[0])
    print(pg[["minutes", "pts", "reb", "ast", "usage"]].describe().round(2))
    print((tg[["pts", "poss", "fga", "ast", "oreb", "dreb"]].mean()).round(1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
