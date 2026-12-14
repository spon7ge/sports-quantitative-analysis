"""Data loading, lineup stints and math for Rotations.py."""
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

from game_simulation_engine.data.loaders_helpers import SNAPSHOT_NAME

_STINT_COLUMNS = ["game_id", "team_id", "period", "lineup", "min", "plus_minus"]

OUT_BADGES = {"out", "ofs"}  # only these are removed from the model
HOME = [f"player_{i}" for i in range(1, 6)]
AWAY = [f"opp_player_{i}" for i in range(1, 6)]


def norm_name(name):
    """'Luka Dončić Jr.' -> 'luka doncic'"""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z ]", "", text.replace("-", " "))
    return " ".join(w for w in text.split() if w not in {"jr", "sr", "ii", "iii", "iv"})


# ---------- loading ----------
def load_logs(path):
    cols = ["game_id", "game_date", "team_id", "team_abbreviation", "player_id",
            "player_name", "min", "start_position", "team_plus_minus"]
    logs = pd.read_parquet(path, columns=cols)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    return logs.astype({"team_id": int, "player_id": int})


def _empty_stints():
    return pd.DataFrame(columns=_STINT_COLUMNS)


def build_stints(pbp, logs):
    """One row per game/team/period/five-man lineup: minutes and point differential.
    pbp: cleaned play-by-play, where player_1..5 are the five of the team on that row.
    Games that are in the gamelog before play-by-play is cleaned come back empty."""
    if pbp.empty:
        return _empty_stints()
    d = pbp.copy()
    t = d["clock"].str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    d["sec"] = t[0] * 60 + t[1]
    d = d.sort_values(["gameId", "period", "sec", "actionId"], ascending=[True, True, False, True])

    # running score -> points (home minus away) scored on each row
    score = d.groupby("gameId")[["scoreHome", "scoreAway"]].cummax().astype(float)
    margin = score["scoreHome"] - score["scoreAway"]
    d["pts"] = margin.groupby(d["gameId"]).diff().fillna(margin)

    teams = d[d["location"].isin(["h", "v"]) & d["teamId"].ne(0)]
    teams = teams.drop_duplicates(["gameId", "location"])
    if teams.empty:
        return _empty_stints()
    teams = teams.pivot(index="gameId", columns="location", values="teamId")

    d = d[d["player_1"].notna() & d["location"].isin(["h", "v"])].copy()
    if d.empty:
        return _empty_stints()
    # a row's lineup is on the floor until the next row; the first also covers the period start
    by_period = d.groupby(["gameId", "period"])
    d["dur"] = d["sec"] - by_period["sec"].shift(-1).fillna(0)
    first = by_period.cumcount() == 0
    length = np.where(d["period"] <= 4, 720, 300)
    d.loc[first, "dur"] += (length - d["sec"])[first]

    is_home = (d["location"] == "h").to_numpy()[:, None]
    own, opp = d[HOME].to_numpy(object), d[AWAY].to_numpy(object)
    ids = {(r.game_id, r.team_id, norm_name(r.player_name)): r.player_id
           for r in logs.itertuples()}
    frames = []
    for side, names, sign in [("h", np.where(is_home, own, opp), 1),
                              ("v", np.where(is_home, opp, own), -1)]:
        if side not in teams.columns:
            continue
        team_id = d["gameId"].map(teams[side])
        pos = np.flatnonzero(team_id.notna().to_numpy())
        if len(pos) == 0:
            continue
        side_d = d.iloc[pos]
        side_team = team_id.iloc[pos].astype(int)
        lineup = [tuple(sorted(ids.get((g, tm, norm_name(n)), 0) for n in five))
                  for g, tm, five in zip(side_d["gameId"], side_team, names[pos])]
        frames.append(pd.DataFrame({
            "game_id": side_d["gameId"].to_numpy(), "team_id": side_team.to_numpy(),
            "period": side_d["period"].to_numpy(), "lineup": lineup,
            "min": side_d["dur"].to_numpy() / 60,
            "plus_minus": sign * side_d["pts"].to_numpy()}))
    if not frames:
        return _empty_stints()
    keys = ["game_id", "team_id", "period", "lineup"]
    return pd.concat(frames).groupby(keys, as_index=False)[["min", "plus_minus"]].sum()


def player_stints(stints):
    """Explode lineups to one row per player (player_id 0 = name not matched)."""
    return stints.explode("lineup").rename(columns={"lineup": "player_id"})


# ---------- live data ----------
def fetch_roster(team_id, season):
    from nba_api.stats.endpoints import commonteamroster
    df = commonteamroster.CommonTeamRoster(team_id=team_id, season=season).get_data_frames()[0]
    return pd.DataFrame({"player_id": df["PLAYER_ID"], "name": df["PLAYER"]})


# ---------- your RotoWire snapshots ----------
def _news(side, fetched_at):
    injuries = {norm_name(p["name"]): p["badge"].lower() for p in side["may_not_play"]}
    out = {n for n, badge in injuries.items() if badge in OUT_BADGES}
    return {
        "starters": {norm_name(p["name"]) for p in side["lineup"]} - out,
        "out": out,
        "questionable": {n for n, badge in injuries.items() if badge in {"ques", "doubt"}},
        "confirmed": side["status"] == "confirmed",
        "fetched_at": fetched_at,
    }


def load_rotowire(path, team_abbr, date=None, first_confirmed=False):
    """News for one team from a snapshot file or a folder of them.
    Default: the newest snapshot (live). first_confirmed=True: the first confirmed one,
    which is pregame, so safe for backtests. date: 'YYYY-MM-DD' of the snapshots."""
    path = Path(path)
    # Same name rule as load_rotowire_starters, so a notes file in the folder
    # cannot sort ahead of the real timestamped snapshots.
    if path.is_file():
        files = [path]
    else:
        files = sorted(
            f for f in path.glob("rotowire_nba_*.parquet") if SNAPSHOT_NAME.match(f.name)
        )
    if date is not None:
        files = [f for f in files if str(date)[:10] in f.name]
    if not files:
        raise ValueError(f"No RotoWire snapshots in {path}")
    for f in (files if first_confirmed else files[-1:]):
        snap = pd.read_parquet(f).iloc[0]
        for game in snap["games"]:
            for side in (game["away"], game["home"]):
                if side["team"] != team_abbr or len(side["lineup"]) != 5:
                    continue
                if side["status"] == "confirmed" or not first_confirmed:
                    return _news(side, snap["fetched_at"])
    raise ValueError(f"{team_abbr}: no usable lineup in the snapshot(s)")


# ---------- analysis ----------
def rotation_profile(team_logs, n_games=15, min_minutes=8, blowout=20):
    """Rotation depth and each player's share of it, ignoring blowouts."""
    games = team_logs[["game_id", "game_date", "team_plus_minus"]].drop_duplicates("game_id")
    recent = games.sort_values("game_date", ascending=False).head(n_games)
    close = recent[recent["team_plus_minus"].abs() < blowout]
    if close.empty:
        close = recent
    if close.empty:
        return 10, pd.DataFrame(columns=["rot_rate", "recent_min"])
    g = team_logs[team_logs["game_id"].isin(close["game_id"])]
    played = g[g["min"] >= min_minutes]
    size = int(round(played.groupby("game_id").size().median())) if len(played) else 10
    profile = pd.DataFrame({
        "rot_rate": played.groupby("player_id").size() / len(close),
        "recent_min": g.groupby("player_id")["min"].mean(),
    }).fillna({"rot_rate": 0.0})
    return min(max(size, 8), 11), profile


def lineup_nudges(stints, weight=0.1, shrink=100, cap=1.5):
    """Minute bump per player: on-court net per 48 vs team, shrunk for small samples."""
    if stints.empty or stints["min"].sum() == 0:
        return {}
    team_net = stints["plus_minus"].sum() / stints["min"].sum() * 48
    totals = player_stints(stints).groupby("player_id")[["min", "plus_minus"]].sum()
    totals = totals[(totals["min"] > 0) & (totals.index != 0)]
    edge = totals["plus_minus"] / totals["min"] * 48 - team_net
    edge *= totals["min"] / (totals["min"] + shrink)
    return (weight * edge).clip(-cap, cap).to_dict()


_POSITION_GROUP = {
    "PG": "guard",
    "SG": "guard",
    "SF": "forward",
    "PF": "forward",
    "C": "center",
}


def position_group(positions):
    """PG and SG are guards, SF and PF are forwards, C is center."""
    return positions.map(_POSITION_GROUP)


def redistribute_vacated(minutes, group, out):
    """Give an out player's minutes to available teammates in his position group.

    The split follows those teammates' own minutes. A group with nobody left,
    or a player with no position, is left unchanged for the 240 scale.
    """
    adjusted = minutes.astype(float).copy()
    group = group.reindex(adjusted.index)
    is_out = out.reindex(adjusted.index).fillna(False).astype(bool)
    vacated = adjusted[is_out].groupby(group[is_out], dropna=True).sum()
    for name, pot in vacated.items():
        if pot <= 0:
            continue
        mask = ~is_out & group.eq(name)
        weights = adjusted[mask]
        if weights.sum() <= 0:
            continue
        adjusted.loc[mask] = weights + pot * weights / weights.sum()
    return adjusted


def scale_to_total(minutes, total=240.0, cap=42.0):
    """Make minutes sum to `total`. Spare minutes go mostly to players with room to grow
    (weight = minutes * headroom), so stars aren't pushed to the cap. Cuts are proportional."""
    minutes = minutes.clip(lower=0).astype(float)
    if (minutes > 0).sum() * cap < total:
        raise ValueError("Not enough available players to fill 240 minutes")
    if minutes.sum() >= total:
        result = minutes * total / minutes.sum()
    else:
        result = minutes.clip(upper=cap)
    while abs(total - result.sum()) > 1e-9 or (result > cap + 1e-9).any():
        result = result.clip(upper=cap)
        weight = result * (cap - result)
        if weight.sum() == 0:  # everyone with minutes is capped
            break
        result = result + (total - result.sum()) * weight / weight.sum()
    return result