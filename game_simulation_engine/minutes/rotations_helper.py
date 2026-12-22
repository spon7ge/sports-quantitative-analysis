"""Data loading, lineup stints and math for Rotations.py."""
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

from game_simulation_engine.data.loaders_helpers import SNAPSHOT_NAME, built_season_file

_STINT_COLUMNS = ["game_id", "team_id", "period", "lineup", "min", "plus_minus"]

OUT_BADGES = {"out", "ofs"}  # only these are removed from the model
HOME = [f"player_{i}" for i in range(1, 6)]
AWAY = [f"opp_player_{i}" for i in range(1, 6)]
BUILT_HOME = [f"home_{i}_id" for i in range(1, 6)]
BUILT_AWAY = [f"away_{i}_id" for i in range(1, 6)]


def norm_name(name):
    """'Luka Dončić Jr.' -> 'luka doncic'"""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z ]", "", text.replace("-", " "))
    return " ".join(w for w in text.split() if w not in {"jr", "sr", "ii", "iii", "iv"})


# ---------- stints ----------
def _empty_stints():
    return pd.DataFrame(columns=_STINT_COLUMNS)


def _remaining_seconds(clock: pd.Series) -> pd.Series:
    """Seconds left in the period. ``12:00`` and ``PT12M00.00S`` are the same."""
    text = clock.astype("string").str.strip()
    period_time = text.str.extract(r"PT(\d+)M([\d.]+)S")
    countdown = text.str.extract(r"^(\d+):(\d+(?:\.\d+)?)$")
    minutes = pd.to_numeric(period_time[0], errors="coerce").fillna(
        pd.to_numeric(countdown[0], errors="coerce")
    )
    seconds = pd.to_numeric(period_time[1], errors="coerce").fillna(
        pd.to_numeric(countdown[1], errors="coerce")
    )
    return minutes.fillna(0) * 60 + seconds


def build_stints(pbp, logs):
    """One row per game/team/period/five-man lineup: minutes and point differential.
    pbp: cleaned play-by-play, where player_1..5 are the five of the team on that row.
    Games that are in the gamelog before play-by-play is cleaned come back empty."""
    if pbp.empty:
        return _empty_stints()
    d = pbp.copy()
    d["sec"] = _remaining_seconds(d["clock"])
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


def stints_from_built(stints, team_games):
    """Rotation stints from built stints.parquet plus team points.

    The file already has each five, the period, and the seconds. The point
    margin is the change in the home lead from this stint to the next, and the
    last stint of a game closes on the final score in team_game.parquet.
    """
    required = [
        "gameId",
        "period",
        "home_team_id",
        "away_team_id",
        "start",
        "seconds",
        "start_margin_home",
        *BUILT_HOME,
        *BUILT_AWAY,
    ]
    missing = [column for column in required if column not in stints.columns]
    if missing:
        raise ValueError(f"stints missing {', '.join(missing)}")
    for column in ("gameId", "side", "pts"):
        if column not in team_games.columns:
            raise ValueError(f"team_game missing {column}")
    if stints.empty:
        return _empty_stints()

    ordered = stints.sort_values(
        ["gameId", "start", "stint_id"] if "stint_id" in stints.columns else ["gameId", "start"]
    ).reset_index(drop=True)
    home_pts = (
        team_games.loc[team_games["side"].eq("h"), ["gameId", "pts"]]
        .drop_duplicates("gameId")
        .set_index("gameId")["pts"]
    )
    away_pts = (
        team_games.loc[team_games["side"].eq("v"), ["gameId", "pts"]]
        .drop_duplicates("gameId")
        .set_index("gameId")["pts"]
    )
    final = (home_pts - away_pts).reindex(ordered["gameId"].unique())
    uncovered = final[final.isna()]
    if not uncovered.empty:
        sample = list(uncovered.index[:5])
        raise ValueError(f"team_game has no final score for {len(uncovered)} games, e.g. {sample}")
    next_margin = ordered.groupby("gameId", sort=False)["start_margin_home"].shift(-1)
    home_margin = next_margin.fillna(ordered["gameId"].map(final)) - ordered["start_margin_home"]

    frames = []
    for ids, team_col, sign in (
        (BUILT_HOME, "home_team_id", 1),
        (BUILT_AWAY, "away_team_id", -1),
    ):
        lineup = [
            tuple(sorted(int(player) for player in five))
            for five in ordered[ids].itertuples(index=False, name=None)
        ]
        frames.append(
            pd.DataFrame(
                {
                    "game_id": ordered["gameId"].astype(str).to_numpy(),
                    "team_id": ordered[team_col].to_numpy(),
                    "period": ordered["period"].to_numpy(),
                    "lineup": lineup,
                    "min": ordered["seconds"].to_numpy() / 60,
                    "plus_minus": sign * home_margin.to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_built_stints(season):
    """data/PlayByPlay/built/s27/stints.parquet for season '2026-27', or None if it is absent."""
    path = built_season_file(season, "stints.parquet")
    if not path.is_file():
        return None
    teams = built_season_file(season, "team_game.parquet")
    if not teams.is_file():
        raise ValueError(f"{teams} is missing; stint margins need team points")
    return stints_from_built(
        pd.read_parquet(path),
        pd.read_parquet(teams, columns=["gameId", "side", "pts"]),
    )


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


def load_rotowire_matchups(path, date):
    """(away, home) for every game in the newest RotoWire snapshot from `date`.
    Games whose teams aren't posted yet are skipped."""
    files = sorted(
        f
        for f in Path(path).glob(f"rotowire_nba_{str(date)[:10]}_*.parquet")
        if SNAPSHOT_NAME.match(f.name)
    )
    if not files:
        raise ValueError(f"No RotoWire snapshots in {path} for {str(date)[:10]}")
    snap = pd.read_parquet(files[-1]).iloc[0]
    return [
        (game["away"]["team"], game["home"]["team"])
        for game in snap["games"]
        if game["away"]["team"] and game["home"]["team"]
    ]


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


def minutes_cap(
    minutes,
    window=20,
    percentile=95,
    cushion_at_min_games=5.0,
    cushion_at_window=1.0,
    min_games=5,
):
    """Recent-minutes ceiling: window percentile plus a sample-size cushion.

    ``minutes`` is that player's games in date order. Only the last ``window``
    values are used. Fewer than ``min_games`` games returns None (no cap).
    The cushion is ``cushion_at_min_games`` at ``min_games`` and
    ``cushion_at_window`` at ``window``, linear in between.
    """
    if window < 1 or min_games < 1:
        raise ValueError("window and min_games must be positive")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    values = pd.to_numeric(pd.Series(minutes), errors="coerce").dropna()
    recent = values.iloc[-window:]
    n = len(recent)
    if n < min_games:
        return None
    peak = float(np.percentile(recent.to_numpy(dtype=float), percentile))
    if window == min_games or n >= window:
        cushion = float(cushion_at_window if n >= window else cushion_at_min_games)
    else:
        share = (n - min_games) / (window - min_games)
        cushion = float(
            cushion_at_min_games
            + share * (cushion_at_window - cushion_at_min_games)
        )
    return peak + cushion


def player_minutes_caps(
    logs,
    window=20,
    percentile=95,
    cushion_at_min_games=5.0,
    cushion_at_window=1.0,
    min_games=5,
):
    """Cap for each player_id from games he actually played (minutes > 0)."""
    minutes = pd.to_numeric(logs["min"], errors="coerce").fillna(0)
    played = logs.loc[minutes > 0].copy()
    if played.empty:
        return pd.Series(dtype=float)
    played["game_date"] = pd.to_datetime(played["game_date"])
    played = played.sort_values(["player_id", "game_date"])
    caps = {}
    settings = dict(
        window=window,
        percentile=percentile,
        cushion_at_min_games=cushion_at_min_games,
        cushion_at_window=cushion_at_window,
        min_games=min_games,
    )
    for player_id, group in played.groupby("player_id", sort=False):
        cap = minutes_cap(group["min"], **settings)
        if cap is not None:
            caps[player_id] = cap
    return pd.Series(caps, dtype=float)


def _caps_on(index, caps):
    """Per-player ceilings aligned to `index`. Missing values stay uncapped (NaN)."""
    if caps is None:
        return pd.Series(np.nan, index=index, dtype=float)
    return pd.to_numeric(pd.Series(caps), errors="coerce").reindex(index)


def _headroom(minutes, ceiling):
    room = ceiling - minutes
    return room.where(ceiling.notna(), np.inf).clip(lower=0)


def _give_minutes(adjusted, mask, pot, caps):
    """Add up to `pot` minutes on `mask`, without crossing `caps`. Returns leftover."""
    leftover = float(pot)
    eligible = mask.fillna(False).astype(bool)
    ceiling = _caps_on(adjusted.index, caps)
    while leftover > 1e-9 and eligible.any():
        room = _headroom(adjusted, ceiling)
        open_spots = eligible & room.gt(1e-12)
        if not open_spots.any():
            break
        weights = adjusted[open_spots].clip(lower=0)
        if weights.sum() <= 0:
            share = pd.Series(leftover / open_spots.sum(), index=adjusted.index)
        else:
            share = leftover * weights / weights.sum()
            share = share.reindex(adjusted.index).fillna(0.0)
        given = np.minimum(share, room.where(open_spots, 0.0))
        given = given.where(open_spots, 0.0)
        moved = float(given.sum())
        if moved <= 1e-12:
            break
        adjusted.loc[open_spots] = adjusted.loc[open_spots] + given.loc[open_spots]
        leftover -= moved
        eligible = eligible & _headroom(adjusted, ceiling).gt(1e-12)
    return leftover


def redistribute_vacated(minutes, group, out, caps=None):
    """Give an out player's minutes to available teammates in his position group.

    The split follows those teammates' own minutes. With ``caps``, nobody is
    pushed past his ceiling; leftover minutes go to the rest of the available
    players, still respecting caps. A group with nobody left, or a player with
    no position, is left unchanged for the 240 scale when there is no overflow
    path.
    """
    adjusted = minutes.astype(float).copy()
    group = group.reindex(adjusted.index)
    is_out = out.reindex(adjusted.index).fillna(False).astype(bool)
    vacated = adjusted[is_out].groupby(group[is_out], dropna=True).sum()
    overflow = 0.0
    for name, pot in vacated.items():
        if pot <= 0:
            continue
        mask = ~is_out & group.eq(name)
        if caps is None:
            weights = adjusted[mask]
            if weights.sum() <= 0:
                continue
            adjusted.loc[mask] = weights + pot * weights / weights.sum()
            continue
        if not mask.any() or adjusted[mask].sum() <= 0:
            overflow += float(pot)
            continue
        overflow += _give_minutes(adjusted, mask, pot, caps)
    if caps is not None and overflow > 1e-9:
        _give_minutes(adjusted, ~is_out, overflow, caps)
    return adjusted


def scale_to_total(minutes, total=240.0, cap=42.0, caps=None):
    """Make minutes sum to `total`. Spare minutes go mostly to players with room
    to grow (weight = minutes * headroom), so stars aren't pushed to the cap.
    Cuts are proportional.

    ``cap`` is the default ceiling. ``caps`` overrides it player by player; a
    missing value keeps the default. A capped player is never scaled above his
    ceiling; leftover minutes go to players who still have room.
    """
    minutes = minutes.clip(lower=0).astype(float)
    ceiling = pd.Series(float(cap), index=minutes.index)
    player_caps = _caps_on(minutes.index, caps)
    ceiling = player_caps.fillna(ceiling)
    if float(ceiling[minutes > 0].sum()) < total - 1e-9:
        raise ValueError("Not enough available players to fill 240 minutes")
    if minutes.sum() >= total:
        result = minutes * total / minutes.sum()
    else:
        result = minutes.clip(upper=ceiling)
    while abs(total - result.sum()) > 1e-9 or (result > ceiling + 1e-9).any():
        result = result.clip(upper=ceiling)
        weight = result * (ceiling - result).clip(lower=0)
        if weight.sum() == 0:  # everyone with minutes is capped
            break
        result = result + (total - result.sum()) * weight / weight.sum()
    return result