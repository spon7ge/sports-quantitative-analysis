"""Walk-forward backtest of Scoring on actual players and actual plays.

Each game is scored with only earlier games in the same season. Minutes and
play volume are the realized values, so the only predictions are play outcomes:
turnover, free-throw trip, shot zone, make or miss, and free throws.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.scoring.scoring import (
    POINTS,
    ZONE_SHOTS,
    Scoring,
    built_events_path,
    load_built_events,
    pbp_scoring_counts,
)

EVENT_COLUMNS = [
    "gameId",
    "player_id",
    "actionType",
    "subType",
    "shotArea",
    "team_id",
    "home_team_id",
    "away_team_id",
    "period",
    "clock",
    "ft_made",
    "pts",
]

SEASONS = ("2024-25", "2025-26", "2026-27")
BOX_COLUMNS = [
    "game_id",
    "game_date",
    "player_id",
    "min",
    "fgm",
    "fga",
    "fg3_m",
    "fg3_a",
    "ftm",
    "fta",
    "tov",
]
MIX = ["tov", "ft_trip", *ZONE_SHOTS]
MAKE_RATES = [f"{zone}_pct" for zone in ZONE_SHOTS] + ["ft_pct"]
RATE_COLUMNS = [*MIX, *MAKE_RATES, "trip3_rate", "and1_rate"]
SPECIAL = "Technical|Flagrant|Clear Path"
MINUTES_GROUPS = ("<15", "15-25", "25-32", "32+")
COVERAGE_LEVELS = (0.50, 0.80, 0.90)
PRED_NAMES = ("league", "std", "model_off", "model_on", "model_events")
COUNT_COLUMNS = [
    "tov",
    "ft_trip",
    "trip3",
    "and1",
    "fgm",
    *[column for zone in ZONE_SHOTS for column in (zone, f"{zone}_m")],
]


def minutes_group(minutes):
    if minutes < 15:
        return MINUTES_GROUPS[0]
    if minutes < 25:
        return MINUTES_GROUPS[1]
    if minutes < 32:
        return MINUTES_GROUPS[2]
    return MINUTES_GROUPS[3]


def play_count(row):
    return float(row["tov"] + row["ft_trip"] + sum(row[zone] for zone in ZONE_SHOTS))


def shooting_points(row):
    points = 0.0
    for zone in ZONE_SHOTS:
        points += POINTS[zone] * float(row[f"{zone}_m"])
    points += float(row.get("trip_ftm", 0.0)) + float(row.get("and1_m", 0.0))
    points += float(row.get("other_ftm", 0.0))
    return points


def expected_play_points(rates, shots=ZONE_SHOTS):
    trips = rates["ft_trip"] * (2.0 + rates.get("trip3_rate", 0.0)) * rates["ft_pct"]
    made_bonus = rates.get("and1_rate", 0.0) * rates["ft_pct"]
    shots_pts = 0.0
    for shot in shots:
        shots_pts += rates[shot] * rates[f"{shot}_pct"] * (POINTS[shot] + made_bonus)
    return float(trips + shots_pts)


def _logit(p):
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _expit(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


def apply_defense(rates, defense, mix, shots):
    """Same shift Scoring.draw_rates applies: zone logits, then mix scales."""
    out = dict(rates)
    defense = defense or {}
    for shot in shots:
        name = f"{shot}_pct"
        shift = float(defense.get(name, 0.0))
        if shift and 0.0 < out[name] < 1.0:
            out[name] = _expit(_logit(out[name]) + shift)
    tov_scale = float(defense.get("tov", 1.0))
    trip_scale = float(defense.get("ft_trip", 1.0))
    if tov_scale != 1.0 or trip_scale != 1.0:
        out["tov"] = out["tov"] * tov_scale
        out["ft_trip"] = out["ft_trip"] * trip_scale
        total = sum(max(out[name], 0.0) for name in mix)
        if total <= 0:
            raise ValueError("play mix is undefined after the defense scale")
        for name in mix:
            out[name] = max(out[name], 0.0) / total
    return out


def coverage_hit(actual, draws, level):
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(np.asarray(draws, dtype=float), [tail, 1.0 - tail])
    return bool(lo <= actual <= hi)


def classify_one_of_one(events):
    """Plain 1-of-1 free throws, flagged when the same player made a shot at that clock."""
    sub = events["subType"].fillna("")
    one = (
        events["actionType"].eq("Free Throw")
        & sub.str.contains("1 of 1")
        & ~sub.str.contains(SPECIAL, case=False)
    )
    rows = events.loc[one, ["gameId", "player_id", "period", "clock", "subType"]].copy()
    if rows.empty:
        rows["is_and_one"] = pd.Series(dtype=bool)
        return rows
    makes = events.loc[
        events["actionType"].eq("Made Shot"),
        ["gameId", "player_id", "period", "clock"],
    ]
    make_keys = set(
        zip(
            makes["gameId"].astype(str),
            pd.to_numeric(makes["player_id"], errors="coerce"),
            makes["period"],
            makes["clock"],
        )
    )
    keys = zip(
        rows["gameId"].astype(str),
        pd.to_numeric(rows["player_id"], errors="coerce"),
        rows["period"],
        rows["clock"],
    )
    rows["is_and_one"] = [key in make_keys for key in keys]
    return rows.reset_index(drop=True)


def special_free_throws(events):
    """Made technical, flagrant and clear-path free throws, per game."""
    sub = events["subType"].fillna("")
    ft = events["actionType"].eq("Free Throw")
    made = events["ft_made"].fillna(False) if "ft_made" in events.columns else events["pts"].gt(0)
    games = int(events["gameId"].nunique())
    out = {"games": games}
    total_pts = 0
    for name, token in (
        ("technical", "Technical"),
        ("flagrant", "Flagrant"),
        ("clear_path", "Clear Path"),
    ):
        mask = ft & sub.str.contains(token, case=False)
        pts = int(made.loc[mask].sum())
        out[f"{name}_fta"] = int(mask.sum())
        out[f"{name}_pts"] = pts
        out[f"{name}_pts_per_game"] = pts / games if games else np.nan
        total_pts += pts
    out["pts"] = total_pts
    out["pts_per_game"] = total_pts / games if games else np.nan
    return out


def walk_forward_std_rates(history, player_id, before, league):
    """Unshrunk season-to-date rates. Missing attempts keep the league rate."""
    league = pd.Series(league)
    rates = {name: float(league[name]) if name in league.index else np.nan for name in RATE_COLUMNS}
    if history.empty:
        return rates
    prior = history[
        (history["player_id"] == player_id)
        & (pd.to_datetime(history["game_date"]) < pd.Timestamp(before))
    ]
    if prior.empty:
        return rates
    totals = prior.sum(numeric_only=True)
    plays = float(totals["tov"] + totals["ft_trip"] + sum(totals[zone] for zone in ZONE_SHOTS))
    if plays > 0:
        for name in MIX:
            rates[name] = float(totals[name] / plays)
    for zone in ZONE_SHOTS:
        if totals[zone] > 0:
            rates[f"{zone}_pct"] = float(totals[f"{zone}_m"] / totals[zone])
    if totals.get("fta", 0) > 0:
        rates["ft_pct"] = float(totals["ftm"] / totals["fta"])
    if totals["ft_trip"] > 0:
        rates["trip3_rate"] = float(totals["trip3"] / totals["ft_trip"])
    if totals.get("fgm", 0) > 0:
        rates["and1_rate"] = float(totals["and1"] / totals["fgm"])
    return rates


def _fill_rates(row, league):
    out = {}
    for name in RATE_COLUMNS:
        value = row[name] if name in row and pd.notna(row[name]) else league[name]
        out[name] = float(value)
    return out


def _shooting_ft_counts(events):
    """Shooting free-throw makes, including and-ones and unlabeled trips."""
    sub = events["subType"].fillna("")
    ft = events["actionType"].eq("Free Throw")
    special = sub.str.contains(SPECIAL, case=False)
    actor = pd.to_numeric(events["player_id"], errors="coerce")
    rows = events.loc[ft & ~special & actor.gt(0)].copy()
    if rows.empty:
        return pd.DataFrame(columns=["game_id", "player_id", "shoot_fta", "shoot_ftm", "and1_m", "trip_ftm", "other_ftm"])
    rows["_player_id"] = actor.loc[rows.index].astype(int)
    made = rows["ft_made"].fillna(False).astype(int) if "ft_made" in rows.columns else rows["pts"].gt(0).astype(int)
    sub = rows["subType"].fillna("")
    flags = pd.DataFrame(
        {
            "shoot_fta": 1,
            "shoot_ftm": made,
            "and1_m": made * sub.str.contains("1 of 1").astype(int),
            "trip_ftm": made * sub.str.contains(r"[123] of [23]").astype(int),
            "other_ftm": made * ~sub.str.contains(r"1 of 1|[123] of [23]").astype(int),
        },
        index=rows.index,
    )
    counts = flags.groupby([rows["gameId"].astype(str), rows["_player_id"]]).sum()
    return counts.rename_axis(["game_id", "player_id"]).reset_index()


def _player_games(logs, events):
    counts = pbp_scoring_counts(events)
    fts = _shooting_ft_counts(events)
    box = logs.loc[logs["min"] > 0, ["game_id", "game_date", "player_id", "team_id", "min", "ftm", "fta"]].copy()
    box["game_id"] = box["game_id"].astype(str)
    box["player_id"] = pd.to_numeric(box["player_id"]).astype(int)
    box["game_date"] = pd.to_datetime(box["game_date"])
    frame = box.merge(counts, on=["game_id", "player_id"], how="left")
    frame = frame.merge(fts, on=["game_id", "player_id"], how="left")
    fill = COUNT_COLUMNS + ["shoot_fta", "shoot_ftm", "and1_m", "trip_ftm", "other_ftm"]
    frame[fill] = frame[fill].fillna(0)
    frame["plays"] = frame["tov"] + frame["ft_trip"] + frame[ZONE_SHOTS].sum(axis=1)
    frame["points"] = (
        2 * (frame["rim_m"] + frame["paint_m"] + frame["mid_m"])
        + 3 * (frame["corner3_m"] + frame["above_break3_m"])
        + frame["shoot_ftm"]
    )
    frame["minutes_group"] = frame["min"].map(minutes_group)
    return frame


def _history_from_games(player_games):
    history = player_games[
        ["game_id", "game_date", "player_id", "ftm", "fta", *COUNT_COLUMNS]
    ].copy()
    return history


def _weighted_rates(rows, rate_by_player, league):
    plays = rows["plays"].to_numpy(dtype=float)
    if plays.sum() <= 0:
        return {name: float(league[name]) for name in RATE_COLUMNS}
    acc = {name: 0.0 for name in MIX}
    makes = {zone: 0.0 for zone in ZONE_SHOTS}
    attempts = {zone: 0.0 for zone in ZONE_SHOTS}
    trip_w = trip3 = and1 = fgm = ft_w = fta = 0.0
    ppp = 0.0
    for player_id, n_plays, row in zip(rows["player_id"], plays, rows.itertuples(index=False)):
        rates = rate_by_player.get(int(player_id), {name: float(league[name]) for name in RATE_COLUMNS})
        ppp += n_plays * expected_play_points(rates)
        for name in MIX:
            acc[name] += n_plays * rates[name]
        for zone in ZONE_SHOTS:
            att = n_plays * rates[zone]
            attempts[zone] += att
            makes[zone] += att * rates[f"{zone}_pct"]
        trips = n_plays * rates["ft_trip"]
        trip_w += trips
        trip3 += trips * rates["trip3_rate"]
        fta_i = trips * (2.0 + rates["trip3_rate"]) + n_plays * sum(rates[z] * rates[f"{z}_pct"] * rates["and1_rate"] for z in ZONE_SHOTS)
        fta += fta_i
        ft_w += fta_i * rates["ft_pct"]
        fgm += n_plays * sum(rates[z] * rates[f"{z}_pct"] for z in ZONE_SHOTS)
        and1 += n_plays * sum(rates[z] * rates[f"{z}_pct"] * rates["and1_rate"] for z in ZONE_SHOTS)
    out = {name: acc[name] / plays.sum() for name in MIX}
    for zone in ZONE_SHOTS:
        out[f"{zone}_pct"] = makes[zone] / attempts[zone] if attempts[zone] else float(league[f"{zone}_pct"])
        out[zone] = attempts[zone] / plays.sum()
    out["ft_pct"] = ft_w / fta if fta else float(league["ft_pct"])
    out["trip3_rate"] = trip3 / trip_w if trip_w else float(league["trip3_rate"])
    out["and1_rate"] = and1 / fgm if fgm else float(league["and1_rate"])
    out["ppp"] = ppp / plays.sum()
    return out


def _actual_team(rows):
    plays = float(rows["plays"].sum())
    out = {
        "plays": plays,
        "tov": float(rows["tov"].sum() / plays) if plays else np.nan,
        "ft_trip": float(rows["ft_trip"].sum() / plays) if plays else np.nan,
        "points": float(rows["points"].sum()),
        "ppp": float(rows["points"].sum() / plays) if plays else np.nan,
        "tov_n": float(rows["tov"].sum()),
        "ft_trip_n": float(rows["ft_trip"].sum()),
        "fgm": float(rows["fgm"].sum()),
        "fta": float(rows["shoot_fta"].sum()),
        "ftm": float(rows["shoot_ftm"].sum()),
        "ft_pct": float(rows["shoot_ftm"].sum() / rows["shoot_fta"].sum()) if rows["shoot_fta"].sum() else np.nan,
    }
    for zone in ZONE_SHOTS:
        att = float(rows[zone].sum())
        made = float(rows[f"{zone}_m"].sum())
        out[zone] = att / plays if plays else np.nan
        out[f"{zone}_n"] = att
        out[f"{zone}_m"] = made
        out[f"{zone}_pct"] = made / att if att else np.nan
        out[f"{zone}_pct_given_actual"] = out[f"{zone}_pct"]
    return out


def _simulate_team(scoring, posterior, rng, defense, rows, n_sims):
    ids = [int(pid) for pid, plays in zip(rows["player_id"], rows["plays"]) if plays > 0]
    plays = {int(pid): int(n) for pid, n in zip(rows["player_id"], rows["plays"]) if n > 0}
    keys = ["points", "tov_n", "ft_trip_n", "fgm", "ftm", "fta"]
    draws = {key: np.zeros(n_sims) for key in keys}
    if not ids:
        return draws
    posterior = scoring.rate_posterior(ids, before=rows["game_date"].iloc[0])
    for sim in range(n_sims):
        drawn = scoring.draw_rates(posterior, rng, defense=defense)
        points = tov = trips = fgm = ftm = fta = 0
        for pid in ids:
            rates = drawn[pid]
            mix = np.array([max(rates[name], 0.0) for name in scoring.mix], dtype=float)
            mix = mix / mix.sum()
            counts = rng.multinomial(plays[pid], mix)
            tov += int(counts[0])
            n_trips = int(counts[1])
            trips += n_trips
            if n_trips:
                n_ft = 2 + rng.binomial(1, rates["trip3_rate"], size=n_trips)
                fta += int(n_ft.sum())
                made = rng.binomial(n_ft, rates["ft_pct"])
                ftm += int(made.sum())
                points += int(made.sum())
            for shot, n_shot in zip(scoring.shots, counts[2:]):
                n_shot = int(n_shot)
                if not n_shot:
                    continue
                made = int(rng.binomial(n_shot, rates[f"{shot}_pct"]))
                fgm += made
                points += POINTS[shot] * made
                if made:
                    and1 = int(rng.binomial(made, rates["and1_rate"]))
                    if and1:
                        fta += and1
                        ft = int(rng.binomial(and1, rates["ft_pct"]))
                        ftm += ft
                        points += ft
        draws["points"][sim] = points
        draws["tov_n"][sim] = tov
        draws["ft_trip_n"][sim] = trips
        draws["fgm"][sim] = fgm
        draws["ftm"][sim] = ftm
        draws["fta"][sim] = fta
    return draws


def _metric_table(team_rows, pred_name):
    records = []
    metrics = ["tov", "ft_trip", *ZONE_SHOTS, *[f"{z}_pct" for z in ZONE_SHOTS], "ft_pct", "ppp"]
    for metric in metrics:
        actual = team_rows[f"actual_{metric}"]
        pred = team_rows[f"{pred_name}_{metric}"]
        mask = actual.notna() & pred.notna()
        if metric.endswith("_pct"):
            weight_col = {
                "ft_pct": "actual_fta",
                **{f"{z}_pct": f"actual_{z}_n" for z in ZONE_SHOTS},
            }[metric]
            weights = team_rows.loc[mask, weight_col]
            mask = mask & (team_rows[weight_col] > 0)
            actual = team_rows.loc[mask, f"actual_{metric}"]
            pred = team_rows.loc[mask, f"{pred_name}_{metric}"]
            weights = team_rows.loc[mask, weight_col]
        else:
            actual = actual[mask]
            pred = pred[mask]
            weights = team_rows.loc[mask, "actual_plays"]
        if actual.empty:
            continue
        err = actual - pred
        records.append(
            {
                "metric": metric,
                "n": int(len(actual)),
                "mae": float(np.average(np.abs(err), weights=weights)),
                "bias": float(np.average(err, weights=weights)),
                "rmse": float(np.sqrt(np.average(err**2, weights=weights))),
            }
        )
    return records


def _bootstrap_mae_gain(team_rows, metric, better, worse, n_boot=400, seed=7):
    actual = team_rows[f"actual_{metric}"]
    a = team_rows[f"{better}_{metric}"]
    b = team_rows[f"{worse}_{metric}"]
    mask = actual.notna() & a.notna() & b.notna()
    if metric.endswith("_pct"):
        weight_col = "actual_fta" if metric == "ft_pct" else f"actual_{metric.replace('_pct', '')}_n"
        mask = mask & (team_rows[weight_col] > 0)
    gain = (b[mask] - actual[mask]).abs() - (a[mask] - actual[mask]).abs()
    if gain.empty:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(seed)
    values = gain.to_numpy(dtype=float)
    boots = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(boots, 0.025)),
        "hi": float(np.quantile(boots, 0.975)),
    }


def load_backtest_events(season):
    """Built events with the extra clock and free-throw columns the diagnostics need."""
    path = built_events_path(season)
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, columns=EVENT_COLUMNS)
    missing = [column for column in EVENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing {', '.join(missing)}")
    return frame


def run_season(season, n_sims=250, seed=11, coverage=True):
    logs = load_playerlogs()
    logs = logs[logs["season_year"].eq(season)].copy()
    events = load_backtest_events(season)
    scoring_events_feed = load_built_events(season)
    if events is None or scoring_events_feed is None:
        raise FileNotFoundError(f"no built events for {season}")
    scoring_off = Scoring(logs.loc[:, BOX_COLUMNS], pbp=scoring_events_feed, defense_events=False)
    scoring_events = Scoring(logs.loc[:, BOX_COLUMNS], pbp=scoring_events_feed, defense_events=True)
    games = _player_games(logs, events)
    history = _history_from_games(games)
    and_ones = classify_one_of_one(events)
    special = special_free_throws(events)
    unlabeled = events["actionType"].eq("Free Throw") & events["subType"].fillna("").eq("")

    teams = (
        logs.loc[logs["min"] > 0, ["game_id", "team_id"]]
        .assign(game_id=lambda d: d["game_id"].astype(str))
        .drop_duplicates()
    )
    opponents = teams.merge(teams, on="game_id")
    opponents = opponents[opponents["team_id_x"] != opponents["team_id_y"]]
    opp_map = {
        (row.game_id, int(row.team_id_x)): int(row.team_id_y)
        for row in opponents.itertuples(index=False)
    }

    rng = np.random.default_rng(seed)
    team_rows = []
    player_rows = []
    coverage_rows = []
    skipped_open = 0
    dates = sorted(games["game_date"].unique())
    for date in dates:
        league = scoring_off.league_rates(before=date)
        if not np.isfinite(league[MIX]).all():
            skipped_open += int(games.loc[games["game_date"].eq(date), "game_id"].nunique())
            continue
        model_rates = scoring_off.player_rates(before=date)
        day = games[games["game_date"].eq(date)]
        for (game_id, team_id), rows in day.groupby(["game_id", "team_id"]):
            rows = rows[rows["plays"] > 0]
            if rows.empty:
                continue
            opp = opp_map.get((str(game_id), int(team_id)))
            defense_on = scoring_off.defense(opp, before=date)
            defense_events = scoring_events.defense(opp, before=date)
            league_map = {int(pid): _fill_rates(league, league) for pid in rows["player_id"]}
            std_map = {
                int(pid): walk_forward_std_rates(history, int(pid), date, league)
                for pid in rows["player_id"]
            }
            off_map = {}
            on_map = {}
            events_map = {}
            for pid in rows["player_id"]:
                pid = int(pid)
                if pid in model_rates.index:
                    base = _fill_rates(model_rates.loc[pid], league)
                else:
                    base = _fill_rates(league, league)
                off_map[pid] = base
                on_map[pid] = apply_defense(base, defense_on, MIX, ZONE_SHOTS)
                events_map[pid] = apply_defense(base, defense_events, MIX, ZONE_SHOTS)
            actual = _actual_team(rows)
            record = {
                "season": season,
                "game_id": str(game_id),
                "game_date": pd.Timestamp(date),
                "team_id": int(team_id),
                "opp_id": opp,
            }
            for key, value in actual.items():
                record[f"actual_{key}"] = value
            for name, mapping in (
                ("league", league_map),
                ("std", std_map),
                ("model_off", off_map),
                ("model_on", on_map),
                ("model_events", events_map),
            ):
                pred = _weighted_rates(rows, mapping, league)
                for key, value in pred.items():
                    record[f"{name}_{key}"] = value
                # FG% given the actual shots, so mix error is not charged to make rates
                for zone in ZONE_SHOTS:
                    att = rows[zone].to_numpy(dtype=float)
                    if att.sum() <= 0:
                        record[f"{name}_{zone}_pct"] = np.nan
                        continue
                    pcts = np.array([mapping[int(pid)][f"{zone}_pct"] for pid in rows["player_id"]])
                    record[f"{name}_{zone}_pct"] = float(np.average(pcts, weights=att))
                fta = rows["shoot_fta"].to_numpy(dtype=float)
                if fta.sum() > 0:
                    pcts = np.array([mapping[int(pid)]["ft_pct"] for pid in rows["player_id"]])
                    record[f"{name}_ft_pct"] = float(np.average(pcts, weights=fta))
            team_rows.append(record)

            for row in rows.itertuples(index=False):
                pid = int(row.player_id)
                player_rec = {
                    "season": season,
                    "game_id": str(game_id),
                    "player_id": pid,
                    "min": float(row.min),
                    "minutes_group": row.minutes_group,
                    "plays": float(row.plays),
                    "actual_tov": float(row.tov / row.plays),
                    "actual_ft_trip": float(row.ft_trip / row.plays),
                    "actual_ppp": float(row.points / row.plays),
                    "actual_ft_pct": float(row.shoot_ftm / row.shoot_fta) if row.shoot_fta else np.nan,
                    "fta": float(row.shoot_fta),
                }
                for zone in ZONE_SHOTS:
                    player_rec[f"actual_{zone}"] = float(getattr(row, zone) / row.plays)
                    att = float(getattr(row, zone))
                    player_rec[f"{zone}_n"] = att
                    player_rec[f"actual_{zone}_pct"] = (
                        float(getattr(row, f"{zone}_m") / att) if att else np.nan
                    )
                for name, mapping in (
                    ("league", league_map),
                    ("std", std_map),
                    ("model_off", off_map),
                    ("model_on", on_map),
                    ("model_events", events_map),
                ):
                    rates = mapping[pid]
                    player_rec[f"{name}_tov"] = rates["tov"]
                    player_rec[f"{name}_ft_trip"] = rates["ft_trip"]
                    player_rec[f"{name}_ppp"] = expected_play_points(rates)
                    player_rec[f"{name}_ft_pct"] = rates["ft_pct"]
                    for zone in ZONE_SHOTS:
                        player_rec[f"{name}_{zone}"] = rates[zone]
                        player_rec[f"{name}_{zone}_pct"] = rates[f"{zone}_pct"]
                player_rows.append(player_rec)

            if coverage:
                for mode, model, defense in (
                    ("model_off", scoring_off, {}),
                    ("model_on", scoring_off, defense_on),
                    ("model_events", scoring_events, defense_events),
                ):
                    posterior = model.rate_posterior(list(off_map), before=date)
                    draws = _simulate_team(model, posterior, rng, defense, rows.assign(game_date=date), n_sims)
                    cov = {
                        "season": season,
                        "game_id": str(game_id),
                        "team_id": int(team_id),
                        "mode": mode,
                    }
                    actual_map = {
                        "points": actual["points"],
                        "tov_n": actual["tov_n"],
                        "ft_trip_n": actual["ft_trip_n"],
                        "fgm": actual["fgm"],
                        "ftm": actual["ftm"],
                    }
                    for key, value in actual_map.items():
                        for level in COVERAGE_LEVELS:
                            cov[f"{key}_{int(level*100)}"] = coverage_hit(value, draws[key], level)
                        cov[f"{key}_mean"] = float(draws[key].mean())
                    coverage_rows.append(cov)

    team = pd.DataFrame(team_rows)
    players = pd.DataFrame(player_rows)
    cov = pd.DataFrame(coverage_rows)
    summary = {
        "season": season,
        "games": int(logs["game_id"].nunique()),
        "team_games": int(len(team)),
        "date_min": str(pd.to_datetime(logs["game_date"]).min().date()),
        "date_max": str(pd.to_datetime(logs["game_date"]).max().date()),
        "and1": {
            "n": int(len(and_ones)),
            "real": int(and_ones["is_and_one"].sum()) if len(and_ones) else 0,
            "not_real": int((~and_ones["is_and_one"]).sum()) if len(and_ones) else 0,
            "not_real_share": float((~and_ones["is_and_one"]).mean()) if len(and_ones) else np.nan,
        },
        "special_ft": special,
        "unlabeled_ft": int(unlabeled.sum()),
        "skipped_opening_games": skipped_open,
        "metrics": {name: _metric_table(team, name) for name in PRED_NAMES},
    }
    return team, players, cov, summary


def _group_player_metrics(players, pred_name):
    rows = []
    for group, part in players.groupby("minutes_group"):
        for metric, weight in (
            ("tov", "plays"),
            ("ft_trip", "plays"),
            ("ppp", "plays"),
            ("ft_pct", "fta"),
            *[(f"{zone}_pct", f"{zone}_n") for zone in ZONE_SHOTS],
            *[(zone, "plays") for zone in ZONE_SHOTS],
        ):
            actual = part[f"actual_{metric}"]
            pred = part[f"{pred_name}_{metric}"]
            w = part[weight]
            mask = actual.notna() & pred.notna() & (w > 0)
            if not mask.any():
                continue
            err = actual[mask] - pred[mask]
            rows.append(
                {
                    "minutes_group": group,
                    "metric": metric,
                    "n": int(mask.sum()),
                    "mae": float(np.average(np.abs(err), weights=w[mask])),
                    "bias": float(np.average(err, weights=w[mask])),
                }
            )
    return rows


def summarize(team, players, cov, season_summaries):
    out = {"seasons": season_summaries, "pooled": {}, "coverage": {}, "minutes": {}, "gains": {}}
    for name in PRED_NAMES:
        out["pooled"][name] = _metric_table(team, name)
    if not cov.empty:
        for mode, part in cov.groupby("mode"):
            out["coverage"][mode] = {}
            for key in ("points", "tov_n", "ft_trip_n", "fgm", "ftm"):
                out["coverage"][mode][key] = {
                    str(int(level * 100)): float(part[f"{key}_{int(level*100)}"].mean())
                    for level in COVERAGE_LEVELS
                }
    for name in PRED_NAMES:
        out["minutes"][name] = _group_player_metrics(players, name)
    for metric in ("ppp", "tov", "ft_trip", "rim_pct", "paint_pct", "above_break3_pct", "ft_pct"):
        out["gains"][metric] = {
            "model_off_vs_league": _bootstrap_mae_gain(team, metric, "model_off", "league"),
            "model_off_vs_std": _bootstrap_mae_gain(team, metric, "model_off", "std"),
            "model_on_vs_off": _bootstrap_mae_gain(team, metric, "model_on", "model_off"),
            "model_events_vs_on": _bootstrap_mae_gain(team, metric, "model_events", "model_on"),
        }
    return out


def run_backtest(seasons=SEASONS, n_sims=250, out_dir=None, coverage=True):
    teams, players, covs, summaries = [], [], [], []
    for season in seasons:
        team, player, cov, summary = run_season(season, n_sims=n_sims, coverage=coverage)
        teams.append(team)
        players.append(player)
        covs.append(cov)
        summaries.append(summary)
        print(season, "team-games", summary["team_games"], "and1 not real", summary["and1"], flush=True)
    team = pd.concat(teams, ignore_index=True)
    player = pd.concat(players, ignore_index=True)
    cov = pd.concat(covs, ignore_index=True) if coverage else pd.DataFrame()
    report = summarize(team, player, cov, summaries)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        team.to_parquet(out / "team_games.parquet", index=False)
        player.to_parquet(out / "player_games.parquet", index=False)
        if coverage:
            cov.to_parquet(out / "coverage.parquet", index=False)
        (out / "summary.json").write_text(json.dumps(report, indent=2, default=str))
    return team, player, cov, report


if __name__ == "__main__":
    run_backtest(out_dir="/tmp/nba_scoring_backtest")
