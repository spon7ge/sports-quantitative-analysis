"""Chronological component backtest of the donor budget and the lineup allocation.

This conditions on historical L1 possessions and reconstructed L3 lineups.
It is not a four-layer forecast. Pregame pace and simulated rotations are scored
separately, and only when those calls are available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.allocation import propensity_weights
from src.config import PERIOD_SECONDS, L4Config, load_config
from src.data import load_l2_priors, load_team_history
from src.exposure import ScheduleError, align_segments
from src.team_budgets import stochastic_round

COUNT_RATES = ("fga", "fta", "oreb", "dreb", "tov", "stl", "blk")


def run_component_backtest(config: L4Config | None = None) -> dict[str, pd.DataFrame]:
    config = config or load_config()
    config.reports.mkdir(parents=True, exist_ok=True)
    history = load_team_history(config)
    reliable = history[history["reliable"]].copy()
    reliable["u_fga"] = reliable["official_fga"] / reliable["offensive_possessions"]
    reliable["u_fta"] = reliable["official_fta"] / reliable["offensive_possessions"]
    priors = load_l2_priors(config)
    player_games = pd.read_parquet(config.player_games)
    rates = _pregame_rates(player_games, priors)
    segments = pd.read_parquet(
        config.lineup_table,
        columns=["game_id", "team_id", "period", "start_s", "end_s", "p1", "p2", "p3", "p4", "p5", "team_game_accepted", "game_date"],
    )
    segments = segments[segments["team_game_accepted"]].copy()
    segments["game_id"] = segments["game_id"].astype(str)

    windows = {
        "validation": set(config.validation_seasons),
        "test": set(config.test_seasons),
    }
    team_rows = []
    player_rows = []
    coverage_rows = []
    rng = np.random.default_rng(config.bootstrap_seed)
    indexed = _index_history(reliable)
    accepted_games = set(segments["game_id"])
    segment_groups = {game_id: frame for game_id, frame in segments.groupby("game_id", sort=False)}
    rate_lookup = rates.set_index(["player_id", "season_year", "game_id"])
    actual_by_game = {
        game_id: frame for game_id, frame in player_games.groupby(player_games["game_id"].astype(str), sort=False)
    }

    eligible_ids = []
    for game_id, game in reliable.groupby("game_id", sort=False):
        season = str(game["season"].iloc[0])
        if season not in windows["validation"] and season not in windows["test"]:
            continue
        if game["team_id"].nunique() != 2 or str(game_id) not in accepted_games:
            continue
        both_accepted = set(segment_groups[str(game_id)]["team_id"].astype(int)) >= set(game["team_id"].astype(int))
        if both_accepted:
            eligible_ids.append(str(game_id))
    coverage_ids = _coverage_sample(eligible_ids, reliable, windows, config.player_coverage_games)

    for game_id, game in reliable.groupby("game_id", sort=False):
        season = str(game["season"].iloc[0])
        window = "validation" if season in windows["validation"] else "test" if season in windows["test"] else None
        if window is None or len(game) != 2:
            continue
        game_id = str(game_id)
        game_date = pd.Timestamp(game["game_date"].iloc[0])
        overtime = bool(game["went_overtime"].iloc[0])
        player_actual = actual_by_game.get(game_id, player_games.iloc[0:0])
        for row in game.itertuples(index=False):
            pool, fallback = _donor_pool(indexed, int(row.team_id), season, game_date, game_id, config.donor_window_games)
            if pool.empty:
                continue
            reference = _uncapped_prior(indexed, int(row.team_id), season, game_date)
            draws = _budget_draws(pool, float(row.offensive_possessions), config.budget_draws, rng)
            team_rows.append(
                _team_record(row, window, fallback, pool, reference, draws, config.donor_window_games)
            )
        if game_id not in segment_groups:
            continue
        if set(segment_groups[game_id]["team_id"].astype(int)) < set(game["team_id"].astype(int)):
            continue
        try:
            aligned = _align_game(game, segment_groups[game_id], game_date)
        except (ScheduleError, ValueError):
            continue
        expectations = _expected_allocation(
            aligned, game, indexed, rate_lookup, priors.get(season), season, game_id, game_date, config
        )
        if expectations is None:
            continue
        merged = expectations.merge(
            player_actual[["player_id", "team_id", "fga", "fta", "fg3_a"]],
            on=["player_id", "team_id"],
            how="left",
        )
        for column in ("fga", "fta", "fg3_a"):
            merged[column] = merged[column].fillna(0.0)
        for kind, column in (("posterior", "expected_fga"), ("uniform", "uniform_fga"), ("season_to_date", "s2d_fga")):
            player_rows.append(_player_summary(merged, window, season, kind, column, "fga", overtime))
            if kind == "posterior":
                player_rows.append(_player_summary(merged, window, season, kind, "expected_fta", "fta", overtime))
                player_rows.append(_player_summary(merged, window, season, kind, "expected_fg3a", "fg3_a", overtime))
        if game_id in coverage_ids:
            coverage_rows.extend(
                _coverage_records(
                    aligned,
                    game,
                    indexed,
                    _baseline_map(player_ids_of(aligned), rate_lookup, priors.get(season), season, game_id),
                    season,
                    game_id,
                    game_date,
                    player_actual.set_index("player_id")["fga"].to_dict() if not player_actual.empty else {},
                    config,
                    rng,
                )
            )

    team = pd.DataFrame(team_rows)
    player = _aggregate_player_rows(player_rows)
    coverage = pd.DataFrame(coverage_rows)
    team_summary = _team_summary(team)
    fallback = (
        team.groupby(["window", "fallback"], as_index=False)
        .size()
        .rename(columns={"size": "team_games"})
        if not team.empty
        else pd.DataFrame()
    )
    team_summary.to_csv(config.reports / "team_metrics_by_season.csv", index=False)
    player.to_csv(config.reports / "player_metrics_by_season.csv", index=False)
    fallback.to_csv(config.reports / "fallback_frequency.csv", index=False)
    if not coverage.empty:
        coverage.to_csv(config.reports / "player_coverage.csv", index=False)
    (config.reports / "component_backtest.md").write_text(
        _report(config, team_summary, player, fallback, coverage, history)
    )
    return {"team": team_summary, "player": player, "fallback": fallback, "coverage": coverage}


def _pregame_rates(player_games: pd.DataFrame, priors: dict[str, dict]) -> pd.DataFrame:
    """Conjugate posterior means from games strictly before each player-game date.

    This is the L2 gamma-Poisson / beta mean. Same-date games are excluded together.
    Players with no prior minutes keep the published population rate.
    """
    columns = ["player_id", "season_year", "game_id", "game_date", "team_id", "minutes", "fga", "fg3_a", "fta", "oreb", "dreb", "tov", "stl", "blk"]
    frame = player_games.loc[player_games["fit_ok"].astype(bool), columns].copy()
    frame["game_id"] = frame["game_id"].astype(str)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    frame["season_year"] = frame["season_year"].astype(str)
    daily = (
        frame.groupby(["player_id", "season_year", "game_date"], as_index=False)[
            ["minutes", "fga", "fg3_a", "fta", "oreb", "dreb", "tov", "stl", "blk"]
        ]
        .sum()
        .sort_values(["player_id", "season_year", "game_date"])
    )
    grouped = daily.groupby(["player_id", "season_year"], sort=False)
    for column in ["minutes", "fga", "fg3_a", "fta", "oreb", "dreb", "tov", "stl", "blk"]:
        daily[f"{column}_prior"] = grouped[column].cumsum() - daily[column]
    frame = frame.merge(
        daily[["player_id", "season_year", "game_date"] + [f"{column}_prior" for column in ["minutes", "fga", "fg3_a", "fta", "oreb", "dreb", "tov", "stl", "blk"]]],
        on=["player_id", "season_year", "game_date"],
        how="left",
    )
    pieces = []
    for season, part in frame.groupby("season_year", sort=False):
        prior = priors.get(str(season))
        if prior is None:
            continue
        part = part.copy()
        for name in COUNT_RATES:
            alpha = float(prior["count_priors"][name]["alpha"])
            beta = float(prior["count_priors"][name]["beta"])
            part[f"{name}_rate"] = (alpha + part[f"{name}_prior"]) / (beta + part["minutes_prior"])
            part[f"{name}_s2d"] = np.where(part["minutes_prior"] > 0, part[f"{name}_prior"] / part["minutes_prior"], np.nan)
        share = prior["binomial_priors"]["three_share"]
        part["three_share"] = (float(share["a"]) + part["fg3_a_prior"]) / (float(share["a"]) + float(share["b"]) + part["fga_prior"])
        part["three_share_s2d"] = np.where(part["fga_prior"] > 0, part["fg3_a_prior"] / part["fga_prior"], np.nan)
        part["cold_start"] = part["minutes_prior"] <= 0
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def _index_history(reliable: pd.DataFrame) -> dict:
    by_team_season = {}
    for key, frame in reliable.groupby(["team_id", "season"], sort=False):
        by_team_season[key] = frame.sort_values(["game_date", "game_id"])
    by_team = {}
    for team_id, frame in reliable.groupby("team_id", sort=False):
        by_team[int(team_id)] = frame.sort_values(["game_date", "game_id"])
    league = reliable.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return {"team_season": by_team_season, "team": by_team, "league": league}


def _donor_pool(indexed, team_id, season, game_date, game_id, window):
    current = indexed["team_season"].get((team_id, season))
    if current is not None:
        pool = current[current["game_date"] < game_date].tail(window)
        if not pool.empty:
            return pool, "team_recent"
    earlier = indexed["team"].get(team_id)
    if earlier is not None:
        pool = earlier[earlier["game_date"] < game_date].tail(window)
        if not pool.empty:
            return pool, "previous_season"
    league = indexed["league"]
    cutoff = league["game_date"].searchsorted(game_date, side="left")
    pool = league.iloc[max(0, cutoff - window * 2) : cutoff]
    pool = pool[pool["game_id"] != game_id].tail(window)
    return pool, "league"


def _budget_draws(pool: pd.DataFrame, possessions: float, draws: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    choice = rng.integers(0, len(pool), size=draws)
    u_fga = pool["u_fga"].to_numpy(float)[choice]
    u_fta = pool["u_fta"].to_numpy(float)[choice]
    return {"fga": _round_array(u_fga * possessions, rng), "fta": _round_array(u_fta * possessions, rng)}


def _round_array(expected: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    floors = np.floor(expected)
    return (floors + (rng.random(expected.shape[0]) < (expected - floors))).astype(int)


def _uncapped_prior(indexed, team_id, season, game_date) -> pd.DataFrame:
    current = indexed["team_season"].get((team_id, season))
    if current is None:
        return current
    return current[current["game_date"] < game_date]


def _team_record(row, window, fallback, pool, reference, draws, window_size) -> dict:
    actual_fga = float(row.official_fga)
    actual_fta = float(row.official_fta)
    reference_pool = pool if reference is None or reference.empty else reference
    record = {
        "window": window,
        "season": str(row.season),
        "team_id": int(row.team_id),
        "game_id": str(row.game_id),
        "fallback": fallback,
        "short_history": fallback == "team_recent" and len(pool) < window_size,
        "n_donors": int(len(pool)),
        "possessions": float(row.offensive_possessions),
        "actual_fga": actual_fga,
        "actual_fta": actual_fta,
        "mean_fga": float(draws["fga"].mean()),
        "mean_fta": float(draws["fta"].mean()),
        "expanding_fga": float(reference_pool["u_fga"].mean() * row.offensive_possessions),
        "crps_fga": _crps(actual_fga, draws["fga"]),
        "crps_fta": _crps(actual_fta, draws["fta"]),
    }
    for label, low, high in (("50", 0.25, 0.75), ("80", 0.10, 0.90), ("90", 0.05, 0.95)):
        for stat, actual in (("fga", actual_fga), ("fta", actual_fta)):
            samples = draws[stat]
            lo = float(np.quantile(samples, low))
            hi = float(np.quantile(samples, high))
            record[f"cover_{label}_{stat}"] = float(lo <= actual <= hi)
            record[f"width_{label}_{stat}"] = hi - lo
    return record


def _crps(actual: float, samples: np.ndarray) -> float:
    samples = samples.astype(float)
    return float(np.mean(np.abs(samples - actual)) - 0.5 * np.mean(np.abs(samples[:, None] - samples[None, :])))


def _align_game(game: pd.DataFrame, segment_frame: pd.DataFrame, game_date) -> list[dict]:
    overtime = int(segment_frame["period"].max()) - 4
    overtime = max(overtime, 0)
    durations = [PERIOD_SECONDS] * 4 + [300.0] * overtime
    possessions = {int(row.team_id): float(row.offensive_possessions) for row in game.itertuples(index=False)}
    home = int(game["team_id"].iloc[0])
    away = int(game["team_id"].iloc[1])
    environment = {
        "home_team_id": home,
        "away_team_id": away,
        "possessions": possessions,
        "n_overtime_periods": overtime,
        "period_durations_s": durations,
        "interval_exposure": None,
    }
    rotations = {}
    for team_id, rows in segment_frame.groupby("team_id"):
        rotations[int(team_id)] = {
            "status": "supported",
            "n_overtime_periods": overtime,
            "segments": [
                {
                    "period": int(row.period),
                    "start_s": float(row.start_s),
                    "end_s": float(row.end_s),
                    "lineup": [int(row.p1), int(row.p2), int(row.p3), int(row.p4), int(row.p5)],
                }
                for row in rows.itertuples(index=False)
            ],
        }
    return align_segments(environment, rotations)


def player_ids_of(aligned) -> set[int]:
    return {int(player) for row in aligned for player in row["lineup"]}


def _population_baseline(player_id: int, prior: dict) -> dict:
    counts = prior["count_priors"]
    share = prior["binomial_priors"]["three_share"]
    return {
        "player_id": player_id,
        "fga_rate": float(counts["fga"]["alpha"]) / float(counts["fga"]["beta"]),
        "fta_rate": float(counts["fta"]["alpha"]) / float(counts["fta"]["beta"]),
        "three_share": float(share["mean"]),
        "fga_s2d": None,
        "fta_s2d": None,
        "three_share_s2d": None,
        "fallback": "population_prior",
    }


def _baseline_map(player_ids, rate_lookup, prior, season, game_id) -> dict:
    baselines = {}
    for player_id in player_ids:
        key = (int(player_id), season, game_id)
        if prior is None:
            baselines[int(player_id)] = None
            continue
        if key not in rate_lookup.index:
            baselines[int(player_id)] = _population_baseline(int(player_id), prior)
            continue
        row = rate_lookup.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        baselines[int(player_id)] = {
            "player_id": int(player_id),
            "fga_rate": float(row["fga_rate"]),
            "fta_rate": float(row["fta_rate"]),
            "three_share": float(row["three_share"]),
            "fga_s2d": None if pd.isna(row["fga_s2d"]) else float(row["fga_s2d"]),
            "fta_s2d": None if pd.isna(row["fta_s2d"]) else float(row["fta_s2d"]),
            "three_share_s2d": None if pd.isna(row["three_share_s2d"]) else float(row["three_share_s2d"]),
            "fallback": "population_prior" if bool(row["cold_start"]) else "player_history",
        }
    return baselines


def _expected_allocation(aligned, game, indexed, rate_lookup, prior, season, game_id, game_date, config):
    player_ids = player_ids_of(aligned)
    baselines = _baseline_map(player_ids, rate_lookup, prior, season, game_id)
    if any(value is None for value in baselines.values()):
        return None
    records = []
    for team_id in {int(row.team_id) for row in game.itertuples(index=False)}:
        row = game[game["team_id"] == team_id].iloc[0]
        pool, fallback = _donor_pool(indexed, team_id, season, game_date, game_id, config.donor_window_games)
        if pool.empty:
            return None
        expected_fga = float(pool["u_fga"].mean() * row["offensive_possessions"])
        expected_fta = float(pool["u_fta"].mean() * row["offensive_possessions"])
        team_segments = [segment for segment in aligned if segment["team_id"] == team_id]
        totals = {
            player: {
                "posterior_fga": 0.0,
                "uniform_fga": 0.0,
                "s2d_fga": 0.0,
                "posterior_fta": 0.0,
                "posterior_fg3a": 0.0,
            }
            for segment in team_segments
            for player in segment["lineup"]
        }
        for segment in team_segments:
            share = segment["exposure"] / float(row["offensive_possessions"])
            lineup = segment["lineup"]
            posterior, _ = propensity_weights(lineup, baselines, "fga_rate")
            uniform = np.full(len(lineup), 1.0 / len(lineup))
            s2d_baselines = {
                player: {**baselines[player], "fga_rate": baselines[player]["fga_s2d"] if baselines[player]["fga_s2d"] is not None else 0.0}
                for player in lineup
            }
            s2d, _ = propensity_weights(lineup, s2d_baselines, "fga_rate")
            fta_weights, _ = propensity_weights(lineup, baselines, "fta_rate")
            for index, player in enumerate(lineup):
                bucket = totals[player]
                bucket["posterior_fga"] += share * posterior[index] * expected_fga
                bucket["uniform_fga"] += share * uniform[index] * expected_fga
                bucket["s2d_fga"] += share * s2d[index] * expected_fga
                bucket["posterior_fta"] += share * fta_weights[index] * expected_fta
                bucket["posterior_fg3a"] += share * posterior[index] * expected_fga * baselines[player]["three_share"]
        for player, bucket in totals.items():
            records.append({"player_id": player, "team_id": team_id, "fallback": fallback, "cold_start": baselines[player]["fallback"] == "population_prior", **{
                "expected_fga": bucket["posterior_fga"],
                "uniform_fga": bucket["uniform_fga"],
                "s2d_fga": bucket["s2d_fga"],
                "expected_fta": bucket["posterior_fta"],
                "expected_fg3a": bucket["posterior_fg3a"],
            }})
    return pd.DataFrame(records)


def _player_summary(merged, window, season, kind, prediction, actual, overtime) -> dict:
    error = merged[prediction] - merged[actual]
    return {
        "window": window,
        "season": season,
        "allocation": kind,
        "stat": actual,
        "overtime": overtime,
        "n": int(len(merged)),
        "mae": float(error.abs().mean()),
        "bias": float(error.mean()),
        "sparse_n": int(merged["cold_start"].sum()) if "cold_start" in merged else 0,
        "sparse_mae": float(error[merged["cold_start"]].abs().mean()) if merged["cold_start"].any() else np.nan,
    }


def _aggregate_player_rows(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    grouped = frame.groupby(["window", "season", "allocation", "stat", "overtime"], as_index=False).apply(
        lambda part: pd.Series(
            {
                "n_player_games": int(part["n"].sum()),
                "mae": float(np.average(part["mae"], weights=part["n"])),
                "bias": float(np.average(part["bias"], weights=part["n"])),
                "sparse_player_games": int(part["sparse_n"].sum()),
                "sparse_mae": float(np.average(part["sparse_mae"].fillna(0), weights=part["sparse_n"].clip(lower=0)))
                if part["sparse_n"].sum()
                else np.nan,
            }
        ),
        include_groups=False,
    )
    return grouped.reset_index(drop=True)


def _coverage_sample(game_ids, reliable, windows, per_window: int) -> set[str]:
    chosen = set()
    seasons = reliable.groupby(reliable["game_id"].astype(str))["season"].first().astype(str)
    for name, members in windows.items():
        del name
        ids = [game_id for game_id in game_ids if seasons.get(game_id) in members]
        if not ids:
            continue
        step = max(len(ids) // per_window, 1)
        chosen.update(ids[::step][:per_window])
    return chosen


def _coverage_records(aligned, game, indexed, baselines, season, game_id, game_date, actual, config, rng) -> list[dict]:
    if not baselines or any(value is None for value in baselines.values()):
        return []
    window = "test" if season in config.test_seasons else "validation"
    by_player: dict[int, np.ndarray] = {}
    team_ids = {int(row.team_id) for row in game.itertuples(index=False)}
    draws = config.player_coverage_draws
    for team_id in team_ids:
        row = game[game["team_id"] == team_id].iloc[0]
        pool, _fallback = _donor_pool(indexed, team_id, season, game_date, game_id, config.donor_window_games)
        if pool.empty:
            return []
        team_segments = [segment for segment in aligned if segment["team_id"] == team_id]
        exposures = np.array([segment["exposure"] for segment in team_segments], dtype=float)
        probabilities = exposures / exposures.sum()
        prepared = []
        players = []
        for segment in team_segments:
            weight, _flag = propensity_weights(segment["lineup"], baselines, "fga_rate")
            prepared.append((segment["lineup"], weight))
            players.extend(segment["lineup"])
        unique = list(dict.fromkeys(players))
        matrix = np.zeros((draws, len(unique)), dtype=int)
        index = {player: position for position, player in enumerate(unique)}
        u = pool["u_fga"].to_numpy(float)
        for draw in range(draws):
            budget = stochastic_round(float(u[int(rng.integers(len(u)))] * float(row["offensive_possessions"])), rng)
            segment_counts = rng.multinomial(budget, probabilities)
            for count, (lineup, weight) in zip(segment_counts, prepared):
                if count == 0:
                    continue
                for player, player_count in zip(lineup, rng.multinomial(int(count), weight)):
                    matrix[draw, index[player]] += int(player_count)
        for player in unique:
            by_player[player] = matrix[:, index[player]]
    records = []
    values = []
    for player, samples in by_player.items():
        observed = float(actual.get(player, 0.0))
        record = {"window": window, "season": season, "player_id": player, "actual_fga": observed}
        for label, low, high in (("50", 0.25, 0.75), ("80", 0.10, 0.90), ("90", 0.05, 0.95)):
            lo = float(np.quantile(samples, low))
            hi = float(np.quantile(samples, high))
            record[f"cover_{label}"] = float(lo <= observed <= hi)
            record[f"width_{label}"] = hi - lo
        records.append(record)
        values.append(record)
    if not records:
        return []
    frame = pd.DataFrame(records)
    summary = {"window": window, "season": season, "n": int(len(frame))}
    for label in ("50", "80", "90"):
        summary[f"cover_{label}"] = float(frame[f"cover_{label}"].mean())
        summary[f"width_{label}"] = float(frame[f"width_{label}"].mean())
    return [summary]


def _team_summary(team: pd.DataFrame) -> pd.DataFrame:
    if team.empty:
        return team
    rows = []
    for keys, part in team.groupby(["window", "season", "fallback"], dropna=False):
        window, season, fallback = keys
        row = {
            "window": window,
            "season": season,
            "fallback": fallback,
            "n": int(len(part)),
            "mae_fga": float((part["mean_fga"] - part["actual_fga"]).abs().mean()),
            "bias_fga": float((part["mean_fga"] - part["actual_fga"]).mean()),
            "mae_fta": float((part["mean_fta"] - part["actual_fta"]).abs().mean()),
            "bias_fta": float((part["mean_fta"] - part["actual_fta"]).mean()),
            "mae_fga_expanding": float((part["expanding_fga"] - part["actual_fga"]).abs().mean()),
            "crps_fga": float(part["crps_fga"].mean()),
            "crps_fta": float(part["crps_fta"].mean()),
        }
        for label in ("50", "80", "90"):
            for stat in ("fga", "fta"):
                row[f"cover_{label}_{stat}"] = float(part[f"cover_{label}_{stat}"].mean())
                row[f"width_{label}_{stat}"] = float(part[f"width_{label}_{stat}"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _report(config, team, player, fallback, coverage, history) -> str:
    reliable = int(history["reliable"].sum())
    lines = [
        "# Layer 4 component backtest",
        "",
        "Conditional on historical L1 offensive possessions and accepted L3 lineups.",
        "Realized possessions and realized minutes are the exposure, not the forecast.",
        "The 2025-26 test window was not used to choose the donor window, the smoothing count, or the possession definition.",
        "2026-27 is partial and is not scored.",
        "",
        f"Reliable donor team-games available: {reliable}.",
        (
            f"Team intervals use {config.budget_draws} paired donor draws. "
            f"Player coverage uses {config.player_coverage_games} games per window "
            f"and {config.player_coverage_draws} draws."
        ),
        "Player point forecasts are the mean donor rate times possessions, allocated by segment exposure and L2 posterior means.",
        "Uniform and unpooled season-to-date allocations use that same team expectation.",
        "The expanding team rate uses every prior current-season donor when the recent window is full, otherwise the same games.",
        "Coverage is an empirical interval of this finite donor sample plus stochastic rounding. It is not a claim that the intervals are calibrated.",
        "Aggregate FTA draws do not preserve trip clustering. The FTA CRPS describes the team total only.",
        "",
        "## Team budgets",
        "",
        _table(team),
        "",
        "## Player allocation",
        "",
        _table(player),
        "",
        "## Fallback frequency",
        "",
        _table(fallback),
        "",
        "## Player FGA interval coverage",
        "",
        _table(coverage.groupby(["window", "season"], as_index=False).agg(
            games=("n", "size"),
            mean_n=("n", "mean"),
            cover_50=("cover_50", "mean"),
            cover_80=("cover_80", "mean"),
            cover_90=("cover_90", "mean"),
            width_50=("width_50", "mean"),
            width_80=("width_80", "mean"),
            width_90=("width_90", "mean"),
        ) if not coverage.empty else coverage),
        "",
        "Conditional accuracy given a historical miss, foul, or turnover is not accuracy at predicting that event.",
        "Potential assists were not scored. The source is missing.",
        "",
    ]
    return "\n".join(lines)


def _table(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "_no rows_"
    show = frame.copy()
    for column in show.columns:
        if pd.api.types.is_float_dtype(show[column]):
            show[column] = show[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    header = "| " + " | ".join(map(str, show.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in show.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in show.itertuples(index=False)]
    return "\n".join([header, rule, *body])
