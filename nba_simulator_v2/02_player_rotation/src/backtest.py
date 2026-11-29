"""Build reconstruction tables and run the chronological held-out comparison.

Evaluation setting: retrospective conditional. Starters and the participant
set of each held-out team-game come from its box score after the fact. No
historical available-but-unused labels exist, so participation (DNP)
calibration cannot be measured, and these results are not a pregame forecast.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REGULATION_PERIOD_CS, REGULATION_PERIODS, L3Config, load_config
from src.data import audit_sources, data_version, data_version_tag, load_box, load_pbp
from src.reconstruct import PLAYER_COLUMNS, build_spells, reconstruct_all
from src.simulate import Schedule, lineup_changes, rotation_support, schedule_spells
from src.templates import TemplateStore, previous_season

log = logging.getLogger(__name__)
LEVELS = (0.5, 0.8, 0.9)
PLAYER_GAME_COLUMNS = ["game_id", "team_id", "season", "game_date", "player_id", "seconds", "starter"]


# ---------------------------------------------------------------- build tables


def build_tables(config: L3Config) -> dict[str, Path]:
    events = load_pbp(config)
    box = load_box(config)
    audit = audit_sources(events, box, config)
    result = reconstruct_all(events, box, config)
    spells = build_spells(result.segments)
    spells["duration_s"] = spells["duration_cs"] / 100
    versions = data_version(config)
    manifest = {
        "model_version": config.model_version,
        "data_version": data_version_tag(versions),
        "sources": versions,
        "minute_tolerance_seconds": config.minute_tolerance_seconds,
    }
    tables = config.tables
    tables.mkdir(parents=True, exist_ok=True)
    paths = {
        "segments": tables / "fact_lineup_segments.parquet",
        "spells": tables / "fact_player_spells.parquet",
        "quality": tables / "team_game_quality.parquet",
        "reconciliation": tables / "player_minute_reconciliation.parquet",
        "player_games": tables / "player_games.parquet",
    }
    result.segments.to_parquet(paths["segments"], index=False)
    spells.to_parquet(paths["spells"], index=False)
    result.quality.to_parquet(paths["quality"], index=False)
    result.reconciliation.to_parquet(paths["reconciliation"], index=False)
    box.to_parquet(paths["player_games"], index=False)
    (tables / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (tables / "source_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    return paths


def load_store(config: L3Config | None = None) -> TemplateStore:
    config = config or load_config()
    tables = config.tables
    if not (tables / "fact_lineup_segments.parquet").exists():
        raise FileNotFoundError(f"run `python -m src build` first; no tables in {tables}")
    segments = pd.read_parquet(tables / "fact_lineup_segments.parquet")
    quality = pd.read_parquet(tables / "team_game_quality.parquet")
    player_games = pd.read_parquet(tables / "player_games.parquet", columns=PLAYER_GAME_COLUMNS)
    manifest = json.loads((tables / "manifest.json").read_text())
    return TemplateStore(segments, quality, player_games, config, data_version=manifest["data_version"])


# ---------------------------------------------------------------- helpers


def interval_bounds(values: np.ndarray, level: float) -> tuple[float, float]:
    """Central interval whose endpoints are support points of the empirical distribution."""
    tail = (1 - level) / 2
    return float(np.quantile(values, tail, method="lower")), float(np.quantile(values, 1 - tail, method="higher"))


def phase_occupancy(segments, phase_cs: int) -> dict[int, np.ndarray]:
    """Fraction of each fixed regulation phase each player spends on court."""
    per_period = REGULATION_PERIOD_CS // phase_cs
    n_phases = REGULATION_PERIODS * per_period
    occupancy: dict[int, np.ndarray] = {}
    for period, start, end, lineup in segments:
        if period > REGULATION_PERIODS:
            continue
        first, last = start // phase_cs, (end - 1) // phase_cs
        for phase in range(first, last + 1):
            overlap = min(end, (phase + 1) * phase_cs) - max(start, phase * phase_cs)
            if overlap <= 0:
                continue
            index = (period - 1) * per_period + phase
            for player in lineup:
                occupancy.setdefault(player, np.zeros(n_phases))[index] += overlap / phase_cs
    return occupancy


def _window_rows(player_games: pd.DataFrame, team_id: int, season: str, cutoff: pd.Timestamp, n_games: int) -> pd.DataFrame:
    history = player_games[player_games["team_id"].eq(team_id) & player_games["season"].eq(season) & player_games["game_date"].lt(cutoff)]
    games = history.drop_duplicates("game_id").sort_values(["game_date", "game_id"])["game_id"].tail(n_games)
    return history[history["game_id"].isin(set(games))]


def mean_benchmark(player_games, team_id, season, cutoff, players, starters, config: L3Config) -> dict[int, float]:
    """Point benchmark: recent mean minutes per appearance, with a declared sparse fallback.

    Players with fewer than ``mean_benchmark_min_appearances`` appearances in
    the window get the window's mean for their target starter/bench status;
    with no window rows, the previous season's window; then config constants.
    """
    window = _window_rows(player_games, team_id, season, cutoff, config.mean_benchmark_window_games)
    if window.empty:
        window = _window_rows(player_games, team_id, previous_season(season), cutoff, config.mean_benchmark_window_games)
    played = window[window["seconds"].gt(0)]
    per_player = played.groupby("player_id")["seconds"].agg(["mean", "size"])
    status_mean = {
        True: played.loc[played["starter"], "seconds"].mean() / 60 if played["starter"].any() else config.fallback_starter_minutes,
        False: played.loc[~played["starter"], "seconds"].mean() / 60 if (~played["starter"]).any() else config.fallback_bench_minutes,
    }
    prediction = {}
    for player in players:
        if player in per_player.index and per_player.loc[player, "size"] >= config.mean_benchmark_min_appearances:
            prediction[player] = float(per_player.loc[player, "mean"] / 60)
        else:
            prediction[player] = float(status_mean[player in starters])
    return prediction


# ---------------------------------------------------------------- evaluation


def _window_of(season: str, config: L3Config) -> str | None:
    if season in config.validation_seasons:
        return "validation"
    if season in config.test_seasons:
        return "test"
    return None


def _history_bucket(n: int) -> str:
    if n == 0:
        return "0 (previous season)"
    if n < 5:
        return "1-4"
    if n < 10:
        return "5-9"
    if n < 20:
        return "10-19"
    return "20"


def evaluate(config: L3Config, store: TemplateStore | None = None) -> dict[str, pd.DataFrame]:
    store = store or load_store(config)
    tables = config.tables
    quality = pd.read_parquet(tables / "team_game_quality.parquet")
    segments = pd.read_parquet(tables / "fact_lineup_segments.parquet")
    player_games = store.player_games
    accepted = quality[quality["accepted"].astype(bool)]
    accepted_keys = set(zip(accepted["game_id"], accepted["team_id"], strict=True))
    overtime = dict(zip(zip(quality["game_id"], quality["team_id"], strict=True), quality["n_overtime_periods"], strict=True))
    seg_by_team_game = {key: rows for key, rows in segments[segments["team_game_accepted"]].groupby(["game_id", "team_id"], sort=False)}

    targets = player_games[player_games["season"].isin(config.validation_seasons + config.test_seasons)]
    player_rows, game_rows, occupancy_rows = [], [], []
    for (game_id, team_id), game in targets.groupby(["game_id", "team_id"], sort=False):
        season = str(game["season"].iloc[0])
        date = pd.Timestamp(game["game_date"].iloc[0])
        starters = set(game.loc[game["starter"], "player_id"].astype(int))
        participants = set(game.loc[game["seconds"].gt(0), "player_id"].astype(int))
        base = {"window": _window_of(season, config), "season": season, "game_id": game_id, "team_id": int(team_id), "game_date": date}
        if len(starters) != 5:
            game_rows.append({**base, "supported": False, "reason": "box_starters_not_five"})
            continue
        available = sorted(participants | starters)
        n_ot = overtime.get((game_id, team_id))
        if n_ot is None or pd.isna(n_ot):
            n_ot = max(round((game["seconds"].sum() / 5 - 2880) / 300), 0)
        n_ot = int(n_ot)
        support = rotation_support(int(team_id), date, season, available, sorted(starters), n_ot, store=store)
        observed = dict(zip(game["player_id"].astype(int), game["seconds"] / 60, strict=True))
        benchmark = mean_benchmark(player_games, int(team_id), season, date, available, starters, config)
        target_key = (game_id, team_id)
        target_accepted = target_key in accepted_keys
        target_segments = _segment_tuples(seg_by_team_game[target_key]) if target_accepted else None
        game_row = {
            **base,
            "supported": support.status == "supported",
            "reason": support.unsupported_reason or "",
            "mode": support.mode or "",
            "previous_season_fallback": support.previous_season_fallback,
            "n_current_season_templates": support.n_current_season_templates,
            "history_bucket": _history_bucket(support.n_current_season_templates),
            "n_schedules": len(support.schedules),
            "draw_trusted": support.draw_trusted,
            "n_overtime_periods": n_ot,
            "target_accepted": target_accepted,
            "n_available": len(available),
        }
        schedules = support.schedules
        recent = max(schedules, key=lambda s: (s.donor.game_date, s.donor.game_id)) if schedules else None
        if schedules:
            game_row.update(_descriptives(schedules, target_segments, available))
        game_rows.append(game_row)

        full = _minutes_matrix(schedules, available, None)
        regulation = _minutes_matrix(schedules, available, REGULATION_PERIODS)
        observed_regulation = _seconds(target_segments, REGULATION_PERIODS) if target_segments else None
        observed_total_recon = _seconds(target_segments, None) if target_segments else None
        for index, player in enumerate(available):
            row = {
                **base,
                "player_id": player,
                "starter": player in starters,
                "supported": bool(schedules),
                "mode": support.mode or "",
                "draw_trusted": support.draw_trusted,
                "history_bucket": game_row["history_bucket"],
                "overtime_game": n_ot > 0,
                "observed_minutes": observed.get(player, 0.0),
                "mean_benchmark": benchmark[player],
            }
            if schedules:
                values = full[:, index]
                row.update(
                    {
                        "template_mean": float(values.mean()),
                        "template_median": float(np.median(values)),
                        "p_zero": float((values == 0).mean()),
                        "recent_schedule": recent.player_seconds().get(player, 0.0) / 60,
                    }
                )
                for level in LEVELS:
                    low, high = interval_bounds(values, level)
                    row[f"lo{int(level * 100)}"], row[f"hi{int(level * 100)}"] = low, high
                if observed_regulation is not None:
                    row["observed_regulation_minutes"] = observed_regulation.get(player, 0.0)
                    row["template_regulation_mean"] = float(regulation[:, index].mean())
                    row["recent_regulation"] = recent.player_seconds_regulation().get(player, 0.0) if hasattr(recent, "player_seconds_regulation") else _seconds(recent.segments, REGULATION_PERIODS).get(player, 0.0)
                    if n_ot:
                        row["observed_overtime_minutes"] = observed_total_recon.get(player, 0.0) - row["observed_regulation_minutes"]
                        row["template_overtime_mean"] = float((full[:, index] - regulation[:, index]).mean())
            player_rows.append(row)
        if schedules and target_segments is not None:
            occupancy_rows.extend(_occupancy_rows(schedules, recent, target_segments, available, base, starters, support.mode, config))
    return {
        "players": pd.DataFrame(player_rows),
        "games": pd.DataFrame(game_rows),
        "occupancy": pd.DataFrame(occupancy_rows),
    }


def _segment_tuples(rows: pd.DataFrame) -> list:
    return [
        (int(r.period), int(r.start_cs), int(r.end_cs), tuple(int(getattr(r, c)) for c in PLAYER_COLUMNS))
        for r in rows.sort_values(["period", "start_cs"]).itertuples(index=False)
    ]


def _seconds(segments, max_period: int | None) -> dict[int, float]:
    minutes: dict[int, float] = {}
    for period, start, end, lineup in segments:
        if max_period is not None and period > max_period:
            continue
        for player in lineup:
            minutes[player] = minutes.get(player, 0.0) + (end - start) / 6000
    return minutes


def _minutes_matrix(schedules: list[Schedule], players: list[int], max_period: int | None) -> np.ndarray:
    if not schedules:
        return np.zeros((0, len(players)))
    return np.array([[_seconds(s.segments, max_period).get(p, 0.0) for p in players] for s in schedules])


def _descriptives(schedules: list[Schedule], target_segments, available) -> dict:
    regulation = [[seg for seg in s.segments if seg[0] <= REGULATION_PERIODS] for s in schedules]
    out = {
        "pred_participants": float(np.mean([len(_seconds(segs, None)) for segs in regulation])),
        "pred_lineup_changes": float(np.mean([sum(not c["period_start"] for c in lineup_changes(segs)) for segs in regulation])),
        "pred_mean_spell_minutes": float(np.mean([np.mean([sp["duration_s"] for sp in schedule_spells(segs)]) / 60 for segs in regulation])),
        "pred_zero_minute_available": float(np.mean([len(set(available) - set(_seconds(segs, None))) for segs in regulation])),
    }
    if target_segments is not None:
        observed = [seg for seg in target_segments if seg[0] <= REGULATION_PERIODS]
        out.update(
            {
                "obs_participants": len(_seconds(observed, None)),
                "obs_lineup_changes": sum(not c["period_start"] for c in lineup_changes(observed)),
                "obs_mean_spell_minutes": float(np.mean([sp["duration_s"] for sp in schedule_spells(observed)]) / 60),
            }
        )
    return out


def _occupancy_rows(schedules, recent, target_segments, available, base, starters, mode, config) -> list[dict]:
    phase_cs = config.phase_seconds * 100
    predicted = [phase_occupancy(s.segments, phase_cs) for s in schedules]
    recent_occ = phase_occupancy(recent.segments, phase_cs)
    observed = phase_occupancy(target_segments, phase_cs)
    n_phases = REGULATION_PERIODS * (REGULATION_PERIOD_CS // phase_cs)
    zeros = np.zeros(n_phases)
    rows = []
    for player in available:
        mean_prob = np.mean([occ.get(player, zeros) for occ in predicted], axis=0)
        recent_prob = recent_occ.get(player, zeros)
        obs = observed.get(player, zeros)
        for phase in range(n_phases):
            rows.append(
                {
                    "window": base["window"],
                    "season": base["season"],
                    "game_id": base["game_id"],
                    "team_id": base["team_id"],
                    "player_id": player,
                    "starter": player in starters,
                    "mode": mode,
                    "phase": phase,
                    "template_prob": mean_prob[phase],
                    "recent_prob": recent_prob[phase],
                    "observed": obs[phase],
                }
            )
    return rows


# ---------------------------------------------------------------- metrics


def minute_metrics(players: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    supported = players[players["supported"]]
    rows = []
    for key, frame in supported.groupby(group, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group, key, strict=True))
        row["player_games"] = len(frame)
        row["team_games"] = frame[["game_id", "team_id"]].drop_duplicates().shape[0]
        for model in ("template_mean", "template_median", "recent_schedule", "mean_benchmark"):
            error = frame[model] - frame["observed_minutes"]
            row[f"mae_{model}"] = error.abs().mean()
            row[f"bias_{model}"] = error.mean()
        # A one-template draw is a point. Its interval is not a minutes distribution.
        trusted = frame[frame["draw_trusted"].astype(bool)] if "draw_trusted" in frame.columns else frame
        for level in LEVELS:
            tag = int(level * 100)
            if trusted.empty:
                row[f"coverage_{tag}"] = float("nan")
                row[f"width_{tag}"] = float("nan")
                continue
            inside = trusted["observed_minutes"].between(trusted[f"lo{tag}"] - 1e-9, trusted[f"hi{tag}"] + 1e-9)
            row[f"coverage_{tag}"] = inside.mean()
            row[f"width_{tag}"] = (trusted[f"hi{tag}"] - trusted[f"lo{tag}"]).mean()
        row["mean_p_zero_for_participants"] = frame.loc[frame["observed_minutes"].gt(0), "p_zero"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def support_table(games: pd.DataFrame) -> pd.DataFrame:
    table = games.groupby(["window", "season"]).agg(
        team_games=("game_id", "size"),
        supported=("supported", "mean"),
        exact=("mode", lambda m: (m == "exact").mean()),
        transfer=("mode", lambda m: (m == "transfer").mean()),
        pooled=("mode", lambda m: (m == "pooled").mean()),
        previous_season_fallback=("previous_season_fallback", "mean"),
        target_reconstruction_accepted=("target_accepted", "mean"),
    )
    reasons = games[~games["supported"]].groupby(["window", "season", "reason"]).size().unstack(fill_value=0)
    return table.join(reasons).reset_index()


def occupancy_metrics(occupancy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = occupancy.groupby(["window", "mode"]).apply(
        lambda f: pd.Series(
            {
                "player_phases": len(f),
                "mae_template": (f["template_prob"] - f["observed"]).abs().mean(),
                "mae_recent_schedule": (f["recent_prob"] - f["observed"]).abs().mean(),
                "brier_template": ((f["template_prob"] - f["observed"]) ** 2).mean(),
                "brier_recent_schedule": ((f["recent_prob"] - f["observed"]) ** 2).mean(),
            }
        ),
        include_groups=False,
    ).reset_index()
    bins = pd.cut(occupancy["template_prob"], np.linspace(0, 1, 11), include_lowest=True)
    calibration = occupancy.groupby([occupancy["window"], bins], observed=True).agg(
        player_phases=("observed", "size"), mean_predicted=("template_prob", "mean"), mean_observed=("observed", "mean")
    ).reset_index()
    return summary, calibration


def descriptive_metrics(games: pd.DataFrame) -> pd.DataFrame:
    frame = games[games["supported"] & games["target_accepted"]]
    columns = ["participants", "lineup_changes", "mean_spell_minutes"]
    rows = []
    for (window, mode), part in frame.groupby(["window", "mode"]):
        row = {"window": window, "mode": mode, "team_games": len(part)}
        for column in columns:
            row[f"pred_{column}"] = part[f"pred_{column}"].mean()
            row[f"obs_{column}"] = part[f"obs_{column}"].mean()
        row["pred_zero_minute_available"] = part["pred_zero_minute_available"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def regulation_overtime_metrics(players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    frame = players[players["supported"] & players.get("observed_regulation_minutes", pd.Series(dtype=float)).notna()]
    for window, part in frame.groupby("window"):
        rows.append(
            {
                "window": window,
                "scope": "regulation (accepted targets)",
                "player_games": len(part),
                "mae_template": (part["template_regulation_mean"] - part["observed_regulation_minutes"]).abs().mean(),
                "mae_recent_schedule": (part["recent_regulation"] - part["observed_regulation_minutes"]).abs().mean(),
                "bias_template": (part["template_regulation_mean"] - part["observed_regulation_minutes"]).mean(),
            }
        )
        ot = part[part["overtime_game"] & part["observed_overtime_minutes"].notna()]
        if len(ot):
            rows.append(
                {
                    "window": window,
                    "scope": "overtime extension (retrospective OT count)",
                    "player_games": len(ot),
                    "team_games": ot[["game_id", "team_id"]].drop_duplicates().shape[0],
                    "mae_template": (ot["template_overtime_mean"] - ot["observed_overtime_minutes"]).abs().mean(),
                    "bias_template": (ot["template_overtime_mean"] - ot["observed_overtime_minutes"]).mean(),
                    "mean_observed_overtime_minutes": ot["observed_overtime_minutes"].mean(),
                }
            )
    return pd.DataFrame(rows)


def date_block_bootstrap(players: pd.DataFrame, window: str, left: str, right: str, config: L3Config) -> dict[str, float]:
    """MAE(left) - MAE(right), resampling whole game dates to respect within-date correlation."""
    frame = players[players["supported"] & players["window"].eq(window)].copy()
    frame["diff"] = (frame[left] - frame["observed_minutes"]).abs() - (frame[right] - frame["observed_minutes"]).abs()
    by_date = frame.groupby("game_date")["diff"].agg(["sum", "size"])
    rng = np.random.default_rng(config.bootstrap_seed)
    draws = []
    for _ in range(config.bootstrap_replicates):
        sample = by_date.iloc[rng.integers(0, len(by_date), len(by_date))]
        draws.append(sample["sum"].sum() / sample["size"].sum())
    return {
        "window": window,
        "left": left,
        "right": right,
        "estimate": frame["diff"].mean(),
        "q05": float(np.quantile(draws, 0.05)),
        "q95": float(np.quantile(draws, 0.95)),
        "dates": len(by_date),
    }


def run_backtest(config: L3Config) -> Path:
    results = evaluate(config)
    reports = config.reports
    reports.mkdir(parents=True, exist_ok=True)
    artifacts = config.artifacts / "backtest"
    artifacts.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_parquet(artifacts / f"{name}.parquet", index=False)
    players, games, occupancy = results["players"], results["games"], results["occupancy"]
    outputs = {
        "backtest_support.csv": support_table(games),
        "backtest_minutes_by_window.csv": minute_metrics(players, ["window"]),
        "backtest_minutes_by_mode.csv": minute_metrics(players, ["window", "mode"]),
        "backtest_minutes_by_history.csv": minute_metrics(players, ["window", "history_bucket"]),
        "backtest_minutes_by_role.csv": minute_metrics(players, ["window", "starter"]),
        "backtest_minutes_by_season.csv": minute_metrics(players, ["window", "season"]),
        "backtest_minutes_by_team.csv": minute_metrics(players, ["window", "team_id"]),
        "backtest_minutes_by_overtime.csv": minute_metrics(players, ["window", "overtime_game"]),
        "backtest_regulation_overtime.csv": regulation_overtime_metrics(players),
        "backtest_descriptive.csv": descriptive_metrics(games),
    }
    occupancy_summary, calibration = occupancy_metrics(occupancy)
    outputs["backtest_occupancy.csv"] = occupancy_summary
    outputs["backtest_occupancy_calibration.csv"] = calibration
    unsupported = players[~players["supported"]].groupby("window").apply(
        lambda f: pd.Series({"player_games": len(f), "mae_mean_benchmark": (f["mean_benchmark"] - f["observed_minutes"]).abs().mean()}),
        include_groups=False,
    ).reset_index()
    all_rows = players.groupby("window").apply(
        lambda f: pd.Series({"player_games": len(f), "mae_mean_benchmark": (f["mean_benchmark"] - f["observed_minutes"]).abs().mean()}),
        include_groups=False,
    ).reset_index()
    outputs["backtest_mean_benchmark_all_and_unsupported.csv"] = pd.concat([all_rows.assign(subset="all"), unsupported.assign(subset="unsupported")])
    bootstrap = [
        date_block_bootstrap(players, window, "template_mean", right, config)
        for window in ("validation", "test")
        for right in ("mean_benchmark", "recent_schedule")
    ]
    outputs["backtest_bootstrap.csv"] = pd.DataFrame(bootstrap)
    for name, frame in outputs.items():
        frame.to_csv(reports / name, index=False, float_format="%.4f")
    return reports


def main_build(config: L3Config) -> None:
    logging.basicConfig(level=logging.INFO)
    paths = build_tables(config)
    for name, path in paths.items():
        print(f"{name}: {path}")
