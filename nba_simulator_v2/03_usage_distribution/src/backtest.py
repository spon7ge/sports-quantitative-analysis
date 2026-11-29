"""Out-of-sample backtest: fit before a cutoff date, simulate later real games.

Each test game is simulated twice. The oracle uses that game's actual possession
sequence and on-court lineups. The pregame path builds the possession list from
the game's regulation possession counts and the lineup clock, through
``possession_schedule``. The two CRPS numbers are the same usage model on those
two lists.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.config import STAT_INDEX, L3Config
from src.data import build_or_load_records, load_box
from src.fit import fit_params
from src.parse import DEF_COLS, OFF_COLS, Records
from src.simulate import simulate_game

log = logging.getLogger(__name__)

PRIMARY_STATS = ("pts", "reb", "ast", "fg3m", "tov", "ftm")
EVAL_STATS = (*PRIMARY_STATS, "stl", "blk")


def _load_pregame():
    """The layer packages are all named ``src`` and cannot import each other."""
    path = Path(__file__).resolve().parents[2] / "pregame" / "simulate.py"
    spec = importlib.util.spec_from_file_location("pregame_simulate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"missing pregame join: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PREGAME = _load_pregame()
possession_schedule = _PREGAME.possession_schedule
PERIOD_SECONDS = _PREGAME.PERIOD_SECONDS
REGULATION_PERIODS = _PREGAME.REGULATION_PERIODS


def crps_samples(samples: np.ndarray, outcome: float) -> float:
    """Continuous ranked probability score of an empirical distribution."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    spread = 2.0 * np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / (n * n)
    return float(np.mean(np.abs(x - outcome)) - 0.5 * spread)


def randomized_pit(samples: np.ndarray, outcome: float, rng: np.random.Generator) -> float:
    """PIT for a discrete outcome, uniform on [0, 1] under a correct model."""
    below = float(np.mean(samples < outcome))
    tie = float(np.mean(samples == outcome))
    return below + rng.random() * tie


def regulation_inputs(game: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Pace draw and two schedules from one game's parsed possessions.

    The pace draw is the regulation possession count on each side, including a
    zero-duration possession stamped on the period buzzer. The schedule is the
    five on the floor at each possession start, held until the next start and
    stretched to the period boundaries. The buzzer stamp is not inside the
    period, so it does not open a segment. Overtime is excluded: the join
    covers 48 minutes.
    """
    required = {"possession_id", "period", "offense_side", "start_elapsed", *OFF_COLS, *DEF_COLS}
    missing = required - set(game.columns)
    if missing:
        raise ValueError(f"possessions are missing {sorted(missing)}")
    regulation = game[game["period"].astype(int).le(REGULATION_PERIODS)]
    if regulation.empty:
        raise ValueError("game has no regulation possessions")
    counts = regulation["offense_side"].value_counts()
    pace = {"home": int(counts.get("home", 0)), "away": int(counts.get("away", 0))}
    if pace["home"] < 1 or pace["away"] < 1:
        raise ValueError("each side needs a regulation possession")
    return (
        pace,
        {"segments": _clock_segments(regulation, "home")},
        {"segments": _clock_segments(regulation, "away")},
    )


def _clock_segments(regulation: pd.DataFrame, side: str) -> list[dict]:
    segments = []
    ordered = regulation.sort_values(["start_elapsed", "possession_id"])
    for period in range(1, REGULATION_PERIODS + 1):
        origin = (period - 1) * PERIOD_SECONDS
        interior = []
        for row in ordered[ordered["period"].astype(int).eq(period)].itertuples(index=False):
            local = float(row.start_elapsed) - origin
            if local >= PERIOD_SECONDS:
                continue
            if local < 0:
                raise ValueError(f"{side} possession starts before period {period}")
            interior.append((local, _five(row, side)))
        if not interior:
            raise ValueError(f"{side} has no lineup in period {period}")
        current_start = 0.0
        current = interior[0][1]
        built = []
        for local, lineup in interior:
            if lineup == current:
                continue
            if local <= current_start:
                current = lineup
                continue
            built.append((current_start, local, current))
            current_start = local
            current = lineup
        built.append((current_start, float(PERIOD_SECONDS), current))
        segments.extend(
            {"period": period, "start_s": start, "end_s": end, "lineup": list(lineup)}
            for start, end, lineup in built
        )
    return segments


def _five(row, side: str) -> tuple[int, ...]:
    columns = OFF_COLS if row.offense_side == side else DEF_COLS
    lineup = tuple(sorted(int(getattr(row, column)) for column in columns))
    if len(set(lineup)) != 5 or any(player <= 0 for player in lineup):
        raise ValueError(f"{side} lineup is not five players")
    return lineup


def schedule_comparison(oracle: pd.DataFrame, pregame: pd.DataFrame) -> pd.DataFrame:
    """CRPS of the oracle possession list beside CRPS of the pregame list.

    ``crps_gap`` is pregame minus oracle. A positive gap means the pregame
    schedule scores worse.
    """
    left = oracle.loc[:, ["stat", "n", "crps"]].rename(columns={"n": "n_oracle", "crps": "crps_oracle"})
    right = pregame.loc[:, ["stat", "n", "crps"]].rename(columns={"n": "n_pregame", "crps": "crps_pregame"})
    compared = left.merge(right, on="stat", how="left")
    compared["crps_gap"] = compared["crps_pregame"] - compared["crps_oracle"]
    return compared.reset_index(drop=True)


def _player_possessions(schedule: pd.DataFrame) -> pd.Series:
    return pd.Series(schedule[OFF_COLS + DEF_COLS].to_numpy(np.int64).ravel()).value_counts()


def _on_court_gap(oracle: pd.DataFrame, pregame: pd.DataFrame) -> float:
    aligned = pd.concat(
        [_player_possessions(oracle).rename("oracle"), _player_possessions(pregame).rename("pregame")],
        axis=1,
    ).fillna(0.0)
    if aligned.empty:
        raise ValueError("schedule has no players")
    return float((aligned["oracle"] - aligned["pregame"]).abs().mean())


def schedule_for_game(possessions: pd.DataFrame, game_id: str) -> pd.DataFrame:
    game = possessions[possessions["game_id"].eq(game_id)].sort_values("possession_id")
    return game[["offense_side", "period", *OFF_COLS, *DEF_COLS]].reset_index(drop=True)


def _on_court_possessions(possessions: pd.DataFrame) -> pd.DataFrame:
    ids = possessions[OFF_COLS + DEF_COLS].to_numpy(np.int64)
    games = np.repeat(possessions["game_id"].to_numpy(), ids.shape[1])
    frame = pd.DataFrame({"game_id": games, "player_id": ids.ravel()})
    return frame.groupby(["game_id", "player_id"]).size().rename("on_court").reset_index()


def _baseline_rates(fit_poss: pd.DataFrame, box: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Per on-court-possession rates from the fit window, for a Poisson baseline."""
    on_court = _on_court_possessions(fit_poss)
    played = box.merge(on_court, on=["game_id", "player_id"], how="inner")
    totals = played.groupby("player_id")[[*EVAL_STATS, "on_court"]].sum()
    rates = totals[list(EVAL_STATS)].div(totals["on_court"], axis=0)
    league = totals[list(EVAL_STATS)].sum() / totals["on_court"].sum()
    return rates, league


@dataclass(frozen=True)
class Window:
    """Fit on games before ``start``; evaluate games in [start, end)."""

    label: str
    start: pd.Timestamp
    end: pd.Timestamp | None = None

    def contains(self, dates: pd.Series) -> pd.Series:
        inside = dates >= self.start
        return inside if self.end is None else inside & (dates < self.end)

    def describe(self) -> str:
        if self.end is None:
            return f"on or after {self.start.date()}"
        return f"[{self.start.date()}, {self.end.date()})"


def _candidate_games(records: Records, window: Window) -> list[str]:
    poss = records.possessions
    return sorted(poss.loc[window.contains(poss["game_date"]), "game_id"].unique())


def _sample_games(candidates: list[str], n_games: int, seed: int, window: Window) -> list[str]:
    if len(candidates) < n_games:
        raise ValueError(f"only {len(candidates)} games {window.describe()}, need {n_games}")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(candidates, size=n_games, replace=False).tolist())


def _md_table(frame: pd.DataFrame, digits: int = 3) -> str:
    cols = list(frame.columns)
    fmt = [
        [f"{v:.{digits}f}" if isinstance(v, float | np.floating) else str(v) for v in row]
        for row in frame.itertuples(index=False)
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r) + " |" for r in fmt]
    return "\n".join(lines)


def _score_game(game_id, sim, actual, on_court, rates, league, known, rng) -> list[dict]:
    rows = []
    for p, pid in enumerate(sim.player_ids):
        pid = int(pid)
        if pid not in actual.index:
            continue
        for stat in EVAL_STATS:
            x = sim.stats[:, p, STAT_INDEX[stat]].astype(float)
            y = float(actual.at[pid, stat])
            rate = rates.at[pid, stat] if pid in rates.index else league[stat]
            lam = max(float(rate) * on_court.get(pid, 0), 1e-6)
            line = np.floor(lam) + 0.5
            base = rng.poisson(lam, len(x)).astype(float)
            q10, q50, q90 = np.quantile(x, [0.1, 0.5, 0.9])
            rows.append({
                "game_id": game_id, "player_id": pid, "player_name": actual.at[pid, "player_name"],
                "side": sim.player_side[p], "known": pid in known, "stat": stat, "actual": y,
                "sim_mean": x.mean(), "sim_sd": x.std(), "q10": q10, "q50": q50, "q90": q90,
                "pit": randomized_pit(x, y, rng), "crps": crps_samples(x, y),
                "base_mean": lam, "crps_base": crps_samples(base, y), "line": line,
                "p_over": float((x > line).mean()), "p_over_base": float(poisson.sf(np.floor(line), lam)),
                "over": float(y > line),
            })
    return rows


def _summaries(pg: pd.DataFrame) -> dict[str, pd.DataFrame]:
    by_stat = []
    for stat, g in pg.groupby("stat", sort=False):
        pit = g["pit"].to_numpy()
        by_stat.append({
            "stat": stat, "n": len(g), "actual_mean": g["actual"].mean(), "sim_mean": g["sim_mean"].mean(),
            "bias": (g["sim_mean"] - g["actual"]).mean(), "mae": (g["sim_mean"] - g["actual"]).abs().mean(),
            "cover80": float(((pit >= 0.1) & (pit <= 0.9)).mean()),
            "cover50": float(((pit >= 0.25) & (pit <= 0.75)).mean()),
            "pit_mean": pit.mean(), "crps": g["crps"].mean(), "crps_base": g["crps_base"].mean(),
            "crps_skill": 1 - g["crps"].mean() / g["crps_base"].mean(),
            "brier_over": ((g["p_over"] - g["over"]) ** 2).mean(),
            "brier_over_base": ((g["p_over_base"] - g["over"]) ** 2).mean(),
        })
    pit_hist = pg[pg["stat"].isin(PRIMARY_STATS)].groupby("stat")["pit"].apply(
        lambda s: pd.Series(np.histogram(s, bins=10, range=(0, 1))[0] / len(s), index=[f"d{i}" for i in range(10)])
    ).unstack().reset_index()
    primary = pg[pg["stat"].isin(PRIMARY_STATS)]
    edges = np.linspace(0, 1, 11)
    bucket = pd.cut(primary["p_over"], edges, include_lowest=True).rename("p_over_bin")
    reliability = primary.groupby(bucket, observed=True).agg(
        n=("over", "size"), p_over=("p_over", "mean"), hit_rate=("over", "mean")).reset_index()
    reliability["bucket"] = reliability["p_over"].map(lambda v: f"{v:.2f}")
    return {"by_stat": pd.DataFrame(by_stat), "pit": pit_hist,
            "reliability": reliability[["bucket", "n", "p_over", "hit_rate"]]}


def _write_report(path: Path, cfg: L3Config, window: Window, games: list[str], n_sims: int, summaries: dict,
                  teams: pd.DataFrame, fit_info: dict, pg: pd.DataFrame, pregame: dict) -> None:
    team_tbl = pd.DataFrame([{
        "n_team_games": len(teams), "actual_mean": teams["actual"].mean(), "sim_mean": teams["sim_mean"].mean(),
        "bias": (teams["sim_mean"] - teams["actual"]).mean(), "mae": (teams["sim_mean"] - teams["actual"]).abs().mean(),
        "cover80": float(((teams["pit"] >= 0.1) & (teams["pit"] <= 0.9)).mean()), "sim_sd": teams["sim_sd"].mean(),
    }])
    star = (pg[pg["stat"].eq("pts")].sort_values("sim_mean", ascending=False).head(12)
            [["game_id", "player_name", "actual", "sim_mean", "q10", "q50", "q90", "pit"]])
    players = pg.drop_duplicates(["game_id", "player_id"])
    n_unknown = int((~players["known"]).sum())
    text = f"""# Layer 3 {window.label}: two-step possession model

Model `{cfg.model_version}`. Fit on every parsed possession dated before
{window.start.date()} ({fit_info['fit_games']} games, {fit_info['fit_chances']:,} chances,
seasons {', '.join(cfg.seasons)}). Evaluated on {len(games)} games sampled (seed {cfg.seed}) from
{fit_info['test_pool']} games dated {window.describe()}. {n_sims:,} simulations per game.

The tables below, other than the comparison, replay each test game with its real
possession count, order, periods and on-court lineups. The margin, and so the game
state, evolves inside each simulation. Those are oracle inputs.

Actuals are official box scores. They include technical and flagrant free throws,
which the model does not simulate (about 1 point per team-game).

Player-games scored on the oracle list: {len(players)} ({n_unknown} by players absent from the fit window, who use league priors).

## Oracle schedule and pregame schedule

`crps_oracle` scores the real possession list, overtime included. `crps_pregame` scores
the list from `possession_schedule` on the same games, with the same fit and the same
simulation seed. The pace draw is that game's regulation possession count. The two
schedules are the five players at each possession start, held until the next start.
Those possessions are then laid on equal shares of the 48-minute clock. Overtime is
not in the pregame list. This measures the join. It does not draw from the pace model
and it does not sample a rotation. `crps_gap` is pregame minus oracle, so a positive
gap means the pregame list scores worse.

A player's regulation on-court possessions move by {pregame['on_court_mae']:.2f} on average
(mean absolute difference).

{_md_table(pregame['comparison'])}

Team points CRPS: oracle {pregame['team_crps']['crps_oracle']:.3f}, pregame {pregame['team_crps']['crps_pregame']:.3f}, gap {pregame['team_crps']['crps_gap']:.3f}. On the {pregame['team_crps']['n_regulation']} regulation team-games the gap is {pregame['team_crps']['crps_gap_regulation']:.3f}. The rest is overtime, which this list does not play ({pregame['team_crps']['n_overtime']} team-games).

## Calibration and accuracy by stat

These rows are the oracle schedule. `bias` = mean(sim mean - actual). `cover80`/`cover50` = share of outcomes inside the central
80%/50% simulated interval (randomized PIT; targets 0.80/0.50). `crps_skill` is relative to a
Poisson baseline whose mean is the player's fit-window rate per on-court possession times
the actual on-court possessions in the game. `brier_over` scores P(stat > line) at a synthetic
line = floor(baseline mean) + 0.5.

{_md_table(summaries['by_stat'])}

## PIT histogram (deciles; 0.1 each when calibrated)

{_md_table(summaries['pit'])}

## Reliability of P(over) across the primary stats

{_md_table(summaries['reliability'])}

## Team points

{_md_table(team_tbl, 2)}

## Highest projected scorers in the sample

{_md_table(star, 2)}
"""
    path.write_text(text)


def holdout_window(cfg: L3Config) -> Window:
    return Window("backtest", pd.Timestamp(cfg.backtest_start))


def validation_window(cfg: L3Config) -> Window:
    return Window("validation", pd.Timestamp(cfg.validation_start), pd.Timestamp(cfg.backtest_start))


def run_backtest(cfg: L3Config, window: Window, n_games: int | None = None, n_sims: int | None = None) -> Path:
    """Fit before ``window.start``, simulate sampled games inside the window, write reports.

    ``n_games=None`` evaluates the config's backtest_games for the test window
    and every game for any other window.
    """
    n_sims = n_sims or cfg.backtest_sims
    records = build_or_load_records(cfg)
    candidates = _candidate_games(records, window)
    if n_games is None:
        n_games = cfg.backtest_games if window.label == "backtest" else len(candidates)

    def before(t: pd.DataFrame) -> pd.DataFrame:
        return t[t["game_date"] < window.start]

    params = fit_params(before(records.chances), before(records.rebounds), before(records.possessions),
                        cfg.bins, cfg.shrink)
    params.save(cfg.artifacts / f"params_{window.label}")
    box = load_box(cfg)
    box = box[box["min"].fillna(0) > 0]
    rates, league = _baseline_rates(before(records.possessions), box)
    games = _sample_games(candidates, n_games, cfg.seed, window)
    known = set(params.players.index)
    on_court = _on_court_possessions(records.possessions[records.possessions["game_id"].isin(games)])
    rng = np.random.default_rng(cfg.seed)

    rows, teams = [], []
    for k, game_id in enumerate(games):
        schedule = schedule_for_game(records.possessions, game_id)
        sim = simulate_game(schedule, params, n_sims, seed=cfg.seed + k, bins=cfg.bins, max_chances=cfg.max_chances)
        actual = box[box["game_id"].eq(game_id)].set_index("player_id")
        oc = on_court[on_court["game_id"].eq(game_id)].set_index("player_id")["on_court"].to_dict()
        rows += _score_game(game_id, sim, actual, oc, rates, league, known, rng)
        game_poss = records.possessions[records.possessions["game_id"].eq(game_id)].iloc[0]
        for o, side in enumerate(("home", "away")):
            team_id = game_poss[f"{side}_team_id"]
            y = float(actual.loc[actual["team_id"].eq(team_id), "pts"].sum())
            x = sim.score[:, o].astype(float)
            teams.append({"game_id": game_id, "side": side, "actual": y, "sim_mean": x.mean(), "sim_sd": x.std(),
                          "pit": randomized_pit(x, y, rng), "crps": crps_samples(x, y)})
        log.info("game %d/%d %s oracle done", k + 1, len(games), game_id)

    # Separate stream so the oracle PIT draws above stay what they were.
    pregame_rng = np.random.default_rng(cfg.seed + 1)
    regulation = records.possessions[records.possessions["period"].astype(int).le(REGULATION_PERIODS)]
    pregame_rows, pregame_teams, on_court_gaps = [], [], []
    for k, game_id in enumerate(games):
        game_rows = records.possessions[records.possessions["game_id"].eq(game_id)]
        schedule = possession_schedule(*regulation_inputs(game_rows))
        on_court_gaps.append(_on_court_gap(schedule_for_game(regulation, game_id), schedule))
        sim = simulate_game(schedule, params, n_sims, seed=cfg.seed + k, bins=cfg.bins, max_chances=cfg.max_chances)
        actual = box[box["game_id"].eq(game_id)].set_index("player_id")
        oc = on_court[on_court["game_id"].eq(game_id)].set_index("player_id")["on_court"].to_dict()
        pregame_rows += _score_game(game_id, sim, actual, oc, rates, league, known, pregame_rng)
        anchor = game_rows.iloc[0]
        for o, side in enumerate(("home", "away")):
            team_id = anchor[f"{side}_team_id"]
            y = float(actual.loc[actual["team_id"].eq(team_id), "pts"].sum())
            x = sim.score[:, o].astype(float)
            pregame_teams.append({
                "game_id": game_id, "side": side, "actual": y, "sim_mean": x.mean(), "sim_sd": x.std(),
                "pit": randomized_pit(x, y, pregame_rng), "crps": crps_samples(x, y),
            })
        log.info("game %d/%d %s pregame done", k + 1, len(games), game_id)

    pg = pd.DataFrame(rows)
    pregame_pg = pd.DataFrame(pregame_rows)
    cfg.reports.mkdir(parents=True, exist_ok=True)
    label = window.label
    pg.to_csv(cfg.reports / f"{label}_player_games.csv", index=False)
    pregame_pg.to_csv(cfg.reports / f"{label}_pregame_player_games.csv", index=False)
    team_frame = pd.DataFrame(teams)
    pregame_team_frame = pd.DataFrame(pregame_teams)
    team_frame.to_csv(cfg.reports / f"{label}_team_games.csv", index=False)
    pregame_team_frame.to_csv(cfg.reports / f"{label}_pregame_team_games.csv", index=False)
    summaries = _summaries(pg)
    pregame_summaries = _summaries(pregame_pg)
    comparison = schedule_comparison(summaries["by_stat"], pregame_summaries["by_stat"])
    summaries["by_stat"].to_csv(cfg.reports / f"{label}_by_stat.csv", index=False)
    comparison.to_csv(cfg.reports / f"{label}_schedule_comparison.csv", index=False)
    overtime_games = set(records.possessions.loc[
        records.possessions["game_id"].isin(games) & records.possessions["period"].astype(int).gt(REGULATION_PERIODS),
        "game_id",
    ].astype(str))
    regulation_teams = ~team_frame["game_id"].astype(str).isin(overtime_games)
    team_crps = {
        "crps_oracle": float(team_frame["crps"].mean()),
        "crps_pregame": float(pregame_team_frame["crps"].mean()),
        "crps_gap": float(pregame_team_frame["crps"].mean() - team_frame["crps"].mean()),
        "crps_gap_regulation": float(
            pregame_team_frame.loc[regulation_teams, "crps"].mean() - team_frame.loc[regulation_teams, "crps"].mean()
        ),
        "n_regulation": int(regulation_teams.sum()),
        "n_overtime": int((~regulation_teams).sum()),
    }
    fit_info = {
        "fit_games": before(records.possessions)["game_id"].nunique(),
        "fit_chances": len(before(records.chances)),
        "test_pool": len(candidates),
    }
    path = cfg.reports / f"{label}.md"
    _write_report(path, cfg, window, games, n_sims, summaries, team_frame, fit_info, pg, {
        "comparison": comparison,
        "team_crps": team_crps,
        "on_court_mae": float(np.mean(on_court_gaps)),
    })
    return path
