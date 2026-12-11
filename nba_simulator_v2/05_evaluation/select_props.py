"""Diversified prop portfolio for one slate.

This module scores Stage 4 probabilities, caps exposure, sizes stakes, and
writes every candidate to the Stage 5 log. It does not place a bet and it
does not contact a sportsbook.

``select(scored, pnl, cfg)`` is the greedy step. An optimizer can replace it
without changing filtering, scoring, P&L, sizing, stress, or logging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from model_version import model_version
from store import init_log, record_portfolio, to_utc_iso

# Stage 4 combo names. Same sums, same draw row. Not a new sample.
_COMBOS = {
    "PRA": ("PTS", "REB", "AST"),
    "P+R": ("PTS", "REB"),
    "P+A": ("PTS", "AST"),
    "R+A": ("REB", "AST"),
}
_STAT_MAP = {
    "points": "PTS",
    "pts": "PTS",
    "rebounds": "REB",
    "reb": "REB",
    "assists": "AST",
    "ast": "AST",
    "PTS": "PTS",
    "REB": "REB",
    "AST": "AST",
    "PRA": "PRA",
    "P+R": "P+R",
    "P+A": "P+A",
    "R+A": "R+A",
    "three_pointers_made": "3PM",
    "threes": "3PM",
    "3pm": "3PM",
    "steals": "STL",
    "stl": "STL",
    "blocks": "BLK",
    "blk": "BLK",
    "points_rebounds": "P+R",
    "points_assists": "P+A",
    "rebounds_assists": "R+A",
    "points_rebounds_assists": "PRA",
}
# Scrapes that post both sides. DraftKings is overs only, so it is named in the error.
_BOOKS = {
    "pinnacle": ("pinnacle/nba", "pinnacle_nba_{date}_*_props.json"),
    "fanduel": ("fanduel/nba", "fanduel_nba_{date}_*.json"),
    "novig": ("novig/nba", "novig_nba_{date}_*_props.json"),
    "prophetx": ("prophetx/nba", "prophetx_nba_{date}_*_props.json"),
}
# Full Pinnacle participant names. Abbreviations match the roster table.
_TEAM_ABBR = {
    "atlanta hawks": "ATL",
    "boston celtics": "BOS",
    "brooklyn nets": "BKN",
    "charlotte hornets": "CHA",
    "chicago bulls": "CHI",
    "cleveland cavaliers": "CLE",
    "dallas mavericks": "DAL",
    "denver nuggets": "DEN",
    "detroit pistons": "DET",
    "golden state warriors": "GSW",
    "houston rockets": "HOU",
    "indiana pacers": "IND",
    "la clippers": "LAC",
    "los angeles clippers": "LAC",
    "los angeles lakers": "LAL",
    "memphis grizzlies": "MEM",
    "miami heat": "MIA",
    "milwaukee bucks": "MIL",
    "minnesota timberwolves": "MIN",
    "new orleans pelicans": "NOP",
    "new york knicks": "NYK",
    "oklahoma city thunder": "OKC",
    "orlando magic": "ORL",
    "philadelphia 76ers": "PHI",
    "phoenix suns": "PHX",
    "portland trail blazers": "POR",
    "sacramento kings": "SAC",
    "san antonio spurs": "SAS",
    "toronto raptors": "TOR",
    "utah jazz": "UTA",
    "washington wizards": "WAS",
}
_QUOTE_COLUMNS = (
    "game_id",
    "player_id",
    "stat",
    "line",
    "over_american",
    "under_american",
    "book",
    "snapshot_ts",
)
PICK_COLUMNS = (
    "cand_id",
    "game_id",
    "team_id",
    "player_id",
    "stat",
    "side",
    "line",
    "price",
    "p_win_model",
    "p_win",
    "p_mkt_win",
    "p_push",
    "ev",
    "ev_lcb",
    "mc_se",
    "stake",
)

# Declared defaults. A run prints these. None means the feature is off,
# not that a value was forgotten.
DEFAULTS: dict[str, object] = {
    "book": "pinnacle",
    "bankroll": None,
    "stake_increment": None,
    "max_price_age_min": 15,
    "w": 0.5,
    "z": 2,
    "min_ev_lcb": 0.02,
    "max_abs_corr": 0.10,
    "reject_positive_only": False,
    "max_per_player": 1,
    "max_per_game": 2,
    "max_per_team": 2,
    "max_stat_share": 0.4,
    "max_side_share": 0.7,
    "kelly_frac": 0.25,
    "max_stake": 0.01,
    "max_total_stake": 0.08,
    "dd_halve": 0.15,
    "dd_stop": 0.25,
    "clv_window": 200,
    "calib_max": 0.05,
    "calib_min_n": 500,
    "n_days": 150,
    "dd_season_limit": 0.20,
    "side_bias_delta": 0.03,
    "n_model_samples": 20000,
    "n_season_paths": 20000,
    "seed": 0,
    "n_picks": 10,
    "log_path": "nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite",
    "props_dir": "data/props/pinnacle/nba",
    "draws_path": None,
    "stage4_path": None,
    "availability_path": None,
    "output_dir": "nba_simulator_v2/05_evaluation/reports",
    "roster_path": (
        "nba_simulator_v2/02_player_rotation/artifacts/tables/player_games.parquet"
    ),
    "line_source": "pinnacle",
    "draw_source": "stage4",
}


@dataclass(frozen=True)
class SelectConfig:
    """One resolved config. Fields match ``DEFAULTS``."""

    book: str = "pinnacle"
    bankroll: float | None = None
    stake_increment: float | None = None
    max_price_age_min: float = 15
    w: float = 0.5
    z: float = 2
    min_ev_lcb: float = 0.02
    max_abs_corr: float = 0.10
    reject_positive_only: bool = False
    max_per_player: int = 1
    max_per_game: int = 2
    max_per_team: int = 2
    max_stat_share: float = 0.4
    max_side_share: float = 0.7
    kelly_frac: float = 0.25
    max_stake: float = 0.01
    max_total_stake: float = 0.08
    dd_halve: float = 0.15
    dd_stop: float = 0.25
    clv_window: int = 200
    calib_max: float = 0.05
    calib_min_n: int = 500
    n_days: int = 150
    dd_season_limit: float = 0.20
    side_bias_delta: float = 0.03
    n_model_samples: int = 20000
    n_season_paths: int = 20000
    seed: int = 0
    n_picks: int = 10
    log_path: str = DEFAULTS["log_path"]  # type: ignore[assignment]
    props_dir: str = DEFAULTS["props_dir"]  # type: ignore[assignment]
    draws_path: str | None = None
    stage4_path: str | None = None
    availability_path: str | None = None
    output_dir: str = DEFAULTS["output_dir"]  # type: ignore[assignment]
    roster_path: str = DEFAULTS["roster_path"]  # type: ignore[assignment]
    line_source: str = "pinnacle"
    draw_source: str = "stage4"

    def __post_init__(self) -> None:
        _require_text(self.book, "book")
        _require_text(self.line_source, "line_source")
        _require_text(self.draw_source, "draw_source")
        _require_unit(self.w, "w", allow_ends=True)
        _require_nonnegative(self.z, "z")
        _require_nonnegative(self.min_ev_lcb, "min_ev_lcb")
        _require_unit(self.max_abs_corr, "max_abs_corr", allow_ends=True)
        if not isinstance(self.reject_positive_only, bool):
            raise ValueError("reject_positive_only must be a bool")
        for name in ("max_per_player", "max_per_game", "max_per_team", "n_picks"):
            _require_positive_int(getattr(self, name), name)
        _require_unit(self.max_stat_share, "max_stat_share", allow_ends=True)
        _require_unit(self.max_side_share, "max_side_share", allow_ends=True)
        if self.max_stat_share == 0 or self.max_side_share == 0:
            raise ValueError("share caps must be positive")
        _require_unit(self.kelly_frac, "kelly_frac", allow_ends=False)
        _require_unit(self.max_stake, "max_stake", allow_ends=False)
        _require_unit(self.max_total_stake, "max_total_stake", allow_ends=False)
        if self.max_stake > self.max_total_stake:
            raise ValueError("max_stake cannot exceed max_total_stake")
        _require_unit(self.dd_halve, "dd_halve", allow_ends=False)
        _require_unit(self.dd_stop, "dd_stop", allow_ends=False)
        if self.dd_stop <= self.dd_halve:
            raise ValueError("dd_stop must be above dd_halve")
        _require_positive_int(self.clv_window, "clv_window")
        _require_unit(self.calib_max, "calib_max", allow_ends=True)
        _require_positive_int(self.calib_min_n, "calib_min_n")
        _require_positive_int(self.n_days, "n_days")
        _require_unit(self.dd_season_limit, "dd_season_limit", allow_ends=False)
        _require_unit(self.side_bias_delta, "side_bias_delta", allow_ends=True)
        _require_positive_int(self.n_model_samples, "n_model_samples")
        _require_positive_int(self.n_season_paths, "n_season_paths")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an int")
        _require_nonnegative(self.max_price_age_min, "max_price_age_min")
        if self.bankroll is not None:
            _require_positive(self.bankroll, "bankroll")
        if self.stake_increment is not None:
            _require_positive(self.stake_increment, "stake_increment")
        for name in ("log_path", "props_dir", "output_dir", "roster_path"):
            _require_text(getattr(self, name), name)
        for name in ("draws_path", "stage4_path", "availability_path"):
            value = getattr(self, name)
            if value is not None:
                _require_text(value, name)


def load_config(path: Path | str) -> SelectConfig:
    """Read YAML and fill any missing key from ``DEFAULTS``.

    Unknown keys raise. A default is never changed silently.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    values = dict(DEFAULTS)
    values.update(raw)
    return SelectConfig(**values)


def config_hash(cfg: SelectConfig) -> str:
    """SHA-256 of the resolved config, including defaults the file omitted."""
    payload = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def count_cap(share: float, n: int) -> int:
    """``ceil(share * n)`` with exact products left on the integer."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("n must be a positive int")
    raw = float(share) * int(n)
    nearest = round(raw)
    if abs(raw - nearest) <= 1e-8:
        raw = float(nearest)
    return int(math.ceil(raw))


def outcome_pnl(values, line, side: str, price: float) -> np.ndarray:
    """Per-draw P&L for one unit. Win pays ``price - 1``, loss pays -1, push pays 0.

    Whole-number lines push on an exact tie. A half-point line cannot push,
    and a draw that lands on it raises, matching Stage 4.
    """
    if side not in ("over", "under"):
        raise ValueError("side must be 'over' or 'under'")
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 1:
        raise ValueError("values must be a 1-d array")
    numeric_line = _as_line(line)
    net = _net_odds(price)
    if _is_whole(numeric_line):
        win = samples > numeric_line if side == "over" else samples < numeric_line
        push = samples == numeric_line
    else:
        if np.any(samples == numeric_line):
            raise ValueError(
                "a half-point line cannot push, but a draw landed on the line"
            )
        win = samples > numeric_line if side == "over" else samples < numeric_line
        push = np.zeros(samples.shape, dtype=bool)
    pnl = np.full(samples.shape, -1.0, dtype=float)
    pnl[win] = net
    pnl[push] = 0.0
    return pnl


def score_side(
    *,
    p_win_model: float,
    p_mkt_win: float,
    p_push: float,
    price: float,
    mc_se: float,
    w: float,
    z: float,
) -> dict[str, float]:
    """Shrink the model toward the market, then penalize Monte Carlo error.

    ``p_mkt_win`` is the de-vigged probability and excludes pushes, so the
    market term is multiplied by ``(1 - p_push)``. ``mc_se`` is the Stage 4
    binomial SE of the over rate for both sides.
    """
    model = _as_prob(p_win_model, "p_win_model")
    market = _as_prob(p_mkt_win, "p_mkt_win")
    push = _as_prob(p_push, "p_push")
    weight = _as_prob(w, "w")
    se = _require_nonnegative(mc_se, "mc_se")
    penalty = _require_nonnegative(z, "z")
    decimal = _require_positive(price, "price")
    p_win = weight * model + (1.0 - weight) * market * (1.0 - push)
    p_loss = 1.0 - p_win - push
    ev = p_win * (decimal - 1.0) - p_loss
    ev_lcb = ev - penalty * se * decimal
    return {"p_win": p_win, "p_loss": p_loss, "ev": ev, "ev_lcb": ev_lcb}


def screen_props(
    stage4: pd.DataFrame,
    availability: pd.DataFrame | None,
    decision_ts,
    cfg: SelectConfig,
) -> pd.DataFrame:
    """One row per quoted side. The first failed gate is the reject reason."""
    if not isinstance(stage4, pd.DataFrame):
        raise TypeError("stage4 must be a DataFrame")
    outs = _out_players(availability, decision_ts)
    decision = _utc(decision_ts, "decision_ts")
    rows: list[dict[str, object]] = []
    for record in stage4.to_dict(orient="records"):
        reason, sides = _screen_record(record, decision, outs, cfg)
        for side in sides:
            side["reject_reason"] = reason
            rows.append(side)
    if not rows:
        return pd.DataFrame(rows)
    reasons = [row.pop("reject_reason") for row in rows]
    frame = pd.DataFrame(rows)
    # Keep a real None for an open row. The DataFrame constructor would turn it into NaN.
    frame["reject_reason"] = pd.Series(reasons, dtype=object)
    return frame


def build_pnl(draws: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Unit P&L aligned on ``(game_id, draw_id)`` for each scored side."""
    if scored.empty:
        return pd.DataFrame(columns=["cand_id", "game_id", "draw_id", "pnl"])
    if not isinstance(draws, pd.DataFrame):
        raise TypeError("draws must be a DataFrame")
    table = draws.copy()
    table["game_id"] = table["game_id"].map(_id_key)
    table["player_id"] = table["player_id"].map(_id_key)
    rows: list[dict[str, object]] = []
    for record in scored.itertuples(index=False):
        game_id = _id_key(record.game_id)
        player_id = _id_key(record.player_id)
        player = table.loc[
            (table["game_id"] == game_id) & (table["player_id"] == player_id)
        ].sort_values("draw_id", kind="mergesort")
        if len(player) < 2:
            raise ValueError(f"player {player_id} in game {game_id} has fewer than 2 draws")
        values = _stat_values(player, str(record.stat))
        pnl = outcome_pnl(values, record.line, str(record.side), float(record.price))
        for draw_id, value in zip(player["draw_id"].tolist(), pnl.tolist(), strict=True):
            rows.append(
                {
                    "cand_id": record.cand_id,
                    "game_id": game_id,
                    "draw_id": draw_id,
                    "pnl": float(value),
                }
            )
    return pd.DataFrame(rows)


def select(scored: pd.DataFrame, pnl: pd.DataFrame, cfg: SelectConfig) -> pd.DataFrame:
    """Greedy selection by ``ev_lcb``, then ``cand_id``.

    Returns every competing row. ``selected`` is true only when the row
    cleared every cap. A later optimizer should return the same columns.
    """
    if not isinstance(scored, pd.DataFrame):
        raise TypeError("scored must be a DataFrame")
    frame = scored.copy()
    if frame.empty:
        frame["selected"] = pd.Series(dtype=bool)
        frame["reject_reason"] = pd.Series(dtype=object)
        frame.attrs["warnings"] = []
        return frame
    if frame["cand_id"].duplicated().any():
        raise ValueError("cand_id must be unique")
    ordered = frame.sort_values(
        ["ev_lcb", "cand_id"], ascending=[False, True], kind="mergesort"
    )
    vectors = _pnl_vectors(pnl)
    stat_limit = count_cap(cfg.max_stat_share, cfg.n_picks)
    side_limit = count_cap(cfg.max_side_share, cfg.n_picks)
    counts = {"player": {}, "game": {}, "team": {}, "stat": {}, "side": {}}
    chosen_props: set[tuple[str, str, str, str]] = set()
    chosen_in_game: dict[str, list[str]] = {}
    reasons: dict[str, str | None] = {}
    noted: list[str] = []
    warned: set[str] = set()
    n_selected = 0
    for record in ordered.itertuples(index=False):
        cand_id = str(record.cand_id)
        if n_selected >= cfg.n_picks:
            reasons[cand_id] = "portfolio_full"
            continue
        player = _id_key(record.player_id)
        game = _id_key(record.game_id)
        team = _id_key(record.team_id)
        stat = str(record.stat)
        side = str(record.side)
        prop_key = (game, player, stat, _line_key(record.line))
        if prop_key in chosen_props:
            reasons[cand_id] = "both_sides"
            continue
        if counts["player"].get(player, 0) >= cfg.max_per_player:
            reasons[cand_id] = "max_per_player"
            continue
        if counts["game"].get(game, 0) >= cfg.max_per_game:
            reasons[cand_id] = "max_per_game"
            continue
        if counts["team"].get(team, 0) >= cfg.max_per_team:
            reasons[cand_id] = "max_per_team"
            continue
        if counts["stat"].get(stat, 0) >= stat_limit:
            reasons[cand_id] = "max_stat_share"
            continue
        if counts["side"].get(side, 0) >= side_limit:
            reasons[cand_id] = "max_side_share"
            continue
        corr_reason = _correlation_block(
            cand_id,
            game,
            chosen_in_game.get(game, []),
            vectors,
            cfg,
            warned,
            noted,
        )
        if corr_reason is not None:
            reasons[cand_id] = corr_reason
            continue
        reasons[cand_id] = None
        n_selected += 1
        counts["player"][player] = counts["player"].get(player, 0) + 1
        counts["game"][game] = counts["game"].get(game, 0) + 1
        counts["team"][team] = counts["team"].get(team, 0) + 1
        counts["stat"][stat] = counts["stat"].get(stat, 0) + 1
        counts["side"][side] = counts["side"].get(side, 0) + 1
        chosen_props.add(prop_key)
        chosen_in_game.setdefault(game, []).append(cand_id)
    ordered["selected"] = [reasons[str(cand)] is None for cand in ordered["cand_id"]]
    ordered["reject_reason"] = [reasons[str(cand)] for cand in ordered["cand_id"]]
    ordered["reject_reason"] = ordered["reject_reason"].astype(object)
    ordered.attrs["warnings"] = noted
    return ordered.reset_index(drop=True)


def size_stakes(frame: pd.DataFrame, cfg: SelectConfig, multiplier: float) -> pd.DataFrame:
    """Quarter Kelly, then the per-bet cap, the day cap, the kill switch, then rounding.

    ``multiplier`` is the kill-switch factor. Stakes are fractions of bankroll
    when ``bankroll`` is None, and currency when it is set. Rounding is down,
    and only when ``stake_increment`` is set.
    """
    out = frame.copy()
    if out.empty:
        out["stake"] = pd.Series(dtype=float)
        return out
    factor = _require_nonnegative(multiplier, "multiplier")
    if factor > 1:
        raise ValueError("multiplier must be <= 1")
    stakes = []
    for record in out.itertuples(index=False):
        push = float(record.p_push)
        p_win = float(record.p_win)
        p_loss = 1.0 - p_win - push
        b = _net_odds(record.price)
        growth = (b * p_win - p_loss) / b
        fraction = cfg.kelly_frac * growth
        stakes.append(_stake_units(fraction, cfg))
    out["stake"] = stakes
    total_cap = _total_cap(cfg)
    total = float(out["stake"].sum())
    if total > total_cap + 1e-12:
        out["stake"] = out["stake"] * (total_cap / total)
    out["stake"] = out["stake"] * factor
    if cfg.stake_increment is not None:
        step = float(cfg.stake_increment)
        units = np.floor(out["stake"].to_numpy(dtype=float) / step + 1e-12)
        out["stake"] = units * step
    out["stake"] = out["stake"].clip(lower=0.0)
    return out


def stress_market(picks: pd.DataFrame) -> float:
    """Portfolio EV if the de-vigged price is the true win probability.

    The offered decimal price still includes the vig, so this number is
    negative when the book is a coin flip at -110/-110.
    """
    total = 0.0
    for record in picks.itertuples(index=False):
        p_win = float(record.p_mkt_win) * (1.0 - float(record.p_push))
        p_loss = 1.0 - p_win - float(record.p_push)
        ev = p_win * (float(record.price) - 1.0) - p_loss
        total += float(record.stake) * ev
    return float(total)


def kill_switch(connection, decision_ts, cfg: SelectConfig) -> dict[str, object]:
    """Stake multiplier from the Stage 5 log at or before ``decision_ts``.

    0 stops staking. 0.5 halves it. Several rules can fire; the smallest
    multiplier is the one that is used. The current drawdown is measured
    from the peak, not from the worst point in the past.
    """
    as_of = to_utc_iso(decision_ts, "decision_ts")
    connection.row_factory = _row_factory(connection)
    fetched = connection.execute(
        """
        SELECT rowid, * FROM prop_evaluations
        WHERE decision_ts <= ?
        ORDER BY decision_ts, rowid
        """,
        (as_of,),
    ).fetchall()
    rows = [{key: row[key] for key in row.keys()} for row in fetched]
    drawdown = _current_drawdown(rows, cfg)
    clv_value, clv_n = _recent_clv(rows, cfg.clv_window)
    mae, calib_n = _calibration_mae(rows)
    multiplier = 1.0
    reasons: list[str] = []
    if drawdown > cfg.dd_stop:
        multiplier = 0.0
        reasons.append(f"drawdown {drawdown:.4f} exceeds dd_stop {cfg.dd_stop}")
    elif drawdown > cfg.dd_halve:
        multiplier = 0.5
        reasons.append(f"drawdown {drawdown:.4f} exceeds dd_halve {cfg.dd_halve}")
    if clv_value is not None and clv_value < 0:
        multiplier = 0.0
        reasons.append(f"mean CLV {clv_value:.4f} is negative over {clv_n} closes")
    if mae is not None and calib_n >= cfg.calib_min_n and mae > cfg.calib_max:
        multiplier = min(multiplier, 0.5)
        reasons.append(
            f"calibration MAE {mae:.4f} exceeds {cfg.calib_max} on {calib_n} props"
        )
    return {
        "multiplier": float(multiplier),
        "reasons": reasons,
        "drawdown": float(drawdown),
        "clv": clv_value,
        "clv_n": clv_n,
        "calibration_mae": mae,
        "calibration_n": calib_n,
    }


def run_book(
    stage4: pd.DataFrame,
    draws: pd.DataFrame,
    availability: pd.DataFrame | None,
    *,
    decision_ts,
    cfg: SelectConfig,
    connection,
    paper: bool,
    config_path: Path | str,
    repo_root: Path | str,
    draw_source: str,
    line_source: str,
    output_path: Path | str,
    notes: list[str] | None = None,
) -> dict[str, object]:
    """Score, select, size, stress, log, then return the picks.

    The CSV is written only after the log commit. A log failure raises and
    leaves the CSV unwritten.
    """
    if not isinstance(paper, bool):
        raise ValueError("paper must be a bool")
    screened = screen_props(stage4, availability, decision_ts, cfg)
    if screened.empty:
        raise ValueError("the slate has no candidates to log")
    if screened["p_over"].map(_blank).any():
        raise ValueError("every candidate needs a Stage 4 p_over before it can be logged")
    scored = _score_open_rows(screened, cfg)
    qualified = scored.loc[scored["reject_reason"].map(_blank)].copy()
    noted: list[str] = []
    if qualified.empty:
        chosen = qualified
        pnl = pd.DataFrame(columns=["cand_id", "game_id", "draw_id", "pnl"])
    else:
        if draws is None or not isinstance(draws, pd.DataFrame) or draws.empty:
            raise ValueError("draws are required for qualified candidates")
        games = set(qualified["game_id"].map(_id_key))
        subset = draws.loc[draws["game_id"].map(_id_key).isin(games)].copy()
        pnl = build_pnl(subset, qualified)
        chosen = select(qualified, pnl, cfg)
        noted.extend(list(chosen.attrs.get("warnings", [])))
    book = _merge_selection(scored, chosen)
    switch = kill_switch(connection, decision_ts, cfg)
    selected = book.loc[book["selected"].astype(bool)].copy()
    sized = size_stakes(selected, cfg, float(switch["multiplier"]))
    book["stake"] = 0.0
    if not sized.empty:
        stake_by_id = dict(zip(sized["cand_id"], sized["stake"], strict=True))
        book["stake"] = book["cand_id"].map(lambda cand: float(stake_by_id.get(cand, 0.0)))
    picks = book.loc[book["stake"] > 0].copy()
    picks = picks.sort_values(
        ["ev_lcb", "cand_id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    stress = _stress(picks, pnl, cfg)
    identity = model_version(Path(repo_root), [Path(config_path)])
    digest = config_hash(cfg)
    payload = _log_rows(
        book,
        decision_ts=decision_ts,
        model_version_text=identity,
        seed=int(cfg.seed),
        multiplier=float(switch["multiplier"]),
        digest=digest,
    )
    record_portfolio(connection, payload, paper=paper)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stored = picks.loc[:, list(PICK_COLUMNS)].reset_index(drop=True)
    stored.to_csv(destination, index=False)
    n_qualified = int(qualified.shape[0])
    text = _render(
        picks=picks,
        book=book,
        cfg=cfg,
        switch=switch,
        stress=stress,
        n_qualified=n_qualified,
        line_source=line_source,
        draw_source=draw_source,
        availability=availability,
        warnings_list=noted,
        notes=notes or [],
        identity=identity,
        digest=digest,
    )
    return {
        "picks": stored,
        "candidates": book,
        "stress": stress,
        "kill_switch": switch,
        "text": text,
        "config_hash": digest,
        "model_version": identity,
        "n_qualified": n_qualified,
        "warnings": noted,
        "draw_source": draw_source,
        "line_source": line_source,
    }


def read_draws(path: Path | str, game_ids) -> pd.DataFrame:
    """Read the draw parquet for ``game_ids`` only."""
    destination = Path(path)
    if not destination.is_file():
        raise FileNotFoundError(f"joint draws not found: {destination}")
    import pyarrow.parquet as pq

    schema = pq.read_schema(destination)
    if "game_id" not in schema.names:
        raise ValueError("draws are missing game_id")
    wanted = [_id_key(game) for game in game_ids]
    if not wanted:
        return pd.DataFrame()
    stored_type = str(schema.field("game_id").type).lower()
    if "string" in stored_type or "utf8" in stored_type:
        keys: list[object] = wanted
    else:
        keys = [int(game) for game in wanted if str(game).isdigit()]
        if not keys:
            keys = wanted
    frame = pd.read_parquet(destination, filters=[("game_id", "in", keys)])
    frame = frame.copy()
    frame["game_id"] = frame["game_id"].map(_id_key)
    if "player_id" in frame.columns:
        frame["player_id"] = frame["player_id"].map(_id_key)
    return frame.loc[frame["game_id"].isin(set(wanted))].reset_index(drop=True)


def load_pinnacle_quotes(slate_date: str, decision_ts, cfg: SelectConfig) -> tuple[pd.DataFrame, list[str]]:
    """Latest Pinnacle props file for ``slate_date`` at or before the decision.

    Players are joined to the last roster row strictly before ``slate_date``.
    Unmatched names are returned as notes and are not given a probability.
    """
    return load_book_quotes(slate_date, decision_ts, cfg, book="pinnacle")


def load_book_quotes(
    slate_date: str,
    decision_ts,
    cfg: SelectConfig,
    book: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Latest two-way props for one scraped book, joined to the roster.

    FanDuel, Novig, and ProphetX prices are mapped onto the Pinnacle
    ``matchup_id`` for the same two teams so the draws still line up. A ladder
    keeps the flagged main line. With no main flag, it keeps the two-way line
    closest to even. The spread and total used to simulate the game stay on
    the Pinnacle team file.
    """
    chosen = str(book or cfg.book).strip().lower()
    if chosen == "draftkings":
        raise SystemExit("draftkings scrapes have no under prices, so that book cannot be de-vigged")
    if chosen not in _BOOKS:
        names = ", ".join(_BOOKS)
        raise SystemExit(f"book must be one of {names}")
    folder_name, pattern = _BOOKS[chosen]
    folder = _props_root(cfg.props_dir) / folder_name
    fetched, path, payload = _latest_book_file(folder, pattern.format(date=slate_date), decision_ts)
    notes = [f"{chosen} snapshot {path.name} fetched_at {fetched.isoformat()}"]
    if chosen == "pinnacle":
        quotes, skipped = _quotes_from_payload(payload, fetched, chosen)
    elif chosen == "fanduel":
        quotes, skipped = _quotes_from_picks(payload, fetched, chosen)
    else:
        quotes, skipped = _quotes_from_games(payload, fetched, chosen)
    if skipped:
        notes.append(f"skipped unsupported stats {skipped}")
    if chosen != "pinnacle":
        quotes, mapped, missed = _assign_matchup_ids(quotes, _pinnacle_matchups(cfg, slate_date, decision_ts))
        notes.append(f"mapped onto pinnacle matchups {mapped}")
        if missed:
            notes.append(f"games with no pinnacle matchup {missed}")
    matched, unmatched = _attach_roster(quotes, cfg.roster_path, slate_date)
    if unmatched:
        notes.append(f"unmatched players {len(set(unmatched))}")
    if matched.empty:
        raise ValueError(f"no matched {chosen} props in {path.name}")
    return matched, notes


def price_with_stage4(quotes: pd.DataFrame, draws: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Call Stage 4 ``evaluate_props``. This does not invent a price or a draw."""
    evaluate = _load_evaluate_props()
    quote_frame = quotes.copy()
    draw_frame = draws.copy()
    quote_frame["player_id"] = quote_frame["player_id"].map(_id_key)
    draw_frame["player_id"] = draw_frame["player_id"].map(_id_key)
    quote_frame["game_id"] = quote_frame["game_id"].map(_id_key)
    draw_frame["game_id"] = draw_frame["game_id"].map(_id_key)
    missing = [column for column in _QUOTE_COLUMNS if column not in quote_frame.columns]
    if missing:
        raise ValueError(f"quotes are missing columns: {missing}")
    priced = evaluate(draw_frame, quote_frame.loc[:, list(_QUOTE_COLUMNS)], seed=int(seed))
    priced["player_id"] = priced["player_id"].map(_id_key)
    priced["game_id"] = priced["game_id"].map(_id_key)
    priced["line"] = priced["line"].astype(float)
    label_columns = ["game_id", "player_id", "stat", "line", "team_id"]
    for extra in ("player_name", "team_abbreviation"):
        if extra in quote_frame.columns:
            label_columns.append(extra)
    teams = quote_frame.loc[:, label_columns].copy()
    teams["line"] = teams["line"].astype(float)
    teams = teams.drop_duplicates(["game_id", "player_id", "stat", "line"])
    merged = priced.merge(teams, on=["game_id", "player_id", "stat", "line"], how="left")
    if merged["team_id"].map(_blank).any():
        raise ValueError("Stage 4 rows are missing team_id after the roster join")
    return merged


def main(argv: list[str] | None = None) -> int:
    """CLI. ``--paper`` only flips the log flag. It does not send a stake."""
    parser = argparse.ArgumentParser(
        description="Select a prop portfolio and log it. Does not place a bet."
    )
    parser.add_argument("--date", required=True, help="slate date YYYY-MM-DD")
    parser.add_argument("--decision-ts", required=True, help="aware UTC ISO-8601 timestamp")
    parser.add_argument("--n", required=True, type=int, help="maximum picks")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--paper", action="store_true", help="set the Stage 5 paper flag")
    parser.add_argument(
        "--book",
        choices=tuple(_BOOKS),
        default=None,
        help="scraped book for prop prices; default is the config book",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    overrides = {"n_picks": args.n}
    if args.book:
        overrides["book"] = args.book
    cfg = SelectConfig(**{**asdict(cfg), **overrides})
    _utc(args.decision_ts, "decision_ts")
    notes: list[str] = []
    if cfg.stage4_path:
        stage4 = _read_table(cfg.stage4_path)
        notes.append(f"stage4 file {cfg.stage4_path}")
    else:
        stage4, notes = load_book_quotes(args.date, args.decision_ts, cfg)
    if "p_over" not in stage4.columns or stage4["p_over"].map(_blank).any():
        if not cfg.draws_path:
            raise SystemExit(
                "joint draws are not configured (draws_path is empty). "
                "Refusing to invent Stage 4 probabilities."
            )
        draws = read_draws(cfg.draws_path, stage4["game_id"].unique())
        stage4 = price_with_stage4(stage4, draws, cfg.seed)
    elif cfg.draws_path:
        draws = read_draws(cfg.draws_path, stage4["game_id"].unique())
    else:
        draws = pd.DataFrame()
    availability = _read_table(cfg.availability_path) if cfg.availability_path else None
    output = Path(cfg.output_dir) / f"picks_{args.date}.csv"
    connection = init_log(cfg.log_path)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        result = run_book(
            stage4,
            draws,
            availability,
            decision_ts=args.decision_ts,
            cfg=cfg,
            connection=connection,
            paper=bool(args.paper),
            config_path=args.config,
            repo_root=repo_root,
            draw_source=str(cfg.draw_source),
            line_source=str(cfg.line_source),
            output_path=output,
            notes=notes,
        )
    finally:
        connection.close()
    print(result["text"], end="")
    return 0


def _score_open_rows(frame: pd.DataFrame, cfg: SelectConfig) -> pd.DataFrame:
    scored = frame.copy()
    for column in ("p_win", "p_loss", "ev", "ev_lcb"):
        if column not in scored.columns:
            scored[column] = np.nan
    for index, record in scored.iterrows():
        if not _blank(record["reject_reason"]):
            continue
        if _blank(record["p_mkt_win"]) or _blank(record["p_win_model"]):
            scored.at[index, "reject_reason"] = "missing_devig"
            continue
        numbers = score_side(
            p_win_model=float(record["p_win_model"]),
            p_mkt_win=float(record["p_mkt_win"]),
            p_push=float(record["p_push"]),
            price=float(record["price"]),
            mc_se=float(record["mc_se"]),
            w=float(cfg.w),
            z=float(cfg.z),
        )
        for key, value in numbers.items():
            scored.at[index, key] = value
        if numbers["p_win"] < -1e-12 or numbers["p_loss"] < -1e-9:
            scored.at[index, "reject_reason"] = "invalid_probability"
            continue
        if numbers["ev_lcb"] <= cfg.min_ev_lcb:
            scored.at[index, "reject_reason"] = "ev_lcb"
    scored["reject_reason"] = scored["reject_reason"].astype(object)
    return scored


def _merge_selection(scored: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    book = scored.copy()
    book["selected"] = False
    if chosen.empty:
        return book
    flags = dict(zip(chosen["cand_id"], chosen["selected"], strict=True))
    reasons = dict(zip(chosen["cand_id"], chosen["reject_reason"], strict=True))
    selected_ids = set(chosen.loc[chosen["selected"].astype(bool), "cand_id"])
    book["selected"] = book["cand_id"].isin(selected_ids)
    for index, cand_id in book["cand_id"].items():
        if cand_id not in flags:
            continue
        reason = reasons[cand_id]
        book.at[index, "reject_reason"] = None if _blank(reason) else str(reason)
    book["reject_reason"] = book["reject_reason"].astype(object)
    return book


def _stress(picks: pd.DataFrame, pnl: pd.DataFrame, cfg: SelectConfig) -> dict[str, float]:
    model_mean, model_loss, model_p05 = _stress_model(picks, pnl, cfg)
    if picks.empty:
        market = 0.0
        overs_down = 0.0
        overs_up = 0.0
        season = {"median": 0.0, "p95": 0.0, "p_gt": 0.0}
    else:
        market = stress_market(picks)
        overs_down, overs_up = _stress_sides(picks, cfg.side_bias_delta)
        season = _stress_season(picks, cfg)
    return {
        "model_mean": float(model_mean),
        "model_p_losing_day": float(model_loss),
        "model_p05": float(model_p05),
        "market_ev": float(market),
        "side_overs_down": float(overs_down),
        "side_overs_up": float(overs_up),
        "season_median_max_drawdown": float(season["median"]),
        "season_p95_max_drawdown": float(season["p95"]),
        "season_p_drawdown_gt_20": float(season["p_gt"]),
    }


def _stress_model(picks: pd.DataFrame, pnl: pd.DataFrame, cfg: SelectConfig) -> tuple[float, float, float]:
    """Resample one draw id per game. Games are independent."""
    if picks.empty:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 1]))
    vectors = _pnl_vectors(pnl)
    total = np.zeros(cfg.n_model_samples, dtype=float)
    for game_id in sorted(set(picks["game_id"].map(_id_key))):
        game_picks = picks.loc[picks["game_id"].map(_id_key) == game_id]
        shared = None
        columns = []
        for record in game_picks.itertuples(index=False):
            series = vectors.get((game_id, str(record.cand_id)))
            if series is None:
                raise ValueError(f"missing P&L for {record.cand_id}")
            if shared is None:
                shared = series.index
            else:
                shared = shared.intersection(series.index)
            columns.append(series)
        if shared is None or len(shared) < 1:
            raise ValueError(f"game {game_id} has no aligned draws")
        matrix = np.column_stack(
            [column.reindex(shared).to_numpy(dtype=float) * float(stake) for column, stake in zip(columns, game_picks["stake"], strict=True)]
        )
        drawn = rng.integers(0, matrix.shape[0], size=cfg.n_model_samples)
        total += matrix[drawn].sum(axis=1)
    return (
        float(total.mean()),
        float(np.mean(total < 0.0)),
        float(np.quantile(total, 0.05, method="linear")),
    )


def _stress_sides(picks: pd.DataFrame, delta: float) -> tuple[float, float]:
    shift = float(delta)

    def portfolio(sign: float) -> float:
        total = 0.0
        for record in picks.itertuples(index=False):
            push = float(record.p_push)
            bump = -shift if record.side == "over" else shift
            p_win = float(record.p_win) + sign * bump
            p_win = min(max(p_win, 0.0), 1.0 - push)
            p_loss = 1.0 - p_win - push
            ev = p_win * (float(record.price) - 1.0) - p_loss
            total += float(record.stake) * ev
        return float(total)

    return portfolio(1.0), portfolio(-1.0)


def _stress_season(picks: pd.DataFrame, cfg: SelectConfig) -> dict[str, float]:
    """Independent market outcomes each day. This is not the joint model."""
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 2]))
    start = 1.0 if cfg.bankroll is None else float(cfg.bankroll)
    wealth = np.full(cfg.n_season_paths, start, dtype=float)
    peak = wealth.copy()
    max_dd = np.zeros(cfg.n_season_paths, dtype=float)
    stakes = picks["stake"].to_numpy(dtype=float)
    p_win = (picks["p_mkt_win"].to_numpy(dtype=float) * (1.0 - picks["p_push"].to_numpy(dtype=float)))
    p_push = picks["p_push"].to_numpy(dtype=float)
    net = picks["price"].to_numpy(dtype=float) - 1.0
    for _ in range(cfg.n_days):
        uniforms = rng.random((cfg.n_season_paths, len(picks)))
        unit = np.where(uniforms < p_win, net, np.where(uniforms < p_win + p_push, 0.0, -1.0))
        wealth = wealth + (unit * stakes).sum(axis=1)
        peak = np.maximum(peak, wealth)
        drawdown = np.where(peak > 0.0, (peak - wealth) / peak, 0.0)
        max_dd = np.maximum(max_dd, drawdown)
    return {
        "median": float(np.median(max_dd)),
        "p95": float(np.quantile(max_dd, 0.95, method="linear")),
        "p_gt": float(np.mean(max_dd > cfg.dd_season_limit)),
    }


def _log_rows(
    book: pd.DataFrame,
    *,
    decision_ts,
    model_version_text: str,
    seed: int,
    multiplier: float,
    digest: str,
) -> list[dict[str, object]]:
    rows = []
    ordered = book.sort_values("cand_id", kind="mergesort")
    for record in ordered.itertuples(index=False):
        ev = None if _blank(record.ev) else float(record.ev)
        rows.append(
            {
                "game_id": _id_key(record.game_id),
                "player_id": _id_key(record.player_id),
                "stat": str(record.stat),
                "line": float(record.line),
                "side": str(record.side),
                "price": float(record.price_american),
                "book": str(record.book),
                "snapshot_ts": record.snapshot_ts,
                "decision_ts": decision_ts,
                "model_version": model_version_text,
                "seed": int(seed),
                "sim_p_over": float(record.p_over),
                "sim_p_push": float(record.p_push),
                "mc_se": float(record.mc_se),
                "edge": 0.0 if ev is None else ev,
                "cand_id": str(record.cand_id),
                "team_id": _id_key(record.team_id),
                "selected": 1 if bool(record.selected) else 0,
                "reject_reason": None if _blank(record.reject_reason) else str(record.reject_reason),
                "p_win_model": None if _blank(record.p_win_model) else float(record.p_win_model),
                "p_win": None if _blank(record.p_win) else float(record.p_win),
                "p_mkt_win": None if _blank(record.p_mkt_win) else float(record.p_mkt_win),
                "ev": ev,
                "ev_lcb": None if _blank(record.ev_lcb) else float(record.ev_lcb),
                "kill_switch_multiplier": float(multiplier),
                "config_hash": digest,
                "stake_fraction": float(record.stake),
            }
        )
    return rows


def _render(
    *,
    picks: pd.DataFrame,
    book: pd.DataFrame,
    cfg: SelectConfig,
    switch: dict[str, object],
    stress: dict[str, float],
    n_qualified: int,
    line_source: str,
    draw_source: str,
    availability,
    warnings_list: list[str],
    notes: list[str],
    identity: str,
    digest: str,
) -> str:
    total = 0.0 if picks.empty else float(picks["stake"].sum())
    lines = [
        *_card_lines(picks),
        (
            f"picks {len(picks)} of {cfg.n_picks}  qualified {n_qualified}  "
            f"total_stake {_fmt(total)}"
        ),
        f"line_source {line_source}",
        f"draw_source {draw_source}",
        "availability " + ("not_provided" if availability is None else "provided"),
        "kill_switch " + _fmt(switch["multiplier"]) + "  " + (
            "; ".join(switch["reasons"]) if switch["reasons"] else "none"
        ),
        (
            "stress_model mean "
            f"{_fmt(stress['model_mean'])}  P(pnl < 0) {_fmt(stress['model_p_losing_day'])}  "
            f"p05 {_fmt(stress['model_p05'])}"
        ),
        f"stress_market {_fmt(stress['market_ev'])}",
        (
            "stress_side overs_down "
            f"{_fmt(stress['side_overs_down'])}  overs_up {_fmt(stress['side_overs_up'])}"
        ),
        (
            "stress_season median_max_dd "
            f"{_fmt(stress['season_median_max_drawdown'])}  "
            f"p95 {_fmt(stress['season_p95_max_drawdown'])}  "
            f"P(dd > {cfg.dd_season_limit}) {_fmt(stress['season_p_drawdown_gt_20'])}"
        ),
        "exposure " + _exposure(picks),
        f"model_version {identity}",
        f"config_hash {digest}",
    ]
    if draw_source != "stage4":
        lines.append(
            "label probabilities are not the saved Stage 4 joint draws"
        )
    if line_source == "proxy_line":
        lines.append("label prices are proxy_line, not a logged book price")
    for note in notes:
        lines.append(f"note {note}")
    for message in sorted(set(warnings_list)):
        lines.append(f"warning {message}")
    lines.append("config")
    for name in sorted(asdict(cfg)):
        lines.append(f"{name}: {getattr(cfg, name)}")
    rejected = book.loc[~book["selected"].astype(bool)]
    if not rejected.empty:
        counts = rejected["reject_reason"].fillna("selected_blocked").value_counts()
        parts = [f"{reason}={int(count)}" for reason, count in sorted(counts.items(), key=lambda item: str(item[0]))]
        lines.append("rejects " + " ".join(parts))
    return "\n".join(lines) + "\n"


def _card_lines(picks: pd.DataFrame) -> list[str]:
    """The selected bets, one line each, in stake order."""
    if picks.empty:
        return ["card  empty"]
    lines = ["card"]
    for number, record in enumerate(picks.to_dict(orient="records"), start=1):
        name = record.get("player_name")
        team = record.get("team_abbreviation")
        who = str(record.get("player_id"))
        if not _blank(name):
            who = str(name)
            if not _blank(team):
                who = f"{who} {team}"
        lines.append(
            f"{number:>2}  {who}  {record['stat']} {record['side']} {_fmt(record['line'])}  "
            f"price {_fmt(record['price'])}  model {float(record['p_win_model']):.3f}  "
            f"shrunk {float(record['p_win']):.3f}  ev_lcb {float(record['ev_lcb']):.3f}  "
            f"stake {_fmt(record['stake'])}"
        )
    return lines


def _exposure(picks: pd.DataFrame) -> str:
    if picks.empty:
        return "games 0 teams 0"
    def packed(column: str) -> str:
        counts = picks.groupby(column, sort=True).size()
        body = ",".join(f"{key}:{int(value)}" for key, value in counts.items())
        return f"{column}[{body}]"
    return " ".join(packed(column) for column in ("game_id", "team_id", "stat", "side"))


def _screen_record(record: dict, decision: datetime, outs: set[str], cfg: SelectConfig):
    game_id = _id_key(record.get("game_id"))
    player_id = _id_key(record.get("player_id"))
    team_id = _id_key(record.get("team_id"))
    stat = str(record.get("stat"))
    line = _as_line(record.get("line"))
    book = str(record.get("book", "")).strip()
    over = _side_quote(record, "over")
    under = _side_quote(record, "under")
    available = [side for side in (over, under) if side is not None]
    one_sided = bool(record.get("one_sided", False)) or over is None or under is None
    reason = None
    if book != cfg.book:
        reason = "wrong_book"
    elif one_sided:
        reason = "one_sided"
    else:
        snapshot = record.get("snapshot_ts")
        if _blank(snapshot):
            reason = "missing_snapshot"
        else:
            stamped = _utc(snapshot, "snapshot_ts")
            if stamped > decision:
                reason = "price_after_decision"
            else:
                age_min = (decision - stamped).total_seconds() / 60.0
                if age_min > cfg.max_price_age_min:
                    reason = "stale_price"
                elif player_id in outs:
                    reason = "player_out"
    if not available:
        available = [_empty_side(record, "over", game_id, player_id, team_id, stat, line, book)]
    sides = []
    for quote in available:
        sides.append(
            _candidate_row(
                record,
                quote,
                game_id=game_id,
                player_id=player_id,
                team_id=team_id,
                stat=stat,
                line=line,
                book=book,
            )
        )
    return reason, sides


def _candidate_row(record, quote, *, game_id, player_id, team_id, stat, line, book) -> dict[str, object]:
    side = quote["side"]
    p_over = _maybe_float(record.get("p_over"))
    p_under = _maybe_float(record.get("p_under"))
    p_push = _maybe_float(record.get("p_push"))
    if p_push is None:
        p_push = 0.0
    p_win_model = p_over if side == "over" else p_under
    return {
        "cand_id": f"{game_id}|{player_id}|{stat}|{_line_key(line)}|{side}",
        "game_id": game_id,
        "team_id": team_id,
        "player_id": player_id,
        "stat": stat,
        "side": side,
        "line": line,
        "price": quote["price"],
        "price_american": quote["american"],
        "book": book,
        "snapshot_ts": record.get("snapshot_ts"),
        "p_over": p_over if p_over is not None else np.nan,
        "p_under": p_under if p_under is not None else np.nan,
        "p_push": p_push,
        "mc_se": _maybe_float(record.get("mc_se")),
        "p_win_model": p_win_model if p_win_model is not None else np.nan,
        "p_mkt_win": quote["implied"] if quote["implied"] is not None else np.nan,
        "p_win": np.nan,
        "p_loss": np.nan,
        "ev": np.nan,
        "ev_lcb": np.nan,
        "selected": False,
        "stake": 0.0,
        "player_name": record.get("player_name"),
        "team_abbreviation": record.get("team_abbreviation"),
    }


def _empty_side(record, side, game_id, player_id, team_id, stat, line, book) -> dict:
    return {"side": side, "price": np.nan, "american": np.nan, "implied": None}


def _side_quote(record: dict, side: str) -> dict | None:
    decimal_key = "decimal_over" if side == "over" else "decimal_under"
    american_key = "over_american" if side == "over" else "under_american"
    implied_key = "p_implied_over" if side == "over" else "p_implied_under"
    american = record.get(american_key)
    decimal = record.get(decimal_key)
    if _blank(decimal) and not _blank(american):
        decimal = american_to_decimal(american)
    elif not _blank(decimal) and _blank(american):
        american = decimal_to_american(float(decimal))
    if _blank(decimal) or _blank(american):
        return None
    implied = record.get(implied_key)
    return {
        "side": side,
        "price": float(decimal),
        "american": float(american),
        "implied": None if _blank(implied) else float(implied),
    }


def _out_players(availability: pd.DataFrame | None, decision_ts) -> set[str]:
    if availability is None or availability.empty:
        return set()
    frame = availability.copy()
    frame["player_id"] = frame["player_id"].map(_id_key)
    frame["_as_of"] = [_utc(value, "as_of") for value in frame["as_of"]]
    decision = _utc(decision_ts, "decision_ts")
    frame = frame.loc[frame["_as_of"] <= decision]
    if frame.empty:
        return set()
    frame = frame.sort_values(["_as_of"], kind="mergesort")
    latest = frame.groupby("player_id", sort=False).tail(1)
    outs = set()
    for record in latest.itertuples(index=False):
        if str(record.status).strip().casefold() == "out":
            outs.add(str(record.player_id))
    return outs


def _pnl_vectors(pnl: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    vectors: dict[tuple[str, str], pd.Series] = {}
    if pnl is None or pnl.empty:
        return vectors
    table = pnl.copy()
    table["game_id"] = table["game_id"].map(_id_key)
    for (game_id, cand_id), part in table.groupby(["game_id", "cand_id"], sort=False):
        series = part.drop_duplicates("draw_id").set_index("draw_id")["pnl"].astype(float)
        series = series.sort_index()
        vectors[(str(game_id), str(cand_id))] = series
    return vectors


def _correlation_block(
    cand_id: str,
    game_id: str,
    chosen_ids: list[str],
    vectors: dict[tuple[str, str], pd.Series],
    cfg: SelectConfig,
    warned: set[str],
    noted: list[str],
) -> str | None:
    left = vectors.get((game_id, cand_id))
    if left is None:
        return "no_pnl"
    for other in chosen_ids:
        right = vectors.get((game_id, other))
        if right is None:
            return "no_pnl"
        corr = _pearson(left, right, cand_id, other, warned, noted)
        if cfg.reject_positive_only:
            if corr > cfg.max_abs_corr:
                return "max_abs_corr"
        elif abs(corr) > cfg.max_abs_corr:
            return "max_abs_corr"
    return None


def _pearson(left: pd.Series, right: pd.Series, left_id: str, right_id: str, warned: set[str], noted: list[str]) -> float:
    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        _warn_once(
            f"correlation for {left_id} needs two aligned draws; treated as 0",
            left_id,
            warned,
            noted,
        )
        return 0.0
    x = aligned["left"].to_numpy(dtype=float)
    y = aligned["right"].to_numpy(dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    sum_xx = float(np.dot(x, x))
    sum_yy = float(np.dot(y, y))
    if sum_xx == 0.0 or sum_yy == 0.0:
        quiet = left_id if sum_xx == 0.0 else right_id
        _warn_once(
            f"zero variance P&L vector for {quiet}; correlation treated as 0",
            quiet,
            warned,
            noted,
        )
        return 0.0
    value = float(np.dot(x, y) / math.sqrt(sum_xx * sum_yy))
    if not math.isfinite(value):
        _warn_once(
            f"undefined correlation for {left_id}; treated as 0",
            left_id,
            warned,
            noted,
        )
        return 0.0
    return value


def _warn_once(message: str, key: str, warned: set[str], noted: list[str]) -> None:
    if key in warned:
        return
    warned.add(key)
    noted.append(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _current_drawdown(rows: list[dict], cfg: SelectConfig) -> float:
    wealth = 1.0 if cfg.bankroll is None else float(cfg.bankroll)
    peak = wealth
    for row in rows:
        flag = row["stake_or_paper_flag"]
        if flag == "paper" or row["actual"] is None:
            continue
        stake = float(flag)
        unit = _unit_profit(
            str(row["side"]),
            float(row["line"]),
            float(row["actual"]),
            float(row["price"]),
        )
        wealth += stake * unit
        peak = max(peak, wealth)
    if peak <= 0:
        return 0.0
    return (peak - wealth) / peak


def _recent_clv(rows: list[dict], window: int) -> tuple[float | None, int]:
    closes = [
        row
        for row in rows
        if row["stake_or_paper_flag"] != "paper"
        and row["close_american"] is not None
        and row["close_line"] is not None
    ]
    if len(closes) < window:
        return None, len(closes)
    tail = closes[-window:]
    moves = [
        _raw_implied(float(row["close_american"])) - _raw_implied(float(row["price"]))
        for row in tail
    ]
    return float(sum(moves) / len(moves)), len(tail)


def _calibration_mae(rows: list[dict]) -> tuple[float | None, int]:
    settled = [row for row in rows if row["actual"] is not None]
    if not settled:
        return None, 0
    bins: dict[int, list[tuple[float, float]]] = {index: [] for index in range(10)}
    for row in settled:
        probability = float(row["sim_p_over"])
        index = int(math.floor(probability * 10 + 1e-9))
        if index >= 10:
            index = 9
        if index < 0:
            raise ValueError("sim_p_over is outside [0, 1]")
        outcome = 1.0 if float(row["actual"]) > float(row["line"]) else 0.0
        bins[index].append((probability, outcome))
    gap = 0.0
    for members in bins.values():
        if not members:
            continue
        mean_p = sum(item[0] for item in members) / len(members)
        rate = sum(item[1] for item in members) / len(members)
        gap += len(members) * abs(mean_p - rate)
    return gap / len(settled), len(settled)


def _unit_profit(side: str, line: float, actual: float, american: float) -> float:
    """Profit per 1 unit at an American price. Same settlement as the weekly report."""
    if actual == line:
        return 0.0
    won = (side == "over" and actual > line) or (side == "under" and actual < line)
    if not won:
        return -1.0
    if american < 0:
        return 100.0 / abs(american)
    return american / 100.0


def _raw_implied(american: float) -> float:
    return 1.0 / american_to_decimal(american)


def american_to_decimal(odds) -> float:
    number = _as_american(odds)
    if number < 0:
        return 1.0 + 100.0 / abs(number)
    return 1.0 + number / 100.0


def decimal_to_american(decimal: float) -> float:
    number = _require_positive(decimal, "price")
    if number <= 1.0:
        raise ValueError("decimal odds must be greater than 1")
    if number >= 2.0:
        return (number - 1.0) * 100.0
    return -100.0 / (number - 1.0)


def _stake_units(fraction: float, cfg: SelectConfig) -> float:
    capped = min(max(float(fraction), 0.0), float(cfg.max_stake))
    if cfg.bankroll is None:
        return capped
    return capped * float(cfg.bankroll)


def _total_cap(cfg: SelectConfig) -> float:
    if cfg.bankroll is None:
        return float(cfg.max_total_stake)
    return float(cfg.max_total_stake) * float(cfg.bankroll)


def _stat_values(player: pd.DataFrame, stat: str) -> np.ndarray:
    if stat in _COMBOS:
        columns = _COMBOS[stat]
        missing = [column for column in columns if column not in player.columns]
        if missing:
            raise ValueError(f"draws are missing {missing} for {stat}")
        data = player.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
        if data.isna().any().any():
            raise ValueError(f"stat {stat} has missing values")
        return data.sum(axis=1).to_numpy(dtype=float)
    if stat not in player.columns:
        raise ValueError(f"draws are missing {stat}")
    data = pd.to_numeric(player[stat], errors="coerce")
    if data.isna().any():
        raise ValueError(f"stat {stat} has missing values")
    return data.to_numpy(dtype=float)


def _props_root(props_dir: str) -> Path:
    folder = Path(props_dir)
    if folder.name == "nba" and folder.parent.name in _BOOKS:
        return folder.parent.parent
    return folder


def _latest_book_file(folder: Path, pattern: str, decision_ts):
    if not folder.is_dir():
        raise FileNotFoundError(f"no scrape folder {folder}")
    decision = _utc(decision_ts, "decision_ts")
    best = None
    from src.scrapers.snapshot_io import read_snapshot, snapshot_paths

    for path in snapshot_paths(folder, pattern):
        payload = read_snapshot(path)
        fetched = _utc(payload.get("fetched_at"), "fetched_at")
        if fetched <= decision and (best is None or fetched > best[0]):
            best = (fetched, path, payload)
    if best is None:
        raise FileNotFoundError(f"no {pattern} at or before {decision.isoformat()} in {folder}")
    return best


def _quotes_from_picks(payload: dict, fetched: datetime, book: str) -> tuple[pd.DataFrame, int]:
    grouped: dict[tuple, dict] = {}
    skipped = 0
    for pick in payload.get("picks") or []:
        stat = _STAT_MAP.get(str(pick.get("stat_name", "")).strip())
        side = str(pick.get("choice", "")).strip().lower()
        if stat is None or side not in {"over", "under"}:
            skipped += 1
            continue
        try:
            away, home = _split_event(pick.get("event_name"))
            line = float(pick["stat_value"])
        except (TypeError, ValueError):
            skipped += 1
            continue
        key = (away, home, str(pick.get("full_name")), stat, line)
        grouped.setdefault(key, {"away": away, "home": home, "player": pick.get("full_name"), "stat": stat, "line": line})
        grouped[key][side] = pick
    return _rows_from_groups(grouped, fetched, book), skipped


def _quotes_from_games(payload: dict, fetched: datetime, book: str) -> tuple[pd.DataFrame, int]:
    rows = []
    skipped = 0
    for game in payload.get("games") or []:
        try:
            away, home = _split_event(game.get("name"))
        except ValueError:
            skipped += len(game.get("props") or [])
            continue
        grouped: dict[tuple, list] = {}
        for prop in game.get("props") or []:
            stat = _STAT_MAP.get(str(prop.get("stat", "")).strip())
            over, under = _american_side(prop.get("over")), _american_side(prop.get("under"))
            if stat is None or over is None or under is None:
                skipped += 1
                continue
            try:
                line = float(prop["line"])
            except (TypeError, ValueError):
                skipped += 1
                continue
            grouped.setdefault((str(prop.get("player")), stat), []).append(
                {"player": prop.get("player"), "stat": stat, "line": line, "over": over, "under": under, "is_main": bool(prop.get("is_main"))}
            )
        for options in grouped.values():
            chosen = _choose_line(options)
            rows.append(
                {
                    "game_id": f"{away}@{home}",
                    "player": chosen["player"],
                    "stat": chosen["stat"],
                    "line": chosen["line"],
                    "decimal_over": None,
                    "decimal_under": None,
                    "over_american": chosen["over"],
                    "under_american": chosen["under"],
                    "book": book,
                    "snapshot_ts": fetched,
                    "participants": [away, home],
                }
            )
    return pd.DataFrame(rows), skipped


def _rows_from_groups(grouped: dict, fetched: datetime, book: str) -> pd.DataFrame:
    rows = []
    for group in grouped.values():
        over = group.get("over")
        under = group.get("under")
        if over is None or under is None:
            continue
        away, home = group["away"], group["home"]
        rows.append(
            {
                "game_id": f"{away}@{home}",
                "player": group["player"],
                "stat": group["stat"],
                "line": group["line"],
                "decimal_over": over.get("decimal_price"),
                "decimal_under": under.get("decimal_price"),
                "over_american": over.get("american_price"),
                "under_american": under.get("american_price"),
                "book": book,
                "snapshot_ts": fetched,
                "participants": [away, home],
            }
        )
    return pd.DataFrame(rows)


def _choose_line(options: list[dict]) -> dict:
    mains = [option for option in options if option["is_main"]]
    pool = mains or options
    return min(pool, key=lambda option: _distance_from_even(option["over"], option["under"]))


def _distance_from_even(over: float, under: float) -> float:
    raw_over = 1.0 / american_to_decimal(over)
    raw_under = 1.0 / american_to_decimal(under)
    return abs(raw_over / (raw_over + raw_under) - 0.5)


def _american_side(side) -> float | None:
    if not isinstance(side, dict) or side.get("american") is None:
        return None
    try:
        number = float(side["american"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or abs(number) < 100:
        return None
    return number


def _split_event(label) -> tuple[str, str]:
    text = str(label or "")
    for separator in (" @ ", " at "):
        if separator in text:
            away, home = text.split(separator, 1)
            return away.strip(), home.strip()
    raise ValueError(f"cannot read the two teams in {label}")


def _pinnacle_matchups(cfg: SelectConfig, slate_date: str, decision_ts) -> dict[frozenset[str], str]:
    folder = _props_root(cfg.props_dir) / "pinnacle" / "nba"
    try:
        _fetched, _path, payload = _latest_book_file(
            folder, f"pinnacle_nba_{slate_date}_*_props.json", decision_ts
        )
    except FileNotFoundError:
        return {}
    index: dict[frozenset[str], str] = {}
    for game in payload.get("games") or []:
        names = []
        for name in game.get("participants") or []:
            abbr = _TEAM_ABBR.get(_name_key(name))
            if abbr:
                names.append(abbr)
        if len(set(names)) == 2:
            index[frozenset(names)] = str(game.get("matchup_id"))
    return index


def _assign_matchup_ids(quotes: pd.DataFrame, index: dict[frozenset[str], str]):
    if quotes.empty:
        return quotes, 0, 0
    mapped = 0
    missed = 0
    game_ids = []
    for participants in quotes["participants"]:
        names = []
        for name in participants:
            abbr = _TEAM_ABBR.get(_name_key(name))
            if abbr:
                names.append(abbr)
        matchup = index.get(frozenset(names)) if len(set(names)) == 2 else None
        if matchup is None:
            missed += 1
            game_ids.append(None)
        else:
            mapped += 1
            game_ids.append(matchup)
    out = quotes.copy()
    out["game_id"] = game_ids
    out = out.loc[out["game_id"].notna()].copy()
    return out, mapped, missed


def _latest_props_file(props_dir: str, slate_date: str, decision_ts):
    folder = Path(props_dir)
    decision = _utc(decision_ts, "decision_ts")
    best = None
    from src.scrapers.snapshot_io import read_snapshot, snapshot_paths

    for path in snapshot_paths(folder, f"pinnacle_nba_{slate_date}_*_props.json"):
        payload = read_snapshot(path)
        fetched = _utc(payload.get("fetched_at"), "fetched_at")
        if fetched <= decision and (best is None or fetched > best[0]):
            best = (fetched, path, payload)
    if best is None:
        raise FileNotFoundError(
            f"no pinnacle props for {slate_date} at or before {decision.isoformat()}"
        )
    return best


def _quotes_from_payload(payload: dict, fetched: datetime, book: str) -> tuple[pd.DataFrame, int]:
    rows = []
    skipped = 0
    for game in payload.get("games") or []:
        game_id = str(game.get("matchup_id"))
        participants = list(game.get("participants") or [])
        for prop in game.get("props") or []:
            stat = _STAT_MAP.get(str(prop.get("stat", "")).strip())
            if stat is None:
                skipped += 1
                continue
            rows.append(
                {
                    "game_id": game_id,
                    "player": prop.get("player"),
                    "stat": stat,
                    "line": float(prop["line"]),
                    "decimal_over": prop.get("decimal_over"),
                    "decimal_under": prop.get("decimal_under"),
                    "over_american": prop.get("american_over"),
                    "under_american": prop.get("american_under"),
                    "book": book,
                    "snapshot_ts": fetched,
                    "participants": participants,
                }
            )
    return pd.DataFrame(rows), skipped


def _attach_roster(quotes: pd.DataFrame, roster_path: str, slate_date: str) -> tuple[pd.DataFrame, list[str]]:
    if quotes.empty:
        return quotes, []
    roster = pd.read_parquet(
        roster_path,
        columns=["game_date", "player_id", "player_name", "team_id", "team_abbreviation"],
    )
    roster["game_date"] = pd.to_datetime(roster["game_date"])
    prior = roster.loc[roster["game_date"] < pd.Timestamp(slate_date)].copy()
    prior["name_key"] = prior["player_name"].map(_name_key)
    prior = prior.sort_values(["game_date", "player_id"], kind="mergesort")
    latest = prior.groupby("name_key", sort=False).tail(1).set_index("name_key")
    abbr_to_team = (
        roster.dropna(subset=["team_abbreviation"])
        .assign(abbr=lambda frame: frame["team_abbreviation"].str.upper())
        .drop_duplicates("abbr")
        .set_index("abbr")["team_id"]
    )
    abbr_to_team = {str(key): _id_key(value) for key, value in abbr_to_team.items()}
    kept = []
    unmatched = []
    for record in quotes.to_dict(orient="records"):
        game_teams = set()
        for name in record["participants"]:
            abbr = _TEAM_ABBR.get(_name_key(name))
            if abbr and abbr in abbr_to_team:
                game_teams.add(abbr_to_team[abbr])
        player = _lookup_player(record.get("player"), latest)
        if player is None or not game_teams:
            unmatched.append(str(record.get("player")))
            continue
        team_id = _id_key(player["team_id"])
        if team_id not in game_teams:
            unmatched.append(str(record.get("player")))
            continue
        record["player_id"] = _id_key(player["player_id"])
        record["team_id"] = team_id
        record["player_name"] = str(player["player_name"])
        abbreviation = player["team_abbreviation"]
        record["team_abbreviation"] = "" if _blank(abbreviation) else str(abbreviation)
        record.pop("participants", None)
        record.pop("player", None)
        kept.append(record)
    return pd.DataFrame(kept), unmatched


def _load_evaluate_props():
    import importlib
    import sys

    folder = Path(__file__).resolve().parents[1] / "04_props"
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return importlib.import_module("props").evaluate_props


def _read_table(path: str) -> pd.DataFrame:
    destination = Path(path)
    if destination.suffix == ".csv":
        return pd.read_csv(destination)
    return pd.read_parquet(destination)


def _row_factory(connection):
    import sqlite3

    return sqlite3.Row


def _net_odds(price) -> float:
    decimal = _require_positive(price, "price")
    if decimal <= 1.0:
        raise ValueError("decimal odds must be greater than 1")
    return decimal - 1.0


def _is_whole(line: float) -> bool:
    return float(line).is_integer()


def _line_key(line) -> str:
    return format(float(line), ".10g")


def _id_key(value) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"id is missing or invalid: {value!r}")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("id must be finite")
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    if not text:
        raise ValueError("id must be non-empty")
    return text


# Trailing tokens only. "Jrue" stays, because the suffix is not the last word.
_NAME_SUFFIXES = frozenset(
    {"jr", "sr", "junior", "senior", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
)


def _name_key(value) -> str:
    """Lowercase, strip accents and punctuation, and drop a trailing suffix."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    tokens = [character for character in text.casefold() if character.isalnum() or character.isspace()]
    parts = "".join(tokens).split()
    while len(parts) > 1 and parts[-1] in _NAME_SUFFIXES:
        parts.pop()
    return " ".join(parts)


def _lookup_player(name, latest: pd.DataFrame):
    """Roster row for a book name. A longer spelling counts only when it is unique.

    An accent fold handles Jokić and Dončić. A trailing extra surname handles
    González Peña. A longer first name handles Alexandre against Alex, and
    only when no second roster player fits the same tokens.
    """
    key = _name_key(name)
    if key in latest.index:
        row = latest.loc[key]
        return row.iloc[-1] if isinstance(row, pd.DataFrame) else row
    tokens = key.split()
    if len(tokens) < 2:
        return None
    found = []
    for roster_key in latest.index.unique():
        parts = str(roster_key).split()
        if len(parts) < 2 or not _name_fits(tokens, parts):
            continue
        found.append(roster_key)
    if len(found) != 1:
        return None
    row = latest.loc[found[0]]
    return row.iloc[-1] if isinstance(row, pd.DataFrame) else row


def _name_fits(book: list[str], roster: list[str]) -> bool:
    book_first, roster_first = book[0], roster[0]
    shorter, longer = sorted((book_first, roster_first), key=len)
    first_ok = shorter == longer or (len(shorter) >= 4 and longer.startswith(shorter))
    if not first_ok:
        return False
    book_rest, roster_rest = book[1:], roster[1:]
    if len(book_rest) >= len(roster_rest):
        return book_rest[: len(roster_rest)] == roster_rest
    return roster_rest[: len(book_rest)] == book_rest


def _utc(value, field: str) -> datetime:
    return datetime.fromisoformat(to_utc_iso(value, field))


def _blank(value) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    return False


def _maybe_float(value) -> float | None:
    if _blank(value):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _fmt(value) -> str:
    return format(float(value), ".10g")


def _as_line(line) -> float:
    if isinstance(line, bool) or line is None:
        raise ValueError("line must be a finite number")
    number = float(line)
    if not math.isfinite(number):
        raise ValueError("line must be a finite number")
    return number


def _as_american(odds) -> float:
    if isinstance(odds, bool) or odds is None:
        raise ValueError("American odds must have absolute value at least 100")
    number = float(odds)
    if not math.isfinite(number) or abs(number) < 100:
        raise ValueError("American odds must have absolute value at least 100")
    return number


def _as_prob(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be in [0, 1]")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return number


def _require_text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_nonnegative(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


def _require_positive(value, name: str) -> float:
    number = _require_nonnegative(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive int")
    return int(value)


def _require_unit(value, name: str, *, allow_ends: bool) -> float:
    number = float(value)
    if allow_ends:
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return number
    if not math.isfinite(number) or number <= 0.0 or number > 1.0:
        raise ValueError(f"{name} must be in (0, 1]")
    return number


if __name__ == "__main__":
    raise SystemExit(main())
