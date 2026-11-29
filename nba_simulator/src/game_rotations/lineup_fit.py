"""Historical lineup profiles, bundles, and reconstruction checks.

A team-game that does not cover the clock with five distinct players is
logged and dropped. It is not repaired. Within-game margin is used only
when the caller supplies it. ``team_margin`` is the final score and is ignored.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from game_rotations.checks import _player_key
from game_rotations.lineup_margin import (
    fit_margin_curve,
    reporting_margin_bins,
)
from game_rotations.lineup_shrink import (
    game_weight,
    hierarchical_rate,
    information_class,
    prior_weight,
)
from game_rotations.lineup_types import (
    CLOSING_WINDOW,
    FEATURE_VERSION,
    FOUL_OUT,
    INFORMATION_MULTIPLIER,
    MARGIN_GRIDS,
    MARGIN_KNOTS,
    MIN_MARGIN_TEAM_GAMES,
    MIN_SPLINE_TRIALS,
    PERIOD_FOUL_LINE,
    PROFILE_HALF_LIFE_DAYS,
    REPORTING_BINS,
    REST_MINUTES,
    SHRINKAGE_GRID,
    TIME_KNOTS,
    LineupModel,
    LineupProfile,
    MarginBins,
    MarginCurve,
    PlayerRotationProfile,
    SubstitutionBundle,
)
from game_rotations.participation_table import (
    build_participation_table,
    index_participation,
)

logger = logging.getLogger("game_rotations.lineup")

_REQUIRED = (
    "game_id",
    "game_date",
    "team_id",
    "period",
    "start_min",
    "end_min",
    "players",
    "n_ot",
    "game_minutes",
    "validated",
)
_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def definition_hash() -> str:
    """Hash of the cuts and rules a cached model is allowed to assume."""

    payload = {
        "version": FEATURE_VERSION,
        "grids": MARGIN_GRIDS,
        "reporting_bins": REPORTING_BINS,
        "margin_knots": MARGIN_KNOTS,
        "time_knots": TIME_KNOTS,
        "min_margin_team_games": MIN_MARGIN_TEAM_GAMES,
        "min_spline_trials": MIN_SPLINE_TRIALS,
        "half_life_days": PROFILE_HALF_LIFE_DAYS,
        "shrinkage_grid": SHRINKAGE_GRID,
        "information_multiplier": INFORMATION_MULTIPLIER,
        "foul_out": FOUL_OUT,
        "rest_minutes": REST_MINUTES,
        "closing_window": CLOSING_WINDOW,
        "period_foul_line": PERIOD_FOUL_LINE,
        "participation": (
            "eligible=played+healthy_dnp; "
            "inactive_and_unknown_excluded; "
            "minutes_mean=appearance*minutes_given_played"
        ),
        "foul_return": (
            "logistic on pf, period, above_line, margin, time_remaining, role; "
            "period line is a feature; six fouls disqualify"
        ),
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def classify_permanent_exit(
    *,
    ejected: bool,
    fouled_out: bool,
    returned: bool,
    injury_reported: bool,
) -> str:
    """Label a player who left and how sure we are.

    Play-by-play can show that someone did not come back. It cannot show
    that the absence was an injury. That label requires a separate report.
    """

    if ejected:
        return "ejection"
    if fouled_out:
        return "foul_out"
    if injury_reported:
        return "injury"
    if not returned:
        return "unknown_exit"
    return "rotation"


def reconstruction_quality(reconstruction) -> dict:
    """Coverage and minute error for an existing lineup reconstruction.

    A team-game is validated only when every player row on that team is.
    Unvalidated team-games are the ones training must drop.
    """

    comparisons = getattr(reconstruction, "comparisons", None)
    if not isinstance(comparisons, pd.DataFrame) or comparisons.empty:
        raise ValueError("reconstruction has no player comparisons")
    missing = [column for column in ("game_id", "team_id", "validated", "error") if column not in comparisons]
    if missing:
        raise ValueError(f"reconstruction comparisons need {missing[0]}")
    grouped = comparisons.groupby(["game_id", "team_id"], sort=False)["validated"]
    flags = grouped.all()
    team_games = int(flags.shape[0])
    validated = int(flags.sum())
    errors = pd.to_numeric(
        comparisons.loc[comparisons["validated"].astype(bool), "error"],
        errors="coerce",
    ).dropna()
    minute_mae = float(np.mean(np.abs(errors.to_numpy(dtype=float)))) if len(errors) else float("nan")
    issues = getattr(reconstruction, "issues", None)
    counts: dict[str, int] = {}
    if isinstance(issues, pd.DataFrame) and not issues.empty and "reason" in issues:
        counts = {str(key): int(value) for key, value in issues["reason"].value_counts().items()}
    return {
        "team_games": team_games,
        "validated_team_games": validated,
        "coverage": validated / team_games,
        "minute_mae": minute_mae,
        "excluded_team_games": team_games - validated,
        "issue_counts": counts,
    }


def game_state(margin, minutes_left, period, bins: MarginBins, margin_observed: bool) -> str:
    """One label for a minute. Blowouts outrank the closing window."""

    if not margin_observed or margin is None or not np.isfinite(margin):
        return "unspecified"
    if int(period) >= 5:
        return "overtime"
    absolute = abs(float(margin))
    if absolute > bins.moderate:
        return "severe_blowout"
    if absolute > bins.competitive:
        return "moderate_blowout"
    if float(minutes_left) <= CLOSING_WINDOW and absolute <= bins.close:
        return "closing"
    if absolute <= bins.close:
        return "close"
    if float(margin) > 0:
        return "leading"
    if float(margin) < 0:
        return "trailing"
    return "close"


def evaluate_margin_definitions(segments: pd.DataFrame, *, min_ticks: int = 1) -> pd.DataFrame:
    """How cleanly each candidate grid separates minutes with a substitution.

    This is a diagnostic. ``fit_lineup_model`` does not read it. A grid is
    ``selectable`` only when the frame has at least ``MIN_MARGIN_TEAM_GAMES``
    team-games, so a short sample cannot recommend a definition. The
    substitution model is the margin spline. These cuts label reports.
    """

    frame = _require_segments(segments)
    observed = "margin" in frame.columns
    if observed:
        finite = np.isfinite(frame["margin"].astype(float))
        team_games = int(
            frame.loc[finite, ["game_id", "team_id"]].drop_duplicates().shape[0]
        )
    else:
        team_games = 0
    selectable = team_games >= MIN_MARGIN_TEAM_GAMES
    rows = []
    for close, competitive, moderate in MARGIN_GRIDS:
        bins = MarginBins(close, competitive, moderate)
        ticks: dict[str, int] = defaultdict(int)
        subs: dict[str, int] = defaultdict(int)
        for _key, group in _groups(frame):
            previous = None
            for segment in _ordered(group):
                players = _five(segment["players"])
                if players is None or not np.isfinite(segment["margin"]):
                    continue
                state = _margin_bucket(abs(float(segment["margin"])), bins)
                duration = max(int(round(segment["end"] - segment["start"])), 1)
                ticks[state] += duration
                if previous is not None and previous != players:
                    subs[state] += 1
                previous = players
        populated = [state for state, count in ticks.items() if count >= min_ticks]
        if len(populated) < 2:
            separation = 0.0
        else:
            rates = [subs[state] / ticks[state] for state in populated]
            separation = float(max(rates) - min(rates))
        rows.append(
            {
                "close": close,
                "competitive": competitive,
                "moderate": moderate,
                "separation": separation,
                "min_ticks": int(min(ticks.values()) if ticks else 0),
                "team_games": team_games,
                "selectable": bool(selectable and len(populated) >= 2),
            }
        )
    return pd.DataFrame(rows)


def recommended_margin_bins(table: pd.DataFrame) -> MarginBins | None:
    """Diagnostic pick among selectable grids. The fitter does not call this.

    Ties break toward the tighter close cut. A table with no selectable row
    returns none, including every table built from a short sample.
    """

    if not isinstance(table, pd.DataFrame) or table.empty or "selectable" not in table:
        return None
    eligible = table.loc[table["selectable"].astype(bool)]
    if eligible.empty:
        return None
    chosen = eligible.sort_values(
        ["separation", "close"], ascending=[False, True]
    ).iloc[0]
    return MarginBins(
        float(chosen["close"]),
        float(chosen["competitive"]),
        float(chosen["moderate"]),
    )


def compare_shrinkage_strengths(
    segments: pd.DataFrame,
    *,
    validation_start,
    validation_end,
    strengths=SHRINKAGE_GRID,
    participation: pd.DataFrame | None = None,
    half_life_days: float = PROFILE_HALF_LIFE_DAYS,
) -> pd.DataFrame:
    """Score the strength grid on one validation window.

    Training uses games strictly before ``validation_start``. Scoring uses
    games from that instant until ``validation_end``, and nothing after it.
    Do not pass the final holdout as this window. The fitter does not call
    this, and it does not search the margin grids.
    """

    start = pd.Timestamp(validation_start)
    end = pd.Timestamp(validation_end)
    if start >= end:
        raise ValueError("validation_start must be before validation_end")
    checked = tuple(float(value) for value in strengths)
    if not checked or any((not np.isfinite(value) or value <= 0) for value in checked):
        raise ValueError("strengths must be positive finite numbers")
    frame = _require_segments(segments).copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    train = frame.loc[frame["game_date"] < start].copy()
    valid = frame.loc[(frame["game_date"] >= start) & (frame["game_date"] < end)].copy()
    if train.empty:
        raise ValueError("no training rows before validation_start")
    if valid.empty:
        raise ValueError("no validation rows in the window")
    rows = []
    for strength in checked:
        model = fit_lineup_model(
            train,
            as_of=start,
            prior_strength=strength,
            participation=participation,
            half_life_days=half_life_days,
        )
        scored = _score_lineup_window(model, valid, participation)
        rows.append(
            {
                "prior_strength": strength,
                "n_train_team_games": model.n_team_games,
                **scored,
            }
        )
    return pd.DataFrame(rows)


def lineup_events(segments: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed lineup and substitution rows, plus games that were dropped."""

    frame = _require_segments(segments)
    events = []
    issues = []
    observed = "margin" in frame.columns
    bins = reporting_margin_bins()
    for (game_id, team_id), group in _groups(frame):
        reason = _team_game_issue(group)
        if reason is not None:
            issues.append({"game_id": game_id, "team_id": team_id, "reason": reason})
            continue
        previous = None
        for segment in _ordered(group):
            players = _five(segment["players"])
            elapsed = _offset(segment["period"]) + segment["start"]
            margin = float(segment["margin"]) if observed else float("nan")
            if previous is not None and previous != players:
                events.append(
                    {
                        "game_id": game_id,
                        "team_id": team_id,
                        "player_id": "",
                        "period": segment["period"],
                        "elapsed_minutes": elapsed,
                        "event_type": "substitution",
                        "outgoing": tuple(sorted(set(previous) - set(players), key=_player_key)),
                        "incoming": tuple(sorted(set(players) - set(previous), key=_player_key)),
                        "margin": margin,
                        "lineup": players,
                        "source": "observed",
                        "state": game_state(
                            margin,
                            segment["game_minutes"] - elapsed,
                            segment["period"],
                            bins,
                            observed,
                        ),
                    }
                )
            previous = players
    event_frame = pd.DataFrame(events)
    issue_frame = pd.DataFrame(issues, columns=["game_id", "team_id", "reason"])
    return event_frame, issue_frame


def fit_lineup_model(
    segments: pd.DataFrame,
    *,
    as_of=None,
    participation: pd.DataFrame | None = None,
    prior_strength: float = 8.0,
    allow_unseen_lineups: bool = True,
    min_ticks: int = 1,
    half_life_days: float = PROFILE_HALF_LIFE_DAYS,
    historical_regime: bool = False,
) -> LineupModel:
    """Fit team-specific profiles on games strictly before ``as_of``.

    ``participation`` is a roster table or the output of
    ``build_participation_table``. Healthy DNPs stay in the appearance
    denominator. Inactive rows and rows with no status do not. A player who
    is absent from the table is not treated as a DNP. Without the table,
    appearance rates describe players already seen on the floor. Passing no
    ``as_of`` uses every dated row and is not a pregame fit.

    Player rates are pooled toward their team, with a class-specific prior
    strength, and older games are down-weighted by ``half_life_days``. The
    default strength is 8 until ``compare_shrinkage_strengths`` scores the
    grid on a validation window. That comparison is not run here, and it
    must not be pointed at a final holdout.

    Margin bins are the fixed reporting cuts. ``min_ticks`` is accepted so
    older callers keep working; it does not choose a margin definition.
    Substitution risk is the spline in ``margin_curve``. Set
    ``historical_regime`` to key that risk to the reporting labels instead.
    """

    del min_ticks
    if not np.isfinite(prior_strength) or prior_strength <= 0:
        raise ValueError("prior_strength must be a positive finite number")
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError("half_life_days must be a positive finite number")
    frame = _require_segments(segments)
    frame = frame.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    stored_as_of = None if as_of is None else str(as_of)
    if as_of is None:
        logger.warning(
            "fit_lineup_model called without as_of; training includes every dated row"
        )
    else:
        frame = frame.loc[frame["game_date"] < pd.Timestamp(as_of)].copy()
    if frame.empty:
        raise ValueError("no lineup rows remain on or before the as-of date")
    margin_observed = "margin" in frame.columns
    kept = []
    for (game_id, team_id), group in _groups(frame):
        reason = _team_game_issue(group)
        if reason is not None:
            logger.warning(
                "Excluding team-game %s/%s from lineup training: %s",
                game_id,
                team_id,
                reason,
            )
            continue
        kept.append(group)
    if not kept:
        raise ValueError("no reliable team-games remain for lineup training")
    bins = reporting_margin_bins()
    model = _accumulate(
        kept,
        bins=bins,
        margin_observed=margin_observed,
        prior_strength=float(prior_strength),
        as_of=stored_as_of,
        allow_unseen_lineups=bool(allow_unseen_lineups),
        participation=_participation_table(participation, as_of),
        half_life_days=float(half_life_days),
        historical_regime=bool(historical_regime),
    )
    return model


def player_profile(model: LineupModel, team_id, player_id) -> PlayerRotationProfile | None:
    """The profile for this team only. A new team does not inherit the old one."""

    if not isinstance(model, LineupModel):
        raise ValueError("model must be a LineupModel")
    team = _player_key(team_id)
    player = _player_key(player_id)
    for profile in model.players:
        if profile.team_id == team and profile.player_id == player:
            return profile
    return None


def dump_lineup_model(model: LineupModel) -> dict:
    """Plain data for a cache. Load rejects a different feature definition."""

    if not isinstance(model, LineupModel):
        raise ValueError("model must be a LineupModel")
    return json.loads(json.dumps(_as_plain(model)))


def load_lineup_model(payload: dict) -> LineupModel:
    """Rebuild a model, or refuse a cache whose definition has moved."""

    if not isinstance(payload, dict):
        raise ValueError("lineup model payload must be a dict")
    if payload.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"cached lineup model feature version does not match {FEATURE_VERSION}"
        )
    if payload.get("definition_hash") != definition_hash():
        raise ValueError("cached lineup model feature definition does not match")
    try:
        return LineupModel(
            feature_version=FEATURE_VERSION,
            definition_hash=definition_hash(),
            as_of=payload["as_of"],
            prior_strength=float(payload["prior_strength"]),
            margin_bins=MarginBins(**payload["margin_bins"]),
            margin_observed=bool(payload["margin_observed"]),
            n_team_games=int(payload["n_team_games"]),
            data_hash=str(payload["data_hash"]),
            players=tuple(
                PlayerRotationProfile(
                    **{
                        **row,
                        "period_rates": tuple(row["period_rates"]),
                        "stint_quantiles": (
                            None
                            if row["stint_quantiles"] is None
                            else tuple(row["stint_quantiles"])
                        ),
                    }
                )
                for row in payload["players"]
            ),
            lineups=tuple(
                LineupProfile(**{**row, "players": tuple(row["players"])})
                for row in payload["lineups"]
            ),
            bundles=tuple(
                SubstitutionBundle(
                    **{
                        **row,
                        "outgoing": tuple(row["outgoing"]),
                        "incoming": tuple(row["incoming"]),
                    }
                )
                for row in payload["bundles"]
            ),
            state_sub_rates=tuple(
                (str(state), float(rate), int(ticks))
                for state, rate, ticks in payload["state_sub_rates"]
            ),
            timeout_sub_lift=float(payload["timeout_sub_lift"]),
            reg_sub_rate=float(payload["reg_sub_rate"]),
            ot_sub_rate=float(payload["ot_sub_rate"]),
            closing_apply=float(payload["closing_apply"]),
            allow_unseen_lineups=bool(payload["allow_unseen_lineups"]),
            margin_curve=MarginCurve(
                coefficients=tuple(payload["margin_curve"]["coefficients"]),
                fitted=bool(payload["margin_curve"]["fitted"]),
                tick_rate=float(payload["margin_curve"]["tick_rate"]),
            ),
            historical_regime=bool(payload["historical_regime"]),
            half_life_days=float(payload["half_life_days"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("lineup model payload is incomplete") from exc


def score_minutes(actual, draws) -> dict:
    """Minute error and calibration across games, simulations, and players.

    ``actual`` is ``(n_games, n_players)``. ``draws`` is
    ``(n_games, n_sims, n_players)``. MAE averages every draw, so a model
    that is right on average and wild on each draw is still charged.
    """

    observed = np.asarray(actual, dtype=float)
    simulated = np.asarray(draws, dtype=float)
    if simulated.ndim != 3 or observed.shape != (simulated.shape[0], simulated.shape[2]):
        raise ValueError("actual minutes must align with draws on games and players")
    if not np.isfinite(observed).all() or not np.isfinite(simulated).all():
        raise ValueError("minute scores need finite actuals and draws")
    error = simulated - observed[:, None, :]
    quantiles = np.quantile(simulated, _QUANTILES)

    def _brier(threshold: float) -> float:
        outcome = (observed > threshold).astype(float)
        probability = (simulated > threshold).mean(axis=1)
        return float(np.mean((probability - outcome) ** 2))

    appear = (observed > 0).astype(float)
    predicted = np.clip((simulated > 0).mean(axis=1), 1e-6, 1 - 1e-6)
    log_loss = float(
        -np.mean(appear * np.log(predicted) + (1.0 - appear) * np.log(1.0 - predicted))
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "mean_mae": float(np.mean(np.abs(simulated.mean(axis=1) - observed))),
        "mean_std": float(simulated.std(axis=1).mean()),
        "p10": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p90": float(quantiles[4]),
        "brier_appear": _brier(0.0),
        "brier_over_20": _brier(20.0),
        "brier_over_25": _brier(25.0),
        "brier_over_30": _brier(30.0),
        "log_loss_appear": log_loss,
    }


def compare_minute_models(actual, candidates: dict) -> pd.DataFrame:
    """MAE and bias for each candidate draw array, under one actual panel."""

    if not isinstance(candidates, dict) or not candidates:
        raise ValueError("candidates must name at least one draw array")
    rows = []
    for name, draws in candidates.items():
        scored = score_minutes(actual, draws)
        rows.append({"model": str(name), "mae": scored["mae"], "bias": scored["bias"]})
    return pd.DataFrame(rows)


def counting_stat_sensitivity(per_minute, actual_minutes, simulated_mean) -> dict:
    """Scale minute error by a per-minute rate.

    This is not a Layer 4 or Layer 5 backtest. Those layers still have to
    allocate opportunities only to players on the floor. A better minute MAE
    does not by itself calibrate a points prop.
    """

    rate = np.asarray(per_minute, dtype=float)
    actual = np.asarray(actual_minutes, dtype=float)
    simulated = np.asarray(simulated_mean, dtype=float)
    if rate.shape != actual.shape or actual.shape != simulated.shape:
        raise ValueError("counting-stat inputs must share a shape")
    if not np.isfinite(rate).all() or not np.isfinite(actual).all() or not np.isfinite(simulated).all():
        raise ValueError("counting-stat inputs must be finite")
    gap = rate * (simulated - actual)
    return {
        "mae": float(np.mean(np.abs(gap))),
        "bias": float(np.mean(gap)),
        "note": (
            "Linear translation of minute error into a counting stat. "
            "This is not a Layer 4 or Layer 5 backtest; those layers still "
            "have to allocate opportunities only to players on the floor."
        ),
    }


def _accumulate(
    groups,
    *,
    bins,
    margin_observed,
    prior_strength,
    as_of,
    allow_unseen_lineups,
    participation,
    half_life_days,
    historical_regime,
) -> LineupModel:
    players: dict[tuple[str, str], dict] = {}
    lineups: dict[tuple[str, tuple], dict] = {}
    bundles: dict[tuple, int] = defaultdict(int)
    state_subs: dict[str, int] = defaultdict(int)
    state_ticks: dict[str, int] = defaultdict(int)
    reg_subs = 0
    reg_ticks = 0
    ot_subs = 0
    ot_ticks = 0
    closing_lineups = []
    keys = []
    margin_rows = []
    listed = index_participation(participation)
    reference = _reference_date(as_of, groups)

    for group in groups:
        game_id = _player_key(group["game_id"].iloc[0])
        team_id = _player_key(group["team_id"].iloc[0])
        keys.append(f"{game_id}|{team_id}")
        ordered = _ordered(group)
        game_minutes = float(ordered[0]["game_minutes"])
        n_ot = int(ordered[0]["n_ot"])
        opening = _five(ordered[0]["players"])
        if opening is None:
            raise ValueError("validated team-game lost its opening lineup")
        stints = _stints(ordered, game_minutes)
        appeared = set(stints)
        statuses = listed.get((game_id, team_id), {})
        roster_ids = set(appeared) | set(statuses)
        closing_players = set()
        saw_closing = False
        final_closing = None
        previous = None
        for segment in ordered:
            players_on = _five(segment["players"])
            if players_on is None:
                raise ValueError("validated team-game lost a five-player lineup")
            elapsed = _offset(segment["period"]) + segment["start"]
            duration = segment["end"] - segment["start"]
            margin = float(segment["margin"]) if margin_observed else float("nan")
            state = game_state(
                margin,
                game_minutes - elapsed,
                segment["period"],
                bins,
                margin_observed,
            )
            ticks = max(int(round(duration)), 1)
            state_ticks[state] += ticks
            changed = previous is not None and previous != players_on
            if margin_observed and np.isfinite(margin):
                margin_rows.append(
                    (
                        abs(margin),
                        game_minutes - elapsed,
                        1.0 if changed else 0.0,
                        float(ticks),
                    )
                )
            if changed:
                state_subs[state] += 1
                outgoing = tuple(sorted(set(previous) - set(players_on), key=_player_key))
                incoming = tuple(sorted(set(players_on) - set(previous), key=_player_key))
                bundles[(team_id, outgoing, incoming, state)] += 1
            if segment["period"] >= 5:
                ot_ticks += ticks
                if changed:
                    ot_subs += 1
            else:
                reg_ticks += ticks
                if changed:
                    reg_subs += 1
            if state == "closing":
                saw_closing = True
                closing_players.update(players_on)
                final_closing = players_on
            _add_lineup(lineups, team_id, players_on, duration, state, game_id)
            previous = players_on
        if saw_closing and final_closing is not None:
            closing_lineups.append(final_closing)
        ot_game = n_ot > 0
        game_date = pd.Timestamp(group["game_date"].iloc[0])
        for player in roster_ids:
            on_floor = player in appeared
            status = "played" if on_floor else statuses.get(player, "unknown")
            if status not in {"played", "dnp"}:
                continue
            row = players.setdefault((team_id, player), _blank_player())
            pieces = stints.get(player, []) if status == "played" else []
            early = [piece for piece in pieces if piece["end"] < game_minutes - 1e-6]
            period_hits = [0, 0, 0, 0, 0]
            period_trials = [0, 0, 0, 0, 0]
            for period in range(1, 5 + n_ot):
                slot = min(period, 5) - 1
                period_trials[slot] += 1
                if any(_overlaps(piece, period) for piece in pieces):
                    period_hits[slot] += 1
            row["history"].append(
                {
                    "date": game_date,
                    "started": int(player in opening and bool(pieces)),
                    "appeared": int(status == "played"),
                    "minutes": float(
                        sum(piece["end"] - piece["start"] for piece in pieces)
                    ),
                    "lengths": [piece["end"] - piece["start"] for piece in pieces],
                    "rests": [
                        pieces[index + 1]["start"] - pieces[index]["end"]
                        for index in range(len(pieces) - 1)
                    ],
                    "entry": pieces[0]["start"] if pieces else None,
                    "exit": pieces[0]["end"] if pieces else None,
                    "return_hits": max(len(pieces) - 1, 0),
                    "return_trials": len(early),
                    "closing_hits": int(saw_closing and player in closing_players),
                    "closing_trials": int(saw_closing),
                    "ot_hits": int(
                        ot_game
                        and any(
                            _overlaps(piece, period)
                            for period in range(5, 5 + n_ot)
                            for piece in pieces
                        )
                    ),
                    "ot_trials": int(ot_game),
                    "period_hits": period_hits,
                    "period_trials": period_trials,
                    "blowout_minutes": _blowout_minutes(
                        ordered, player, bins, margin_observed, game_minutes
                    ),
                }
            )
    reg_rate = (reg_subs / reg_ticks) if reg_ticks else 0.0
    ot_rate = (
        (ot_subs + prior_strength * reg_rate) / (ot_ticks + prior_strength)
        if ot_ticks
        else reg_rate
    )
    profiles = _profiles(players, prior_strength, reference, half_life_days)
    if margin_observed:
        curve = fit_margin_curve(margin_rows)
    else:
        curve = MarginCurve((), False, float(reg_rate))
    lineup_rows = _lineup_rows(lineups)
    bundle_rows = tuple(
        SubstitutionBundle(
            team_id=team,
            outgoing=outgoing,
            incoming=incoming,
            state=state,
            count=float(count),
        )
        for (team, outgoing, incoming, state), count in sorted(bundles.items())
    )
    state_rows = tuple(
        (state, (state_subs[state] / ticks) if ticks else 0.0, int(ticks))
        for state, ticks in sorted(state_ticks.items())
    )
    digest = hashlib.sha256(
        (FEATURE_VERSION + "\n" + "\n".join(sorted(keys))).encode()
    ).hexdigest()
    return LineupModel(
        feature_version=FEATURE_VERSION,
        definition_hash=definition_hash(),
        as_of=as_of,
        prior_strength=prior_strength,
        margin_bins=bins,
        margin_observed=margin_observed,
        n_team_games=len(groups),
        data_hash=digest,
        players=profiles,
        lineups=lineup_rows,
        bundles=bundle_rows,
        state_sub_rates=state_rows,
        timeout_sub_lift=1.0,
        reg_sub_rate=float(reg_rate),
        ot_sub_rate=float(ot_rate),
        closing_apply=_closing_apply(closing_lineups, prior_strength),
        allow_unseen_lineups=allow_unseen_lineups,
        margin_curve=curve,
        historical_regime=bool(historical_regime),
        half_life_days=float(half_life_days),
    )


def _profiles(players: dict, strength: float, reference, half_life_days: float):
    """Pool each decayed player rate toward that player's team."""

    prepared = []
    for (team, player), row in players.items():
        history = row["history"]
        if not history:
            continue
        weighted = _weighted_history(history, reference, half_life_days)
        if weighted["appearances"] > weighted["games_raw"]:
            raise ValueError("appearances cannot exceed eligible games")
        weighted["team"] = team
        weighted["player"] = player
        weighted["information"] = information_class([game["date"] for game in history])
        prepared.append(weighted)
    if not prepared:
        return ()
    informations = [item["information"] for item in prepared]
    teams = [item["team"] for item in prepared]
    pooled = {
        name: hierarchical_rate(
            [item[name][0] for item in prepared],
            [item[name][1] for item in prepared],
            teams,
            informations,
            strength,
            default,
        )
        for name, default in _RATE_DEFAULTS.items()
    }
    built = []
    for index, item in enumerate(prepared):
        appearance = pooled["appearance"][index]
        minutes_given = pooled["minutes"][index]
        minutes = appearance * minutes_given
        starter = pooled["starter"][index]
        entry = pooled["entry"][index]
        weight = prior_weight(strength, item["information"])
        quantiles = _quantiles(item["recent_lengths"], item["all_lengths"])
        built.append(
            PlayerRotationProfile(
                team_id=item["team"],
                player_id=item["player"],
                games=int(item["games_raw"]),
                minutes_mean=float(minutes),
                minutes_given_played=float(minutes_given),
                eligible_games=int(item["games_raw"]),
                appearances=int(item["appearances_raw"]),
                stint_mean=float(pooled["stint"][index]),
                stints_mean=float(pooled["stints"][index]),
                rest_mean=float(pooled["rest"][index]),
                first_entry_mean=float(entry),
                first_exit_mean=float(pooled["exit"][index]),
                starter_rate=float(starter),
                appearance_rate=float(appearance),
                return_rate=float(pooled["return"][index]),
                closing_rate=float(pooled["closing"][index]),
                overtime_rate=float(pooled["overtime"][index]),
                period_rates=tuple(
                    pooled[f"period_{slot}"][index] for slot in range(5)
                ),
                blowout_minute_share=float(item["blowout_share"]),
                # No foul columns were on the segment table. Leave the rate at
                # zero rather than invent a league average the rows do not show.
                foul_rate=0.0,
                foul_sit_rate=0.0,
                role=_role(starter, minutes, entry, item["blowout_share"], appearance),
                stint_quantiles=quantiles,
                effective_games=float(item["effective_games"]),
                information=item["information"],
                prior_weight=float(weight),
            )
        )
    return tuple(
        sorted(built, key=lambda profile: (profile.team_id, profile.player_id))
    )


_RATE_DEFAULTS = {
    "starter": 0.5,
    "minutes": 0.0,
    "stint": 0.0,
    "stints": 1.0,
    "rest": 0.0,
    "entry": 0.0,
    "exit": 0.0,
    "return": 0.5,
    "closing": 0.0,
    "overtime": 0.0,
    "appearance": 0.5,
    "period_0": 0.5,
    "period_1": 0.5,
    "period_2": 0.5,
    "period_3": 0.5,
    "period_4": 0.5,
}


def _weighted_history(history, reference, half_life_days: float) -> dict:
    games_w = 0.0
    appear_w = 0.0
    starts_w = 0.0
    minutes_w = 0.0
    length_sum = 0.0
    length_w = 0.0
    stint_count_w = 0.0
    rest_sum = 0.0
    rest_w = 0.0
    entry_sum = 0.0
    entry_w = 0.0
    exit_sum = 0.0
    exit_w = 0.0
    return_hits = 0.0
    return_trials = 0.0
    close_hits = 0.0
    close_trials = 0.0
    ot_hits = 0.0
    ot_trials = 0.0
    period_hits = [0.0, 0.0, 0.0, 0.0, 0.0]
    period_trials = [0.0, 0.0, 0.0, 0.0, 0.0]
    blowout_w = 0.0
    recent_lengths = []
    all_lengths = []
    appearances_raw = 0
    for game in history:
        weight = game_weight(game["date"], reference, half_life_days)
        games_w += weight
        appeared = int(game["appeared"])
        appearances_raw += appeared
        appear_w += weight * appeared
        starts_w += weight * int(game["started"])
        minutes_w += weight * float(game["minutes"])
        blowout_w += weight * float(game["blowout_minutes"])
        for length in game["lengths"]:
            length_sum += weight * float(length)
            length_w += weight
            all_lengths.append(float(length))
            if weight >= 0.5:
                recent_lengths.append(float(length))
        if game["lengths"]:
            stint_count_w += weight * len(game["lengths"])
        for rest in game["rests"]:
            rest_sum += weight * float(rest)
            rest_w += weight
        if game["entry"] is not None:
            entry_sum += weight * float(game["entry"])
            entry_w += weight
        if game["exit"] is not None:
            exit_sum += weight * float(game["exit"])
            exit_w += weight
        return_hits += weight * float(game["return_hits"])
        return_trials += weight * float(game["return_trials"])
        close_hits += weight * float(game["closing_hits"])
        close_trials += weight * float(game["closing_trials"])
        ot_hits += weight * float(game["ot_hits"])
        ot_trials += weight * float(game["ot_trials"])
        for slot in range(5):
            period_hits[slot] += weight * float(game["period_hits"][slot])
            period_trials[slot] += weight * float(game["period_trials"][slot])
    found = {
        "starter": (starts_w, games_w),
        "minutes": (minutes_w, appear_w),
        "stint": (length_sum, length_w),
        "stints": (stint_count_w, appear_w),
        "rest": (rest_sum, rest_w),
        "entry": (entry_sum, entry_w),
        "exit": (exit_sum, exit_w),
        "return": (return_hits, return_trials),
        "closing": (close_hits, close_trials),
        "overtime": (ot_hits, ot_trials),
        "appearance": (appear_w, games_w),
        "games_raw": len(history),
        "appearances_raw": appearances_raw,
        "appearances": appearances_raw,
        "effective_games": games_w,
        "blowout_share": (blowout_w / minutes_w) if minutes_w else 0.0,
        "recent_lengths": recent_lengths,
        "all_lengths": all_lengths,
    }
    for slot in range(5):
        found[f"period_{slot}"] = (period_hits[slot], period_trials[slot])
    return found


def _quantiles(recent_lengths, all_lengths):
    chosen = recent_lengths if len(recent_lengths) >= 5 else all_lengths
    if len(chosen) < 5:
        return None
    return tuple(float(value) for value in np.quantile(chosen, _QUANTILES))


def _role(starter_rate, minutes, first_entry, blowout_share, appearance) -> str:
    if starter_rate >= 0.55 and minutes >= 20:
        return "starting"
    if starter_rate < 0.40 and minutes >= 22 and first_entry <= 8:
        return "sixth_man"
    if blowout_share >= 0.60 and minutes < 14 and appearance < 0.70:
        return "garbage_time"
    if minutes >= 16 and appearance >= 0.60:
        return "primary_bench"
    if appearance >= 0.40 and minutes >= 8:
        return "rotation_bench"
    return "situational"


def _lineup_rows(lineups: dict) -> tuple[LineupProfile, ...]:
    rows = []
    for (team, players), row in lineups.items():
        rows.append(
            LineupProfile(
                team_id=team,
                players=players,
                games=len(row["games"]),
                minutes=float(row["minutes"]),
                close_minutes=float(row["close"]),
                blowout_minutes=float(row["blowout"]),
                closing_minutes=float(row["closing"]),
                overtime_minutes=float(row["overtime"]),
            )
        )
    return tuple(sorted(rows, key=lambda row: (row.team_id, row.players)))


def _add_lineup(store, team, players, duration, state, game_id) -> None:
    row = store.setdefault(
        (team, players),
        {
            "games": set(),
            "minutes": 0.0,
            "close": 0.0,
            "blowout": 0.0,
            "closing": 0.0,
            "overtime": 0.0,
        },
    )
    row["minutes"] += duration
    row["games"].add(game_id)
    if state == "close":
        row["close"] += duration
    if state in {"moderate_blowout", "severe_blowout"}:
        row["blowout"] += duration
    if state == "closing":
        row["closing"] += duration
    if state == "overtime":
        row["overtime"] += duration


def _stints(ordered, game_minutes) -> dict[str, list[dict]]:
    active: dict[str, dict] = {}
    finished: dict[str, list[dict]] = defaultdict(list)
    del game_minutes
    for segment in ordered:
        players = set(_five(segment["players"]) or ())
        start = _offset(segment["period"]) + segment["start"]
        end = _offset(segment["period"]) + segment["end"]
        for player in list(active):
            if player not in players:
                finished[player].append(active.pop(player))
        for player in players:
            run = active.get(player)
            if run is not None and abs(run["end"] - start) <= 1e-6:
                run["end"] = end
                continue
            if run is not None:
                finished[player].append(run)
            active[player] = {"start": start, "end": end}
    for player, run in active.items():
        finished[player].append(run)
    return dict(finished)


def _blowout_minutes(ordered, player, bins, margin_observed, game_minutes) -> float:
    total = 0.0
    for segment in ordered:
        players = _five(segment["players"]) or ()
        if player not in players:
            continue
        elapsed = _offset(segment["period"]) + segment["start"]
        margin = float(segment["margin"]) if margin_observed else float("nan")
        state = game_state(
            margin, game_minutes - elapsed, segment["period"], bins, margin_observed
        )
        if state in {"moderate_blowout", "severe_blowout"}:
            total += segment["end"] - segment["start"]
    return total


def _closing_apply(lineups, strength: float) -> float:
    if not lineups:
        return 0.0
    counts: dict[tuple, int] = defaultdict(int)
    for lineup in lineups:
        counts[lineup] += 1
    modal = max(counts.values())
    return _shrink(modal, len(lineups), 0.5, strength)


def _margin_bucket(absolute: float, bins: MarginBins) -> str:
    if absolute <= bins.close:
        return "close"
    if absolute <= bins.competitive:
        return "competitive"
    if absolute <= bins.moderate:
        return "moderate_blowout"
    return "severe_blowout"


def _blank_player() -> dict:
    return {"history": []}


def _reference_date(as_of, groups):
    if as_of is not None:
        return pd.Timestamp(as_of)
    latest = max(pd.Timestamp(group["game_date"].iloc[0]) for group in groups)
    return latest + pd.Timedelta(days=1)


def _score_lineup_window(
    model: LineupModel, frame: pd.DataFrame, participation
) -> dict:
    """Pregame errors on a window the model was not fit on."""

    listed = index_participation(_participation_table(participation, None))
    by_team: dict[str, dict[str, PlayerRotationProfile]] = {}
    for profile in model.players:
        by_team.setdefault(profile.team_id, {})[profile.player_id] = profile
    participation_errors = []
    substitution_errors = []
    stint_errors = []
    closing_errors = []
    team_errors: dict[str, list[float]] = defaultdict(list)
    for group in _reliable_groups(frame):
        ordered = _ordered(group)
        game_minutes = float(ordered[0]["game_minutes"])
        game_id = _player_key(group["game_id"].iloc[0])
        team_id = _player_key(group["team_id"].iloc[0])
        stints = _stints(ordered, game_minutes)
        statuses = listed.get((game_id, team_id), {})
        closing_players: set[str] = set()
        saw_closing = False
        for segment in ordered:
            elapsed = _offset(segment["period"]) + segment["start"]
            state = game_state(
                segment["margin"],
                game_minutes - elapsed,
                segment["period"],
                model.margin_bins,
                model.margin_observed,
            )
            if state == "closing":
                saw_closing = True
                closing_players.update(_five(segment["players"]) or ())
        for player_id, profile in by_team.get(team_id, {}).items():
            pieces = stints.get(player_id, [])
            appeared = bool(pieces)
            status = "played" if appeared else statuses.get(player_id)
            if appeared or status == "played":
                played = 1.0
            elif status == "dnp":
                played = 0.0
            else:
                continue
            participation_errors.append((profile.appearance_rate - played) ** 2)
            if appeared:
                lengths = [piece["end"] - piece["start"] for piece in pieces]
                minutes = float(sum(lengths))
                stint_errors.append(abs(profile.stint_mean - float(np.mean(lengths))))
                left = len(pieces) >= 2 or pieces[-1]["end"] < game_minutes - 1e-6
                if profile.stint_mean <= 0:
                    hazard = 1.0
                else:
                    hazard = 1.0 - math.exp(-minutes / profile.stint_mean)
                substitution_errors.append((hazard - float(left)) ** 2)
                team_errors[team_id].append(abs(profile.minutes_mean - minutes))
            else:
                team_errors[team_id].append(abs(profile.minutes_mean - 0.0))
            if saw_closing:
                closing_errors.append(
                    (profile.closing_rate - float(player_id in closing_players)) ** 2
                )
    if team_errors:
        team_mae = float(
            np.mean([float(np.mean(errors)) for errors in team_errors.values()])
        )
    else:
        team_mae = float("nan")
    return {
        "participation_brier": _mean(participation_errors, float("nan")),
        "substitution_brier": _mean(substitution_errors, float("nan")),
        "stint_mae": _mean(stint_errors, float("nan")),
        "closing_brier": _mean(closing_errors, float("nan")),
        "team_rotation_mae": team_mae,
    }


def _reliable_groups(frame: pd.DataFrame) -> list:
    kept = []
    for (_game, _team), group in _groups(frame):
        if _team_game_issue(group) is None:
            kept.append(group)
    return kept


def _participation_table(participation, as_of):
    if participation is None:
        return None
    if not isinstance(participation, pd.DataFrame):
        raise ValueError("participation must be a DataFrame")
    if "status" in participation.columns:
        table = participation
        if as_of is not None and "game_date" in table.columns:
            dates = pd.to_datetime(table["game_date"])
            table = table.loc[dates < pd.Timestamp(as_of)].copy()
        return table
    return build_participation_table(participation, as_of=as_of)


def _team_game_issue(group: pd.DataFrame) -> str | None:
    if not bool(group["validated"].astype(bool).all()):
        return "reconstruction was not validated"
    if group["game_minutes"].nunique() != 1 or group["n_ot"].nunique() != 1:
        return "inconsistent game length"
    game_minutes = float(group["game_minutes"].iloc[0])
    n_ot = int(group["n_ot"].iloc[0])
    if n_ot < 0 or n_ot > 5:
        return "unsupported overtime count"
    if abs(game_minutes - (48.0 + 5.0 * n_ot)) > 1e-6:
        return "game length is not 48 minutes plus whole overtime periods"
    periods = {int(period) for period in group["period"]}
    if periods != set(range(1, 5 + n_ot)):
        return "period coverage is incomplete"
    has_margin = "margin" in group.columns
    for period in range(1, 5 + n_ot):
        length = 12.0 if period <= 4 else 5.0
        part = group.loc[group["period"].astype(int) == period].sort_values("start_min")
        cursor = 0.0
        for row in part.itertuples(index=False):
            if _five(row.players) is None:
                return "lineup does not contain five distinct players"
            start = float(row.start_min)
            end = float(row.end_min)
            if abs(start - cursor) > 1e-6 or end <= start:
                return "lineup intervals have a gap or overlap"
            if has_margin and not np.isfinite(float(row.margin)):
                return "within-game margin is missing"
            cursor = end
        if abs(cursor - length) > 1e-6:
            return "period is not fully covered"
    return None


def _require_segments(segments: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(segments, pd.DataFrame) or segments.empty:
        raise ValueError("segments must be a non-empty DataFrame")
    missing = [column for column in _REQUIRED if column not in segments.columns]
    if missing:
        raise ValueError(f"segments need {missing[0]}")
    return segments


def _groups(frame: pd.DataFrame):
    work = frame.copy()
    work["_game"] = work["game_id"].map(_player_key)
    work["_team"] = work["team_id"].map(_player_key)
    return work.groupby(["_game", "_team"], sort=False)


def _ordered(group: pd.DataFrame) -> list[dict]:
    rows = group.sort_values(["period", "start_min"], kind="stable")
    ordered = []
    for row in rows.itertuples(index=False):
        ordered.append(
            {
                "period": int(row.period),
                "start": float(row.start_min),
                "end": float(row.end_min),
                "players": _five(row.players),
                "margin": float(row.margin) if hasattr(row, "margin") else float("nan"),
                "game_minutes": float(row.game_minutes),
                "n_ot": int(row.n_ot),
            }
        )
    return ordered


def _five(value) -> tuple[str, ...] | None:
    if isinstance(value, str) or value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        keys = tuple(sorted((_player_key(player) for player in value), key=_player_key))
    except (TypeError, ValueError):
        return None
    if len(keys) != 5 or len(set(keys)) != 5:
        return None
    return keys


def _offset(period: int) -> float:
    if period <= 4:
        return (period - 1) * 12.0
    return 48.0 + (period - 5) * 5.0


def _overlaps(piece: dict, period: int) -> bool:
    start = _offset(period)
    length = 12.0 if period <= 4 else 5.0
    return piece["start"] < start + length - 1e-8 and piece["end"] > start + 1e-8


def _shrink(hits, trials, prior, strength) -> float:
    return float(hits + strength * prior) / float(trials + strength)


def _mean(values, default: float) -> float:
    if not values:
        return default
    return float(np.mean(values))


def _as_plain(value):
    if hasattr(value, "__dataclass_fields__"):
        return {key: _as_plain(getattr(value, key)) for key in value.__dataclass_fields__}
    if isinstance(value, tuple):
        return [_as_plain(item) for item in value]
    if isinstance(value, list):
        return [_as_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
