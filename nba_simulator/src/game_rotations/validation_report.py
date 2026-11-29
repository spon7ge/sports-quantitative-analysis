"""Holdout scores for Layer 3. The final test window is not a fitting sample.

Margin specifications and shrinkage strengths are compared on a validation
window that ends at or before the test start. A final score copied onto every
minute is rejected. Per-minute rate scaling is not accepted as a prop backtest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from game_rotations.lineup_margin import margin_basis
from game_rotations.lineup_types import REPORTING_BINS

_SPECIFICATIONS = ("bins", "continuous", "interaction", "spline")
_ISSUE_FIELDS = (
    "clock_error",
    "invalid_lineup",
    "missing_substitution",
    "starter_discrepancy",
    "minute_reconciliation",
    "other_issue",
)


def shrinkage_on_validation(
    segments: pd.DataFrame,
    *,
    validation_start,
    validation_end,
    test_start,
    strengths=None,
    participation=None,
    half_life_days: float = 180.0,
) -> pd.DataFrame:
    """Score the strength grid before the final test window opens."""

    if pd.Timestamp(validation_end) > pd.Timestamp(test_start):
        raise ValueError("validation window overlaps the final test window")
    from game_rotations.lineup_fit import compare_shrinkage_strengths

    kwargs = {
        "validation_start": validation_start,
        "validation_end": validation_end,
        "participation": participation,
        "half_life_days": half_life_days,
    }
    if strengths is not None:
        kwargs["strengths"] = strengths
    return compare_shrinkage_strengths(segments, **kwargs)


def audit_reconstruction(reconstruction) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per team-game that was processed, including the ones that failed.

    A game that raises before any player comparison is still a row. Nothing
    in this table is dropped because it failed.
    """

    comparisons = getattr(reconstruction, "comparisons", None)
    issues = getattr(reconstruction, "issues", None)
    rows: dict[tuple[str, str], dict] = {}
    if isinstance(comparisons, pd.DataFrame) and not comparisons.empty:
        for (game, team), group in comparisons.groupby(["game_id", "team_id"], sort=False):
            errors = pd.to_numeric(group["error"], errors="coerce").to_numpy(dtype=float)
            finite = errors[np.isfinite(errors)]
            date = group["game_date"].iloc[0] if "game_date" in group else pd.NaT
            key = (str(game), _team_key(team))
            rows[key] = _team_game_row(
                key[0],
                key[1],
                date,
                reconstructed=bool(group["validated"].astype(bool).all()),
                minute_mae=float(np.mean(np.abs(finite))) if len(finite) else np.nan,
            )
    if isinstance(issues, pd.DataFrame) and not issues.empty:
        for record in issues.itertuples(index=False):
            key = (str(record.game_id), _team_key(record.team_id))
            row = rows.setdefault(key, _team_game_row(key[0], key[1], pd.NaT, reconstructed=False, minute_mae=np.nan))
            bucket = _issue_bucket(str(record.reason))
            row[bucket] += 1
            row["exclusion_reasons"].append(str(record.reason))
    if not rows:
        raise ValueError("reconstruction has no team-games and no issues")
    team_games = pd.DataFrame(rows.values())
    team_games["exclusion_reasons"] = team_games["exclusion_reasons"].map(
        lambda reasons: "; ".join(dict.fromkeys(reasons))
    )
    team_games["season"] = [
        _season(game, date) for game, date in zip(team_games["game_id"], team_games["game_date"], strict=True)
    ]
    by_group = (
        team_games.groupby(["season", "team_id"], dropna=False)
        .agg(
            team_games=("game_id", "size"),
            reconstructed=("reconstructed", "sum"),
            excluded=("excluded", "sum"),
            minute_mae=("minute_mae", "mean"),
            clock_error=("clock_error", "sum"),
            invalid_lineup=("invalid_lineup", "sum"),
            missing_substitution=("missing_substitution", "sum"),
            starter_discrepancy=("starter_discrepancy", "sum"),
        )
        .reset_index()
    )
    return team_games, by_group


def live_margin_mismatches(
    segments: pd.DataFrame,
    actions: pd.DataFrame,
    *,
    tolerance: float = 0.05,
) -> pd.DataFrame:
    """Compare each segment margin with the score at that period clock.

    ``team_margin`` is the final margin and is not consulted. A segment whose
    stored margin is the final margin fails when the clock score was different.
    """

    _require(segments, ("game_id", "team_id", "period", "start_min", "margin"), "segments")
    _require(actions, ("game_id", "team_id", "period", "elapsed_min", "margin"), "clock")
    grouped = {
        (_text_key(key[0]), _text_key(key[1]), int(key[2])): group.sort_values("elapsed_min")
        for key, group in actions.groupby(["game_id", "team_id", "period"], sort=False)
    }
    found = []
    for record in segments.itertuples(index=False):
        key = (_text_key(record.game_id), _text_key(record.team_id), int(record.period))
        chunk = grouped.get(key)
        if chunk is None:
            found.append(_mismatch(record, "no score at this clock"))
            continue
        eligible = chunk.loc[chunk["elapsed_min"] <= float(record.start_min) + 1e-9]
        if eligible.empty:
            found.append(_mismatch(record, "no score at this clock"))
            continue
        clock_margin = float(eligible["margin"].iloc[-1])
        if abs(clock_margin - float(record.margin)) > tolerance:
            found.append(_mismatch(record, "margin does not match the clock"))
    return pd.DataFrame(found, columns=["game_id", "team_id", "period", "start_min", "reason"])


def select_margin_specification(
    segments: pd.DataFrame,
    *,
    train_end,
    valid_end,
    test_end,
) -> pd.DataFrame:
    """Fit four substitution specs on the train window and pick one on validation.

    The test window is scored after the choice is fixed. Corrupting the test
    labels cannot change ``selected``. A frame that only carries the final
    margin is rejected.
    """

    train_cutoff = pd.Timestamp(train_end)
    valid_cutoff = pd.Timestamp(valid_end)
    test_cutoff = pd.Timestamp(test_end)
    if not train_cutoff < valid_cutoff < test_cutoff:
        raise ValueError("train_end, valid_end, and test_end must be in that order")
    frame = _substitution_frame(segments)
    train = frame.loc[frame["game_date"] < train_cutoff]
    valid = frame.loc[(frame["game_date"] >= train_cutoff) & (frame["game_date"] < valid_cutoff)]
    test = frame.loc[(frame["game_date"] >= valid_cutoff) & (frame["game_date"] < test_cutoff)]
    if train.empty or valid.empty or test.empty:
        raise ValueError("each margin window needs at least one segment")
    coefficients = {name: _fit_spec(name, train) for name in _SPECIFICATIONS}
    validation_loss = {name: _window_loss(name, coefficients[name], valid) for name in _SPECIFICATIONS}
    selected = min(_SPECIFICATIONS, key=lambda name: validation_loss[name])
    rows = []
    for name in _SPECIFICATIONS:
        rows.append(
            {
                "specification": name,
                "validation_log_loss": validation_loss[name],
                "test_log_loss": _window_loss(name, coefficients[name], test),
                "selected": name == selected,
                "split_used_for_selection": "validation",
                "test_used_for_selection": False,
            }
        )
    return pd.DataFrame(rows)


def crps_ensemble(actual, draws) -> float:
    """Ensemble CRPS. Lower is better. A point mass at the outcome scores zero."""

    observed = np.asarray(actual, dtype=float)
    simulated = np.asarray(draws, dtype=float)
    if simulated.ndim != 3 or observed.shape != (simulated.shape[0], simulated.shape[2]):
        raise ValueError("actual minutes must align with draws on games and players")
    if not np.isfinite(observed).all() or not np.isfinite(simulated).all():
        raise ValueError("CRPS needs finite actuals and draws")
    absolute = np.mean(np.abs(simulated - observed[:, None, :]), axis=1)
    pairwise = np.mean(
        np.abs(simulated[:, :, None, :] - simulated[:, None, :, :]),
        axis=(1, 2),
    )
    return float(np.mean(absolute - 0.5 * pairwise))


def score_minute_laws(actual, draws, player_ids) -> tuple[dict, pd.DataFrame]:
    """Actual and predicted minute laws, plus Brier and CRPS.

    Thresholds are inclusive: at least 20 minutes means ``minutes >= 20``.
    Predicted probabilities average the simulations. They are not a fitted
    rate times a minute total.
    """

    observed = np.asarray(actual, dtype=float)
    simulated = np.asarray(draws, dtype=float)
    if simulated.ndim != 3 or observed.shape != (simulated.shape[0], simulated.shape[2]):
        raise ValueError("actual minutes must align with draws on games and players")
    if len(player_ids) != observed.shape[1]:
        raise ValueError("player_ids must align with the player axis")
    summary = {
        "brier_appear": _brier(observed > 0, simulated > 0),
        "brier_at_least_10": _brier(observed >= 10, simulated >= 10),
        "brier_at_least_20": _brier(observed >= 20, simulated >= 20),
        "brier_at_least_25": _brier(observed >= 25, simulated >= 25),
        "brier_at_least_30": _brier(observed >= 30, simulated >= 30),
        "crps": crps_ensemble(observed, simulated),
        "mae": float(np.mean(np.abs(simulated.mean(axis=1) - observed))),
        "bias": float(np.mean(simulated.mean(axis=1) - observed)),
    }
    rows = []
    for index, player in enumerate(player_ids):
        actual_player = observed[:, index]
        draws_player = simulated[:, :, index]
        rows.append(
            {
                "player_id": player,
                "n_games": int(actual_player.shape[0]),
                "actual_p_zero": float(np.mean(actual_player <= 0)),
                "actual_p_at_least_10": float(np.mean(actual_player >= 10)),
                "actual_p_at_least_20": float(np.mean(actual_player >= 20)),
                "actual_p_at_least_25": float(np.mean(actual_player >= 25)),
                "actual_p_at_least_30": float(np.mean(actual_player >= 30)),
                "actual_mean": float(np.mean(actual_player)),
                "actual_median": float(np.median(actual_player)),
                "actual_std": float(np.std(actual_player, ddof=0)),
                "actual_p10": float(np.quantile(actual_player, 0.1)),
                "actual_p90": float(np.quantile(actual_player, 0.9)),
                "predicted_p_zero": float(np.mean(draws_player <= 0)),
                "predicted_p_at_least_10": float(np.mean(draws_player >= 10)),
                "predicted_p_at_least_20": float(np.mean(draws_player >= 20)),
                "predicted_p_at_least_25": float(np.mean(draws_player >= 25)),
                "predicted_p_at_least_30": float(np.mean(draws_player >= 30)),
                "predicted_mean": float(np.mean(draws_player)),
                "predicted_median": float(np.median(draws_player)),
                "predicted_std": float(np.std(draws_player, ddof=0)),
                "predicted_p10": float(np.quantile(draws_player, 0.1)),
                "predicted_p90": float(np.quantile(draws_player, 0.9)),
                "crps": crps_ensemble(actual_player[:, None], draws_player[:, :, None]),
            }
        )
    return summary, pd.DataFrame(rows)


def score_pair_dependence(actual, draws, pairs: pd.DataFrame) -> pd.DataFrame:
    """Historical and simulated correlation, including shared zeros.

    The simulated correlation is the mean across replicates, so one noisy
    draw does not become the covariance matrix.
    """

    observed = np.asarray(actual, dtype=float)
    simulated = np.asarray(draws, dtype=float)
    if simulated.ndim != 3 or observed.shape != (simulated.shape[0], simulated.shape[2]):
        raise ValueError("actual minutes must align with draws on games and players")
    _require(pairs, ("left", "right", "kind"), "pairs")
    rows = []
    for record in pairs.itertuples(index=False):
        left = int(record.left)
        right = int(record.right)
        historical = _pair_stats(observed[:, left], observed[:, right])
        replicated = [
            _pair_stats(simulated[:, sim, left], simulated[:, sim, right])
            for sim in range(simulated.shape[1])
        ]
        rows.append(
            {
                "left": left,
                "right": right,
                "kind": str(record.kind),
                "historical_correlation": historical["correlation"],
                "simulated_correlation": float(np.nanmean([item["correlation"] for item in replicated])),
                "historical_both_zero": historical["both_zero"],
                "simulated_both_zero": float(np.mean([item["both_zero"] for item in replicated])),
                "historical_zero_excess": historical["excess"],
                "simulated_zero_excess": float(np.mean([item["excess"] for item in replicated])),
            }
        )
    return pd.DataFrame(rows)


def covariance_gap(historical, simulated) -> dict[str, float]:
    """Elementwise distance between two player-minute covariance matrices."""

    left = np.asarray(historical, dtype=float)
    right = np.asarray(simulated, dtype=float)
    if left.shape != right.shape or left.ndim != 2 or left.shape[0] != left.shape[1]:
        raise ValueError("covariance matrices must be square and aligned")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("covariance matrices must be finite")
    difference = left - right
    return {
        "mae": float(np.mean(np.abs(difference))),
        "frobenius": float(np.linalg.norm(difference)),
    }


def decompose_layer_scores(conditional: dict, full: dict) -> dict[str, float]:
    """Keep the realized-path score on Layer 3 and the difference on Layer 1.

    ``conditional`` is Layer 3 fed the historical score path. ``full`` is
    Layer 1's path fed into the same Layer 3. The gap is not relabeled as a
    rotation error.
    """

    if set(conditional) != set(full) or not conditional:
        raise ValueError("conditional and full backtests must score the same metrics")
    scored = {}
    for key, layer3 in conditional.items():
        combined = float(full[key])
        rotation = float(layer3)
        scored[f"layer3_{key}"] = rotation
        scored[f"combined_{key}"] = combined
        scored[f"layer1_gap_{key}"] = combined - rotation
    return scored


def score_counting_props(actual, draws, lines, *, method: str = "event_draws") -> dict:
    """Score simulated counting-stat draws. This does not scale a per-minute rate."""

    if method == "per_minute_rate":
        raise ValueError("per-minute rate scaling is not a player-prop backtest")
    if method != "event_draws":
        raise ValueError(f"unknown prop method {method}")
    observed = np.asarray(actual, dtype=float)
    simulated = np.asarray(draws, dtype=float)
    thresholds = np.asarray(lines, dtype=float)
    if simulated.ndim != 3 or observed.shape != (simulated.shape[0], simulated.shape[2]):
        raise ValueError("actual props must align with draws on games and players")
    if thresholds.shape != (observed.shape[1],):
        raise ValueError("lines must align with players")
    if not np.isfinite(observed).all() or not np.isfinite(simulated).all() or not np.isfinite(thresholds).all():
        raise ValueError("prop scores need finite actuals, draws, and lines")
    line = thresholds.reshape(1, -1)
    probability = np.clip((simulated > line).mean(axis=1), 1e-6, 1.0 - 1e-6)
    outcome = (observed > line).astype(float)
    calibration = []
    for quantile in (0.1, 0.5, 0.9):
        predicted = np.quantile(simulated, quantile, axis=1)
        calibration.append(abs(float(np.mean(observed <= predicted)) - quantile))
    return {
        "method": "event_draws",
        "mae": float(np.mean(np.abs(simulated.mean(axis=1) - observed))),
        "bias": float(np.mean(simulated.mean(axis=1) - observed)),
        "crps": crps_ensemble(observed, simulated),
        "brier": float(np.mean((probability - outcome) ** 2)),
        "log_loss": float(
            -np.mean(outcome * np.log(probability) + (1.0 - outcome) * np.log(1.0 - probability))
        ),
        "quantile_calibration": float(np.mean(calibration)),
    }


def production_recommendation(comparison: dict) -> dict:
    """Claim an improvement only when the untouched test window shows one."""

    required = ("test_mae_new", "test_mae_baseline", "test_crps_new", "test_crps_baseline")
    if any(_unavailable(comparison.get(name)) for name in required):
        return {
            "claim_improvement": False,
            "recommendation": (
                "not ready: the out-of-sample comparison against the existing "
                "rotation model is incomplete"
            ),
        }
    improved = float(comparison["test_mae_new"]) < float(comparison["test_mae_baseline"]) and float(
        comparison["test_crps_new"]
    ) < float(comparison["test_crps_baseline"])
    if not improved:
        return {
            "claim_improvement": False,
            "recommendation": (
                "the out-of-sample results do not show that the new Layer 3 "
                "is more accurate than the existing rotation model"
            ),
        }
    return {
        "claim_improvement": True,
        "recommendation": (
            "on the precommitted test window the new Layer 3 has lower MAE and "
            "lower CRPS than the existing rotation model"
        ),
    }


def _substitution_frame(segments: pd.DataFrame) -> pd.DataFrame:
    if "margin" not in getattr(segments, "columns", []):
        raise ValueError("within-game margin is required; the final margin is not a substitute")
    required = ("game_date", "period", "start_min", "end_min", "players", "margin", "game_minutes")
    _require(segments, required, "segments")
    frame = segments.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    if "next_players" in frame:
        target = [
            tuple(players) != tuple(following)
            for players, following in zip(frame["players"], frame["next_players"], strict=True)
        ]
    else:
        target = _boundary_substitutions(frame)
    frame["target"] = np.asarray(target, dtype=float)
    frame["weight"] = (frame["end_min"].astype(float) - frame["start_min"].astype(float)).clip(lower=1e-6)
    frame["absolute_margin"] = frame["margin"].astype(float).abs()
    frame["time_left"] = [
        _time_left(period, start, length)
        for period, start, length in zip(
            frame["period"], frame["start_min"], frame["game_minutes"], strict=True
        )
    ]
    if not np.isfinite(frame["absolute_margin"]).all() or not np.isfinite(frame["time_left"]).all():
        raise ValueError("segment margin and time remaining must be finite")
    return frame


def _boundary_substitutions(frame: pd.DataFrame) -> list[bool]:
    flags = []
    work = frame.reset_index(drop=True)
    for index, row in work.iterrows():
        if index + 1 >= len(work):
            flags.append(False)
            continue
        nxt = work.iloc[index + 1]
        same_game = nxt.get("game_id", row.get("game_id")) == row.get("game_id")
        same_period = int(nxt["period"]) == int(row["period"])
        flags.append(bool(same_game and same_period and tuple(nxt["players"]) != tuple(row["players"])))
    return flags


def _fit_spec(name: str, frame: pd.DataFrame) -> np.ndarray:
    design = _design(name, frame)
    try:
        return _logit_fit(design, frame["target"].to_numpy(dtype=float), frame["weight"].to_numpy(dtype=float))
    except np.linalg.LinAlgError:
        return np.zeros(design.shape[1])


def _window_loss(name: str, coefficient: np.ndarray, frame: pd.DataFrame) -> float:
    probability = _predict(_design(name, frame), coefficient)
    return _log_loss(probability, frame["target"].to_numpy(dtype=float), frame["weight"].to_numpy(dtype=float))


def _design(name: str, frame: pd.DataFrame) -> np.ndarray:
    margin = frame["absolute_margin"].to_numpy(dtype=float)
    remaining = frame["time_left"].to_numpy(dtype=float)
    if name == "bins":
        close, competitive, moderate = REPORTING_BINS
        return np.column_stack(
            [
                np.ones(len(frame)),
                (margin > close).astype(float),
                (margin > competitive).astype(float),
                (margin > moderate).astype(float),
            ]
        )
    if name == "continuous":
        return np.column_stack([np.ones(len(frame)), margin / 30.0])
    if name == "interaction":
        scaled_margin = margin / 30.0
        scaled_time = remaining / 48.0
        return np.column_stack(
            [np.ones(len(frame)), scaled_margin, scaled_time, scaled_margin * scaled_time]
        )
    if name == "spline":
        return np.vstack(
            [margin_basis(point, time) for point, time in zip(margin, remaining, strict=True)]
        )
    raise ValueError(f"unknown margin specification {name}")


def _logit_fit(design: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    width = design.shape[1]
    penalty = np.full(width, 1.0)
    penalty[0] = 0.0
    coefficient = np.zeros(width)
    for _step in range(25):
        eta = np.clip(design @ coefficient, -8.0, 8.0)
        probability = 1.0 / (1.0 + np.exp(-eta))
        variance = np.maximum(probability * (1.0 - probability), 1e-6)
        working = eta + (target - probability) / variance
        scale = weight * variance
        left = design.T @ (design * scale[:, None]) + np.diag(penalty)
        right = design.T @ (scale * working)
        updated = np.linalg.solve(left, right)
        if float(np.max(np.abs(updated - coefficient))) < 1e-8:
            return updated
        coefficient = updated
    return coefficient


def _predict(design: np.ndarray, coefficient: np.ndarray) -> np.ndarray:
    eta = np.clip(design @ coefficient, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-eta))


def _log_loss(probability: np.ndarray, target: np.ndarray, weight: np.ndarray) -> float:
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    loss = -(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped))
    return float(np.average(loss, weights=weight))


def _time_left(period, start, game_minutes) -> float:
    period = int(period)
    if period < 1:
        raise ValueError("period must be positive")
    offset = 12.0 * (period - 1) if period <= 4 else 48.0 + 5.0 * (period - 5)
    return float(game_minutes) - (offset + float(start))


def _brier(outcome: np.ndarray, happened: np.ndarray) -> float:
    probability = happened.mean(axis=1)
    return float(np.mean((probability - outcome.astype(float)) ** 2))


def _pair_stats(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    both = float(np.mean((left <= 0) & (right <= 0)))
    product = float(np.mean(left <= 0) * np.mean(right <= 0))
    return {"correlation": _correlation(left, right), "both_zero": both, "excess": both - product}


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _team_game_row(game, team, date, *, reconstructed: bool, minute_mae: float) -> dict:
    row = {
        "game_id": game,
        "team_id": team,
        "game_date": date,
        "processed": True,
        "reconstructed": reconstructed,
        "excluded": not reconstructed,
        "minute_mae": minute_mae,
        "exclusion_reasons": [],
    }
    for field in _ISSUE_FIELDS:
        row[field] = 0
    return row


def _issue_bucket(reason: str) -> str:
    text = reason.lower()
    if "clock" in text or "does not reach" in text or "boundary" in text:
        return "clock_error"
    if "starter" in text:
        return "starter_discrepancy"
    if "quiet players" in text or "unresolved" in text:
        return "missing_substitution"
    if any(token in text for token in ("five", "lineup", "actor", "outgoing", "incoming")):
        return "invalid_lineup"
    if "minute" in text:
        return "minute_reconciliation"
    return "other_issue"


def _season(game_id, game_date) -> str:
    stamp = pd.Timestamp(game_date)
    if not pd.isna(stamp):
        start = int(stamp.year if stamp.month >= 10 else stamp.year - 1)
        return f"{start}-{str(start + 1)[-2:]}"
    text = str(game_id).strip()
    if text.isdigit():
        text = text.zfill(10)
    if len(text) >= 5 and text[:2] == "00" and text[2:5].isdigit():
        start = 2000 + int(text[3:5])
        return f"{start}-{str(start + 1)[-2:]}"
    raise ValueError(f"cannot assign a season to game {game_id}")


def _text_key(value) -> str:
    return "" if value is None or (isinstance(value, float) and not np.isfinite(value)) else str(value)


def _team_key(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)) or pd.isna(value):
        return ""
    return str(value)


def _unavailable(value) -> bool:
    if value is None or isinstance(value, (bool, np.bool_)):
        return True
    try:
        return not np.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def _mismatch(record, reason: str) -> dict:
    return {
        "game_id": record.game_id,
        "team_id": record.team_id,
        "period": record.period,
        "start_min": record.start_min,
        "reason": reason,
    }


def _require(frame: pd.DataFrame, columns, name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a non-empty DataFrame")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} needs {missing[0]}")
