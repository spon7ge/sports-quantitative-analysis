"""Walk-forward fit, calibration choice on validation, and one-shot test scoring."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from minutes_dist.calibrate import apply_cqr
from minutes_dist.config import (
    CONFIRMATION_SEASONS,
    LINEAR_MAX_ROWS,
    MODEL_VERSION,
    QUANTILES,
    REFIT_EVERY_DAYS,
    ROLLING_CALIBRATION_DATES,
    SEED,
    STATIC_CALIBRATION_DATES,
    TEST_SEASONS,
    VALIDATION_SEASONS,
    artifacts_dir,
    assert_time_order,
    prior_league_dates,
    reports_dir,
    template_predictions,
)
from minutes_dist.distribution import mixture_quantiles
from minutes_dist.evaluate import (
    Q_COLUMNS,
    add_segments,
    interval_coverage,
    reliability,
    residual_interval,
    score_frame,
    segment_scores,
)
from minutes_dist.features import assert_features_lagged, build_panel, load_box
from minutes_dist.models import calibrate_probabilities, fit_bundle, predict_mixture
from minutes_dist.report import write_report

log = logging.getLogger(__name__)

WINDOWS = {
    "validation": VALIDATION_SEASONS,
    "test": TEST_SEASONS,
    "confirmation": CONFIRMATION_SEASONS,
}
MODES = ("none", "static", "rolling")


def run() -> None:
    np.random.seed(SEED)
    artifacts_dir().mkdir(parents=True, exist_ok=True)
    reports_dir().mkdir(parents=True, exist_ok=True)
    log.info("loading box scores")
    panel = build_panel(load_box())
    assert_features_lagged(panel)
    panel_path = artifacts_dir() / "candidate_panel.parquet"
    panel.to_parquet(panel_path, index=False)
    log.info(
        "panel rows=%d played=%.3f seasons=%s",
        len(panel),
        float(panel["played"].mean()),
        panel.groupby("season").size().to_dict(),
    )

    family_scores = {}
    for family in ("lightgbm", "linear"):
        log.info("family comparison on validation, single pre-window fit, no calibration: %s", family)
        scored = score_window(panel, "validation", family, "none", walk_forward=False)
        _assert_seasons(scored, VALIDATION_SEASONS)
        family_scores[family] = score_frame(scored)
        log.info("family %s pinball %.4f mae %.4f", family, family_scores[family]["pinball_mean"], family_scores[family]["mae_median"])
    family = min(family_scores, key=lambda name: family_scores[name]["pinball_mean"])

    validation_preds = {}
    calibration_scores = {}
    for mode in MODES:
        log.info("validation calibration mode=%s family=%s", mode, family)
        scored = score_window(panel, "validation", family, mode, walk_forward=True)
        _assert_seasons(scored, VALIDATION_SEASONS)
        validation_preds[mode] = scored
        calibration_scores[mode] = score_frame(scored)
        log.info(
            "mode %s coverage80 %.3f coverage90 %.3f pinball %.4f",
            mode,
            calibration_scores[mode]["coverage_80"],
            calibration_scores[mode]["coverage_90"],
            calibration_scores[mode]["pinball_mean"],
        )
    mode = _select_mode(calibration_scores)
    selection = {
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "family": family,
        "calibration": mode,
        "family_rule": "lowest validation pinball, single fit on all rows before the validation window, no conformal adjustment",
        "calibration_rule": "on validation walk-forward, minimize |cov80-0.80| + |cov90-0.90|, then pinball",
        "family_scores": family_scores,
        "calibration_scores": calibration_scores,
        "linear_max_rows": LINEAR_MAX_ROWS,
        "static_calibration_dates": STATIC_CALIBRATION_DATES,
        "rolling_calibration_dates": ROLLING_CALIBRATION_DATES,
        "refit_every_days": REFIT_EVERY_DAYS,
    }
    selection_path = artifacts_dir() / "selection.json"
    selection_path.write_text(json.dumps(selection, indent=2, default=_json_default))
    log.info("locked family=%s calibration=%s before test scoring", family, mode)

    predictions = {"validation": validation_preds[mode]}
    for window in ("test", "confirmation"):
        log.info("scoring %s once with the locked pipeline", window)
        predictions[window] = score_window(panel, window, family, mode, walk_forward=True)
        _assert_seasons(predictions[window], WINDOWS[window])

    template = _load_template()
    scored_windows = {}
    reliability_frames = []
    segment_frames = []
    for window, frame in predictions.items():
        finished = _attach_baseline(panel, frame)
        finished = _attach_template(finished, template)
        finished = add_segments(finished)
        finished.insert(0, "window", window)
        finished.insert(1, "model_version", MODEL_VERSION)
        path = artifacts_dir() / f"predictions_{window}.parquet"
        finished.to_parquet(path, index=False)
        scored_windows[window] = finished
        segment = segment_scores(finished)
        segment.insert(0, "window", window)
        segment_frames.append(segment)
        reliability_frames.extend(_reliability_rows(finished, window))
        log.info("wrote %s (%d rows)", path, len(finished))

    segments = pd.concat(segment_frames, ignore_index=True)
    segments.to_csv(reports_dir() / "metrics_by_segment.csv", index=False, float_format="%.4f")
    reliability_table = pd.concat(reliability_frames, ignore_index=True)
    reliability_table.to_csv(reports_dir() / "reliability.csv", index=False, float_format="%.4f")
    summary = {
        "selection": selection,
        "windows": {window: _window_summary(frame) for window, frame in scored_windows.items()},
        "panel_rows": int(len(panel)),
        "panel_played_rate": float(panel["played"].mean()),
        "panel_path": str(panel_path),
    }
    (artifacts_dir() / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    write_report(summary, segments, reliability_table, reports_dir() / "minutes_distribution.md")
    log.info("report %s", reports_dir() / "minutes_distribution.md")


def score_window(panel: pd.DataFrame, window: str, family: str, mode: str, walk_forward: bool) -> pd.DataFrame:
    seasons = WINDOWS[window]
    target = panel[panel["season"].isin(seasons)].copy()
    if target.empty:
        raise ValueError(f"no rows for window {window}")
    if not walk_forward:
        return _predict_block(panel, target, family, "none")
    if mode == "static":
        return _predict_block(panel, target, family, "static")
    parts = []
    for segment in _refit_segments(pd.DatetimeIndex(target["game_date"].unique())):
        block = target[target["game_date"].isin(segment)]
        parts.append(_predict_block(panel, block, family, mode))
    return pd.concat(parts, ignore_index=True)


def _refit_segments(dates: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    ordered = pd.DatetimeIndex(sorted(pd.Timestamp(value) for value in dates))
    segments: list[list[pd.Timestamp]] = []
    current = [ordered[0]]
    anchor = ordered[0]
    for date in ordered[1:]:
        if (date - anchor).days >= REFIT_EVERY_DAYS and current:
            segments.append(current)
            current = [date]
            anchor = date
        else:
            current.append(date)
    if current:
        segments.append(current)
    return [pd.DatetimeIndex(segment) for segment in segments]


def _predict_block(panel: pd.DataFrame, target: pd.DataFrame, family: str, mode: str) -> pd.DataFrame:
    start = pd.Timestamp(target["game_date"].min())
    league_dates = panel["game_date"]
    if mode == "none":
        train = panel[panel["game_date"] < start]
        calibration = None
        if train.empty or train["game_date"].max() >= start:
            raise RuntimeError(f"none-mode train does not precede {start.date()}")
    elif mode in {"static", "rolling"}:
        count = STATIC_CALIBRATION_DATES if mode == "static" else ROLLING_CALIBRATION_DATES
        cal_dates = prior_league_dates(league_dates, start, count)
        train = panel[panel["game_date"] < cal_dates.min()]
        calibration = panel[panel["game_date"].isin(cal_dates)]
        if train.empty or calibration.empty:
            raise RuntimeError(f"{mode} split is empty before {start.date()}")
        if train["game_date"].max() >= calibration["game_date"].min():
            raise RuntimeError(f"{mode} train overlaps calibration before {start.date()}")
        assert_time_order(train["game_date"].max(), calibration["game_date"].max(), start)
    else:
        raise ValueError(mode)
    log.info(
        "fit %s %s train=%d cal=%s target=%s..%s n=%d",
        family,
        mode,
        len(train),
        0 if calibration is None else len(calibration),
        start.date(),
        pd.Timestamp(target["game_date"].max()).date(),
        len(target),
    )
    bundle = fit_bundle(train, family)
    return _predict_adjusted(bundle, calibration, target.reset_index(drop=True))


def _predict_adjusted(bundle: dict, calibration: pd.DataFrame | None, target: pd.DataFrame) -> pd.DataFrame:
    raw_target = predict_mixture(bundle, target)
    quantiles = raw_target["quantiles"]
    probabilities = raw_target
    if calibration is not None:
        calibration = calibration.reset_index(drop=True)
        raw_cal = predict_mixture(bundle, calibration)
        played = calibration["minutes"].to_numpy(dtype=float) > 0
        short_outcome = (calibration["minutes"].to_numpy(dtype=float) <= calibration["short_threshold"].to_numpy(dtype=float)).astype(float)
        probabilities = calibrate_probabilities(
            raw_cal["p0"],
            played.astype(float),
            raw_cal["p_short_given_plays"][played],
            short_outcome[played],
            raw_target["p0"],
            raw_target["p_short_given_plays"],
            raw_target["p_plays"],
        )
        cal_probabilities = calibrate_probabilities(
            raw_cal["p0"],
            played.astype(float),
            raw_cal["p_short_given_plays"][played],
            short_outcome[played],
            raw_cal["p0"],
            raw_cal["p_short_given_plays"],
            raw_cal["p_plays"],
        )
        threshold = target["short_threshold"].to_numpy(dtype=float)
        cal_threshold = calibration["short_threshold"].to_numpy(dtype=float)
        rebuilt = mixture_quantiles(probabilities["p0"], probabilities["p_short_given_plays"], threshold, raw_target["conditional"])
        rebuilt_cal = mixture_quantiles(
            cal_probabilities["p0"],
            cal_probabilities["p_short_given_plays"],
            cal_threshold,
            raw_cal["conditional"],
        )
        quantiles = apply_cqr(calibration["minutes"].to_numpy(dtype=float), rebuilt_cal, rebuilt)
    out = target.copy()
    out["p_plays"] = probabilities["p_plays"]
    out["p0"] = probabilities["p0"]
    out["p_short_given_plays"] = probabilities["p_short_given_plays"]
    out["p_low"] = probabilities["p_low"]
    for column, values in zip(Q_COLUMNS, quantiles.T, strict=True):
        out[column] = values
    return out


def _attach_baseline(panel: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    start = pd.Timestamp(frame["game_date"].min())
    cal_dates = prior_league_dates(panel["game_date"], start, STATIC_CALIBRATION_DATES)
    calibration = panel[panel["game_date"].isin(cal_dates) & panel["roll_mean_10"].notna()]
    if calibration.empty:
        raise RuntimeError(f"recent-average baseline has no calibration rows before {start.date()}")
    point_cal = calibration["roll_mean_10"].to_numpy(dtype=float)
    shifts = np.quantile(calibration["minutes"].to_numpy(dtype=float) - point_cal, QUANTILES)
    fill = float(np.nanmedian(point_cal))
    point = frame["roll_mean_10"].fillna(fill).to_numpy(dtype=float)
    grid = residual_interval(point, shifts)
    out = frame.copy()
    out["baseline_point"] = point
    for column, values in zip(Q_COLUMNS, grid.T, strict=True):
        out[f"base_{column}"] = values
    return out


def _load_template() -> pd.DataFrame:
    path = template_predictions()
    if not path.exists():
        raise FileNotFoundError(f"template backtest predictions are missing: {path}")
    columns = [
        "game_id",
        "team_id",
        "player_id",
        "template_median",
        "template_mean",
        "lo80",
        "hi80",
        "lo90",
        "hi90",
        "mean_benchmark",
        "supported",
    ]
    frame = pd.read_parquet(path, columns=columns)
    frame["game_id"] = frame["game_id"].astype(str)
    frame["team_id"] = frame["team_id"].astype(int)
    frame["player_id"] = frame["player_id"].astype(int)
    frame = frame[frame["supported"].fillna(False).astype(bool)]
    return frame.drop(columns=["supported"]).drop_duplicates(["game_id", "team_id", "player_id"], keep="first")


def _attach_template(frame: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["game_id"] = out["game_id"].astype(str)
    merged = out.merge(template, on=["game_id", "team_id", "player_id"], how="left")
    merged = merged.rename(columns={"mean_benchmark": "template_mean_benchmark"})
    return merged


def _reliability_rows(frame: pd.DataFrame, window: str) -> list[pd.DataFrame]:
    tables = []
    played = frame["minutes"].gt(0)
    low = (frame["minutes"].gt(0) & frame["minutes"].le(frame["short_threshold"])).to_numpy(dtype=float)
    specs = (
        ("p0", frame["minutes"].eq(0).to_numpy(dtype=float), frame["p0"].to_numpy(dtype=float)),
        ("p_low", low, frame["p_low"].to_numpy(dtype=float)),
        (
            "p_short_given_plays",
            frame.loc[played, "minutes"].le(frame.loc[played, "short_threshold"]).to_numpy(dtype=float),
            frame.loc[played, "p_short_given_plays"].to_numpy(dtype=float),
        ),
    )
    for name, outcome, pred in specs:
        table, brier = reliability(pred, outcome)
        table.insert(0, "brier", brier)
        table.insert(0, "target", name)
        table.insert(0, "window", window)
        tables.append(table)
    return tables


def _window_summary(frame: pd.DataFrame) -> dict:
    model = score_frame(frame)
    baseline = score_frame(frame, columns=tuple(f"base_{column}" for column in Q_COLUMNS), p0_column=None)
    in_box = frame[frame["in_box"]]
    template_rows = frame[frame["template_median"].notna()] if "template_median" in frame.columns else frame.iloc[0:0]
    template = {}
    if len(template_rows):
        y = template_rows["minutes"].to_numpy(dtype=float)
        template = {
            "n": int(len(template_rows)),
            "mae_median": float(np.mean(np.abs(template_rows["template_median"] - y))),
            "mae_mean": float(np.mean(np.abs(template_rows["template_mean"] - y))),
            "mae_stored_benchmark": float(np.mean(np.abs(template_rows["template_mean_benchmark"] - y))),
            "mae_model_on_same_rows": float(np.mean(np.abs(template_rows["q50"] - y))),
            "coverage_80": interval_coverage(y, template_rows["lo80"].to_numpy(), template_rows["hi80"].to_numpy()),
            "coverage_90": interval_coverage(y, template_rows["lo90"].to_numpy(), template_rows["hi90"].to_numpy()),
            "model_coverage_80_on_same_rows": interval_coverage(y, template_rows["q10"].to_numpy(), template_rows["q90"].to_numpy()),
            "model_coverage_90_on_same_rows": interval_coverage(y, template_rows["q05"].to_numpy(), template_rows["q95"].to_numpy()),
        }
    return {
        "n": int(len(frame)),
        "date_min": str(pd.Timestamp(frame["game_date"].min()).date()),
        "date_max": str(pd.Timestamp(frame["game_date"].max()).date()),
        "seasons": sorted(frame["season"].unique().tolist()),
        "played_rate": float(frame["played"].mean()),
        "model": model,
        "baseline": baseline,
        "model_in_box": score_frame(in_box) if len(in_box) else {},
        "baseline_in_box": score_frame(in_box, columns=tuple(f"base_{column}" for column in Q_COLUMNS), p0_column=None) if len(in_box) else {},
        "template": template,
        "brier_p0": float(np.mean((frame["p0"] - frame["minutes"].eq(0).astype(float)) ** 2)),
        "brier_p_low": float(np.mean((frame["p_low"] - ((frame["minutes"].gt(0)) & (frame["minutes"].le(frame["short_threshold"]))).astype(float)) ** 2)),
    }


def _select_mode(scores: dict[str, dict]) -> str:
    def key(mode: str) -> tuple[float, float]:
        scored = scores[mode]
        coverage_error = abs(scored["coverage_80"] - 0.80) + abs(scored["coverage_90"] - 0.90)
        return (coverage_error, scored["pinball_mean"])

    return min(MODES, key=key)


def _assert_seasons(frame: pd.DataFrame, allowed: tuple[str, ...]) -> None:
    extra = set(frame["season"].unique()) - set(allowed)
    if extra:
        raise RuntimeError(f"scored seasons outside the window: {sorted(extra)}")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot encode {type(value)}")
