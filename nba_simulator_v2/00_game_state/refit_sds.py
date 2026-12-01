"""Estimate Pinnacle residual sds from a Stage 5 closing-line log.

The log is optional. A missing file, or fewer than 300 settled Pinnacle games,
prints the count and exits 0. Rotowire and proxy_line rows are refused.
Passing ``--write`` updates ``margin_sd`` and ``total_sd`` only when the
Pinnacle count is at least 1000. This script does not contact a sportsbook.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from config import load_config, print_priors, resolve_log_path
from scipy.stats import kurtosis, skew

MIN_N_REPORT = 300
MIN_N_WRITE = 1000
REPORT_NAME = "pinnacle_sd_report.json"
PINNACLE = "pinnacle"

# Constant text. The book filter is a bound parameter, not string formatting.
_SELECT_PINNACLE = """
SELECT game_id, line_source, mean_margin_home, mean_total, result_margin, result_total
FROM team_closing_lines
WHERE line_source = ?
"""

_MOMENT_COLUMNS = (
    "line_source",
    "mean_margin_home",
    "mean_total",
    "result_margin",
    "result_total",
)
_VALUE_COLUMNS = (
    "mean_margin_home",
    "mean_total",
    "result_margin",
    "result_total",
)


def residual_moments(frame: pd.DataFrame) -> dict[str, float]:
    """Sample sd (divisor n-1), moment skew, and excess kurtosis.

    ``line_source`` must be ``pinnacle`` on every row. Rotowire and proxy_line
    rows raise rather than enter the fit.
    """
    missing = [column for column in _MOMENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"residual frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("no pinnacle rows to fit")
    if not bool((frame["line_source"] == PINNACLE).all()):
        raise ValueError(
            "refit accepts only line_source='pinnacle'; "
            "rotowire and proxy_line are refused"
        )
    margin = _residual(frame, "result_margin", "mean_margin_home")
    total = _residual(frame, "result_total", "mean_total")
    return {
        "margin_sd": _sample_sd(margin),
        "total_sd": _sample_sd(total),
        "margin_skew": _moment_skew(margin),
        "total_skew": _moment_skew(total),
        "margin_excess_kurtosis": _excess_kurtosis(margin),
        "total_excess_kurtosis": _excess_kurtosis(total),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report Pinnacle residual sds. Does not place bets "
            "or edit config unless --write."
        )
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="overwrite margin_sd and total_sd when n>=1000",
    )
    parser.add_argument("--log", default=None, help="Stage 5 sqlite path")
    parser.add_argument(
        "--report-dir",
        default=None,
        help="directory for the json report",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="config.yaml to read, and to edit with --write",
    )
    args = parser.parse_args(argv)

    if args.config:
        config_path = Path(args.config)
    else:
        config_path = Path(__file__).with_name("config.yaml")
    config = load_config(config_path)
    print_priors(config)

    log_path = resolve_log_path(config, args.log)
    if not log_path.is_file():
        print("pinnacle_settled_games=0")
        return 0

    connection = sqlite3.connect(log_path)
    try:
        cursor = connection.execute(_SELECT_PINNACLE, (PINNACLE,))
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
    finally:
        connection.close()
    frame = pd.DataFrame(rows, columns=columns)
    settled = _settled_pinnacle(frame)
    count = int(len(settled))
    print(f"pinnacle_settled_games={count}")
    if count < MIN_N_REPORT:
        return 0

    moments = residual_moments(settled)
    updating = bool(args.write) and count >= MIN_N_WRITE
    if args.write and count < MIN_N_WRITE:
        print(
            f"refusing --write: pinnacle_settled_games={count} < {MIN_N_WRITE}"
        )
    _write_report(args.report_dir, count, moments, updating)
    if args.write and count < MIN_N_WRITE:
        return 2
    if updating:
        _update_config(config_path, moments["margin_sd"], moments["total_sd"])
    return 0


def _settled_pinnacle(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    numeric = frame.copy()
    for column in _VALUE_COLUMNS:
        converted = pd.to_numeric(numeric[column], errors="coerce")
        original = numeric[column]
        bad = original.notna() & converted.isna()
        if bool(bad.any()):
            raise ValueError(f"{column} has non-numeric values")
        numeric[column] = converted
    mask = numeric.loc[:, list(_VALUE_COLUMNS)].notna().all(axis=1)
    return numeric.loc[mask].copy()


def _residual(frame: pd.DataFrame, result: str, mean: str) -> np.ndarray:
    values = frame[result].to_numpy(dtype=float) - frame[mean].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{result} residuals must be finite")
    return values


def _sample_sd(values: np.ndarray) -> float:
    if len(values) < 2:
        raise ValueError("need at least two residuals to estimate an sd")
    estimate = float(np.std(values, ddof=1))
    if estimate == 0.0 or not np.isfinite(estimate):
        raise ValueError("residual sd is zero")
    return estimate


def _moment_skew(values: np.ndarray) -> float:
    # Population Fisher-Pearson skew: m3 / m2 ** 1.5, divisor n.
    estimate = float(skew(values, bias=True))
    if not np.isfinite(estimate):
        raise ValueError("skew is not finite")
    return estimate


def _excess_kurtosis(values: np.ndarray) -> float:
    # Excess kurtosis: m4 / m2**2 - 3.
    estimate = float(kurtosis(values, fisher=True, bias=True))
    if not np.isfinite(estimate):
        raise ValueError("excess kurtosis is not finite")
    return estimate


def _write_report(
    report_dir: str | None,
    count: int,
    moments: dict[str, float],
    config_updated: bool,
) -> None:
    if report_dir:
        destination = Path(report_dir)
    else:
        destination = Path(__file__).with_name("reports")
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "line_source": PINNACLE,
        "n_pinnacle_settled": count,
        "margin_sd": moments["margin_sd"],
        "total_sd": moments["total_sd"],
        "margin_skew": moments["margin_skew"],
        "margin_excess_kurtosis": moments["margin_excess_kurtosis"],
        "total_skew": moments["total_skew"],
        "total_excess_kurtosis": moments["total_excess_kurtosis"],
        "min_n_report": MIN_N_REPORT,
        "min_n_write": MIN_N_WRITE,
        "config_updated": config_updated,
        "excluded_line_sources": ["rotowire", "proxy_line"],
        "sd_definition": "sample standard deviation with divisor n-1",
        "note": (
            "Fitted only on line_source=pinnacle. "
            "Rotowire and proxy_line rows are refused. "
            "Integer-spread push mass is not modeled."
        ),
    }
    (destination / REPORT_NAME).write_text(json.dumps(payload, indent=2) + "\n")


def _update_config(path: Path, margin_sd: float, total_sd: float) -> None:
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    payload["margin_sd"] = float(margin_sd)
    payload["total_sd"] = float(total_sd)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


if __name__ == "__main__":
    raise SystemExit(main())
