"""Weekly calibration, CLV, and a flat-stake ROI that is gated at 1000 bets.

Printing this report does not place a bet. Paper rows are excluded from CLV
and from ROI. Below 1000 non-paper settled bets, ROI is not evidence.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

from store import DEFAULT_LOG_PATH, PAPER_FLAG, to_utc_iso

ROI_MIN_BETS = 1000
WINDOW_DAYS = 7
_Z_95 = 1.96
_EMPTY_CALIBRATION = "No settled props; the reliability table is empty."
_ROI_REFUSAL = (
    "ROI is not evidence when fewer than 1000 non-paper settled bets "
    "are in the sample."
)


def weekly_report(
    connection: sqlite3.Connection,
    *,
    now: datetime | str,
) -> dict[str, object]:
    """Report the trailing 7 days of prop evaluations ending at ``now``.

    ``now`` must be timezone-aware. Rows are selected on ``decision_ts``.
    Calibration leads, then CLV, then ROI. ROI is a flat 1-unit stake and is
    omitted as a point estimate when the non-paper settled sample is below
    1000. The sample count is still reported.
    """
    as_of = to_utc_iso(now, "now")
    start_moment = _parse_utc(as_of) - timedelta(days=WINDOW_DAYS)
    window_start = to_utc_iso(start_moment, "window_start")
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """
        SELECT rowid, * FROM prop_evaluations
        WHERE decision_ts <= ? AND decision_ts >= ?
        """,
        (as_of, window_start),
    ).fetchall()
    packed = [{key: row[key] for key in row.keys()} for row in rows]
    return _assemble(packed, as_of=as_of, window_start=window_start)


def main(argv: list[str] | None = None) -> int:
    """Print the weekly report. A missing log is not created."""
    parser = argparse.ArgumentParser(
        description="Print the weekly evaluation report. Does not place a bet."
    )
    parser.add_argument(
        "--log",
        default=None,
        help="sqlite path; a missing file is left uncreated",
    )
    parser.add_argument("--now", default=None, help="aware UTC ISO-8601 timestamp")
    args = parser.parse_args(argv)
    now: datetime | str
    if args.now is None:
        now = datetime.now(UTC)
    else:
        now = args.now
    path = Path(args.log) if args.log else DEFAULT_LOG_PATH
    if not path.is_file():
        report = _assemble(
            [],
            as_of=to_utc_iso(now, "now"),
            window_start=_window_start(now),
        )
        print(report["text"], end="")
        return 0
    connection = sqlite3.connect(path)
    try:
        report = weekly_report(connection, now=now)
    finally:
        connection.close()
    print(report["text"], end="")
    return 0


def _window_start(now: datetime | str) -> str:
    as_of = to_utc_iso(now, "now")
    return to_utc_iso(_parse_utc(as_of) - timedelta(days=WINDOW_DAYS), "window_start")


def _assemble(
    rows: list[dict[str, object]],
    *,
    as_of: str,
    window_start: str,
) -> dict[str, object]:
    calibration = _calibration(rows)
    clv = _clv(rows)
    roi = _roi(rows)
    paper = sum(1 for row in rows if row["stake_or_paper_flag"] == PAPER_FLAG)
    sample_counts = {
        "calibration": calibration["n"],
        "clv": clv["n"],
        "roi": roi["sample_count"],
        "evaluations": len(rows),
        "paper": paper,
    }
    text = _render(
        as_of=as_of,
        window_start=window_start,
        calibration=calibration,
        clv=clv,
        roi=roi,
        sample_counts=sample_counts,
    )
    return {
        "as_of": as_of,
        "window_start": window_start,
        "window_days": WINDOW_DAYS,
        "calibration": calibration,
        "clv": clv,
        "roi": roi,
        "sample_counts": sample_counts,
        "text": text,
    }


def _calibration(rows: list[dict[str, object]]) -> dict[str, object]:
    settled = [row for row in rows if row["actual"] is not None]
    if not settled:
        return {"n": 0, "bins": [], "note": _EMPTY_CALIBRATION}
    grouped: dict[int, list[dict[str, object]]] = {index: [] for index in range(10)}
    for row in settled:
        grouped[_bin_index(float(row["sim_p_over"]))].append(row)
    bins = []
    for index in range(10):
        members = grouped[index]
        count = len(members)
        n_over = sum(
            1
            for item in members
            if float(item["actual"]) > float(item["line"])
        )
        bins.append(
            {
                "bin_low": index / 10,
                "bin_high": (index + 1) / 10,
                "count": count,
                "n_over": n_over,
                "mean_sim_p_over": (
                    sum(float(item["sim_p_over"]) for item in members) / count
                    if count
                    else None
                ),
                "realized_over_rate": (n_over / count if count else None),
            }
        )
    return {"n": len(settled), "bins": bins, "note": ""}


def _clv(rows: list[dict[str, object]]) -> dict[str, object]:
    qualified = [
        row
        for row in rows
        if row["stake_or_paper_flag"] != PAPER_FLAG
        and row["close_line"] is not None
        and row["close_american"] is not None
    ]
    if not qualified:
        return {
            "n": 0,
            "mean_line_movement": None,
            "mean_implied_probability_movement": None,
            "paper_excluded": True,
        }
    line_moves = [
        _line_movement(str(row["side"]), float(row["line"]), float(row["close_line"]))
        for row in qualified
    ]
    implied_moves = [
        _raw_implied(float(row["close_american"])) - _raw_implied(float(row["price"]))
        for row in qualified
    ]
    return {
        "n": len(qualified),
        "mean_line_movement": statistics.fmean(line_moves),
        "mean_implied_probability_movement": statistics.fmean(implied_moves),
        "paper_excluded": True,
    }


def _roi(rows: list[dict[str, object]]) -> dict[str, object]:
    settled = [
        row
        for row in rows
        if row["stake_or_paper_flag"] != PAPER_FLAG and row["actual"] is not None
    ]
    sample_count = len(settled)
    payload: dict[str, object] = {
        "sample_count": sample_count,
        "min_sample": ROI_MIN_BETS,
        "is_evidence": False,
        "point_estimate": None,
        "confidence_interval": None,
    }
    if sample_count < ROI_MIN_BETS:
        return payload
    profits = [
        _unit_profit(
            str(row["side"]),
            float(row["line"]),
            float(row["actual"]),
            float(row["price"]),
        )
        for row in settled
    ]
    estimate = statistics.fmean(profits)
    deviation = statistics.stdev(profits)
    half = _Z_95 * deviation / math.sqrt(sample_count)
    payload["is_evidence"] = True
    payload["point_estimate"] = estimate
    payload["confidence_interval"] = [estimate - half, estimate + half]
    return payload


def _render(
    *,
    as_of: str,
    window_start: str,
    calibration: dict[str, object],
    clv: dict[str, object],
    roi: dict[str, object],
    sample_counts: dict[str, int],
) -> str:
    lines = [
        f"as_of: {as_of}",
        f"window_start: {window_start}",
        "Calibration",
        f"n={calibration['n']}",
    ]
    if calibration["n"] == 0:
        lines.append(_EMPTY_CALIBRATION)
    else:
        for item in calibration["bins"]:  # type: ignore[union-attr]
            if item["count"] == 0:
                continue
            lines.append(
                "bin [{low:.1f}, {high:.1f}) count={count} "
                "mean_sim_p_over={mean} realized_over_rate={rate} "
                "n_over={n_over}".format(
                    low=item["bin_low"],
                    high=item["bin_high"],
                    count=item["count"],
                    mean=item["mean_sim_p_over"],
                    rate=item["realized_over_rate"],
                    n_over=item["n_over"],
                )
            )
    lines.append("CLV")
    lines.append(f"n={clv['n']}")
    if clv["n"]:
        lines.append(f"mean_line_movement={clv['mean_line_movement']}")
        lines.append(
            "mean_implied_probability_movement="
            f"{clv['mean_implied_probability_movement']}"
        )
    lines.append("Paper rows are excluded from CLV and ROI.")
    lines.append("ROI")
    lines.append(f"sample_count={roi['sample_count']}")
    if roi["is_evidence"]:
        low, high = roi["confidence_interval"]  # type: ignore[misc]
        lines.append(f"flat-stake ROI point estimate: {roi['point_estimate']}")
        lines.append(f"95% confidence interval: [{low}, {high}]")
    else:
        lines.append(_ROI_REFUSAL)
    lines.append(
        "sample_counts "
        f"calibration={sample_counts['calibration']} "
        f"clv={sample_counts['clv']} "
        f"roi={sample_counts['roi']} "
        f"evaluations={sample_counts['evaluations']} "
        f"paper={sample_counts['paper']}"
    )
    return "\n".join(lines) + "\n"


def _bin_index(probability: float) -> int:
    # 1e-9 keeps a value that lands on a tenth in that tenth's bin.
    index = int(math.floor(probability * 10 + 1e-9))
    if index >= 10:
        return 9
    if index < 0:
        raise ValueError("sim_p_over is outside [0, 1]")
    return index


def _line_movement(side: str, line: float, close_line: float) -> float:
    if side == "over":
        return close_line - line
    if side == "under":
        return line - close_line
    raise ValueError("side must be 'over' or 'under'")


def _raw_implied(american: float) -> float:
    """Raw implied probability, 1/decimal, with no de-vig."""
    if american < 0:
        decimal = 1.0 + 100.0 / abs(american)
    else:
        decimal = 1.0 + american / 100.0
    return 1.0 / decimal


def _unit_profit(side: str, line: float, actual: float, price: float) -> float:
    """Flat 1-unit profit. The stored stake is ignored on purpose."""
    if actual == line:
        return 0.0
    won = (side == "over" and actual > line) or (side == "under" and actual < line)
    if not won:
        return -1.0
    if price < 0:
        return 100.0 / abs(price)
    return price / 100.0


def _parse_utc(text: str) -> datetime:
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("now rejects naive timestamps; pass UTC")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
