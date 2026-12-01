"""Weekly calibration, CLV, and the 1000-bet ROI gate."""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from rows import NOW, evaluation_row
from store import attach_close, init_log, record_actual, record_evaluation
from weekly_report import ROI_MIN_BETS, main, weekly_report


def _raw_implied(american: float) -> float:
    if american < 0:
        decimal = 1.0 + 100.0 / abs(american)
    else:
        decimal = 1.0 + american / 100.0
    return 1.0 / decimal


def test_empty_log_has_an_empty_reliability_table(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "empty.sqlite")
    try:
        record_evaluation(connection, evaluation_row())
        report = weekly_report(connection, now=NOW)
    finally:
        connection.close()
    assert report["calibration"]["bins"] == []
    assert report["calibration"]["n"] == 0
    assert report["sample_counts"]["calibration"] == 0
    text = report["text"]
    assert "No settled props; the reliability table is empty." in text
    assert text.index("Calibration") < text.index("CLV")


def test_reliability_bin_counts_realized_overs(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "cal.sqlite")
    try:
        over = record_evaluation(
            connection, evaluation_row(sim_p_over=0.62, sim_p_push=0.0, line=10)
        )
        under = record_evaluation(
            connection,
            evaluation_row(sim_p_over=0.66, sim_p_push=0.0, line=10, player_id="2"),
        )
        record_actual(connection, over["rowid"], 12)
        record_actual(connection, under["rowid"], 8)
        boundary = record_evaluation(
            connection,
            evaluation_row(sim_p_over=0.1, sim_p_push=0.0, line=10, player_id="3"),
        )
        record_actual(connection, boundary["rowid"], 11)
        report = weekly_report(connection, now=NOW)
    finally:
        connection.close()
    bins = {item["bin_low"]: item for item in report["calibration"]["bins"]}
    assert bins[0.6]["count"] == 2
    assert bins[0.6]["n_over"] == 1
    assert bins[0.6]["realized_over_rate"] == pytest.approx(0.5)
    assert bins[0.6]["mean_sim_p_over"] == pytest.approx((0.62 + 0.66) / 2)
    # 0.1 belongs to [0.1, 0.2), not the first bin.
    assert bins[0.1]["count"] == 1
    assert report["sample_counts"]["calibration"] == 3


def test_clv_excludes_paper_and_averages_line_and_implied_movement(
    tmp_path: Path,
) -> None:
    connection = init_log(tmp_path / "clv.sqlite")
    try:
        paper = record_evaluation(
            connection,
            evaluation_row(stake_or_paper_flag=50, line=10, price=-110),
        )
        attach_close(connection, paper["rowid"], close_line=14, close_american=-150)
        over = record_evaluation(
            connection,
            evaluation_row(
                stake_or_paper_flag=5,
                line=10,
                price=-110,
                side="over",
                player_id="over",
            ),
            paper=False,
        )
        attach_close(connection, over["rowid"], close_line=12, close_american=-120)
        under = record_evaluation(
            connection,
            evaluation_row(
                stake_or_paper_flag=9,
                line=10,
                price=-110,
                side="under",
                player_id="under",
            ),
            paper=False,
        )
        attach_close(connection, under["rowid"], close_line=12, close_american=-120)
        naked = record_evaluation(
            connection,
            evaluation_row(stake_or_paper_flag=3, player_id="naked"),
            paper=False,
        )
        assert naked["close_line"] is None
        report = weekly_report(connection, now=NOW)
    finally:
        connection.close()
    assert report["clv"]["n"] == 2
    assert report["sample_counts"]["clv"] == 2
    assert report["sample_counts"]["paper"] == 1
    assert report["clv"]["mean_line_movement"] == pytest.approx(0.0)
    implied = _raw_implied(-120) - _raw_implied(-110)
    assert report["clv"]["mean_implied_probability_movement"] == pytest.approx(implied)
    assert report["clv"]["paper_excluded"] is True


def test_close_is_not_written_at_insert(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "close.sqlite")
    try:
        with pytest.raises(ValueError):
            record_evaluation(
                connection,
                evaluation_row(close_line=22.5, close_american=-130),
            )
        stored = record_evaluation(
            connection,
            evaluation_row(stake_or_paper_flag=1),
            paper=False,
        )
        assert stored["close_line"] is None
        assert stored["close_american"] is None
        attached = attach_close(
            connection, stored["rowid"], close_line=26.5, close_american=-125
        )
        assert attached["close_line"] == pytest.approx(26.5)
        with pytest.raises(ValueError):
            attach_close(
                connection, stored["rowid"], close_line=27.5, close_american=-140
            )
    finally:
        connection.close()


def test_roi_with_three_bets_is_not_evidence(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "roi3.sqlite")
    try:
        for player, actual, stake in (("a", 30, 1), ("b", 30, 50), ("c", 10, 1)):
            stored = record_evaluation(
                connection,
                evaluation_row(
                    player_id=player,
                    stake_or_paper_flag=stake,
                    line=25.5,
                    price=100,
                    sim_p_over=0.55,
                    sim_p_push=0.0,
                ),
                paper=False,
            )
            record_actual(connection, stored["rowid"], actual)
        # A winning paper row must not enter the ROI sample.
        paper = record_evaluation(
            connection,
            evaluation_row(player_id="paper", line=25.5, price=100, sim_p_push=0.0),
        )
        record_actual(connection, paper["rowid"], 40)
        # Outside the trailing week.
        old = record_evaluation(
            connection,
            evaluation_row(
                player_id="old",
                decision_ts=NOW - timedelta(days=8),
                snapshot_ts=NOW - timedelta(days=8, hours=1),
                stake_or_paper_flag=1,
                line=25.5,
                price=100,
                sim_p_push=0.0,
            ),
            paper=False,
        )
        record_actual(connection, old["rowid"], 40)
        report = weekly_report(connection, now=NOW)
    finally:
        connection.close()
    assert report["roi"]["sample_count"] == 3
    assert report["roi"]["is_evidence"] is False
    assert report["roi"]["point_estimate"] is None
    assert report["roi"]["confidence_interval"] is None
    assert report["sample_counts"]["roi"] == 3
    text = report["text"]
    assert "ROI is not evidence" in text
    calibration_at = text.index("Calibration")
    clv_at = text.index("CLV")
    refusal_at = text.index("ROI is not evidence")
    assert calibration_at < clv_at < refusal_at
    assert "confidence interval" not in text.lower()
    roi_section = text.split("ROI", 1)[1]
    assert "point estimate" not in roi_section.lower()


def test_roi_confidence_interval_requires_1000_flat_stakes(tmp_path: Path) -> None:
    assert ROI_MIN_BETS == 1000
    connection = init_log(tmp_path / "roi1000.sqlite")
    try:
        for index in range(1000):
            win = index % 2 == 0
            stored = record_evaluation(
                connection,
                evaluation_row(
                    player_id=str(index),
                    stake_or_paper_flag=100 if win else 1,
                    line=10,
                    price=100,
                    side="over",
                    sim_p_over=0.5,
                    sim_p_push=0.0,
                ),
                paper=False,
            )
            record_actual(connection, stored["rowid"], 11 if win else 9)
        report = weekly_report(connection, now=NOW)
    finally:
        connection.close()
    assert report["roi"]["sample_count"] == 1000
    assert report["roi"]["is_evidence"] is True
    assert report["roi"]["point_estimate"] == pytest.approx(0.0)
    low, high = report["roi"]["confidence_interval"]
    returns = [1.0, -1.0] * 500
    sd = statistics.stdev(returns)
    half = 1.96 * sd / math.sqrt(1000)
    assert low == pytest.approx(-half)
    assert high == pytest.approx(half)
    assert "confidence interval" in report["text"].lower()
    assert report["text"].index("Calibration") < report["text"].index("CLV")


def test_naive_now_is_rejected(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "now.sqlite")
    try:
        with pytest.raises(ValueError):
            weekly_report(connection, now=NOW.replace(tzinfo=None))
    finally:
        connection.close()


def test_cli_prints_the_report_without_creating_a_missing_log(tmp_path: Path) -> None:
    missing = tmp_path / "missing.sqlite"
    code = main(
        ["--log", str(missing), "--now", "2026-11-29T18:00:00+00:00"]
    )
    assert code == 0
    assert not missing.exists()
    script = Path(__file__).resolve().parents[1] / "weekly_report.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--log",
            str(missing),
            "--now",
            "2026-11-29T18:00:00+00:00",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "No settled props; the reliability table is empty." in completed.stdout
    assert "ROI is not evidence" in completed.stdout
    assert not missing.exists()
    repo = Path(__file__).resolve().parents[3]
    assert not (
        repo / "nba_simulator_v2" / "05_team_line_log" / "team_closing_lines.sqlite"
    ).exists()
