"""SD refit reads a Stage 5 log and refuses every non-Pinnacle row."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from refit_sds import MIN_N_REPORT, MIN_N_WRITE, main, residual_moments

PKG = Path(__file__).resolve().parents[1]

REPORT_NAME = "pinnacle_sd_report.json"


def test_thresholds_are_300_and_1000() -> None:
    assert MIN_N_REPORT == 300
    assert MIN_N_WRITE == 1000


def test_residual_moments_hand_calculation() -> None:
    # Residuals [1, 2, 3] (means stored as 0, results equal the residuals).
    # Sample sd: deviations -1, 0, 1; sum of squares = 2; divisor n-1 = 2; sd = 1.
    # Population moments m2 = 2/3, m3 = 0, m4 = 2/3.
    # skew = m3 / m2**1.5 = 0
    # excess kurtosis = m4 / m2**2 - 3 = (2/3) / (4/9) - 3 = 1.5 - 3 = -1.5
    frame = pd.DataFrame(
        {
            "game_id": ["a", "b", "c"],
            "line_source": ["pinnacle", "pinnacle", "pinnacle"],
            "mean_margin_home": [0.0, 0.0, 0.0],
            "mean_total": [0.0, 0.0, 0.0],
            "result_margin": [1.0, 2.0, 3.0],
            "result_total": [1.0, 2.0, 3.0],
        }
    )
    moments = residual_moments(frame)
    assert moments["margin_sd"] == pytest.approx(1.0)
    assert moments["total_sd"] == pytest.approx(1.0)
    assert moments["margin_skew"] == pytest.approx(0.0)
    assert moments["total_skew"] == pytest.approx(0.0)
    assert moments["margin_excess_kurtosis"] == pytest.approx(-1.5)
    assert moments["total_excess_kurtosis"] == pytest.approx(-1.5)


def test_residual_moments_refuse_rotowire_and_proxy_rows() -> None:
    frame = pd.DataFrame(
        {
            "game_id": ["a", "b"],
            "line_source": ["rotowire", "proxy_line"],
            "mean_margin_home": [0.0, 0.0],
            "mean_total": [0.0, 0.0],
            "result_margin": [1.0, 2.0],
            "result_total": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError):
        residual_moments(frame)


def _write_log(path: Path, rows: list[tuple]) -> None:
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE team_closing_lines (
            game_id TEXT NOT NULL,
            line_source TEXT NOT NULL,
            mean_margin_home REAL,
            mean_total REAL,
            result_margin REAL,
            result_total REAL
        )
        """
    )
    connection.executemany(
        """
        INSERT INTO team_closing_lines (
            game_id, line_source, mean_margin_home, mean_total,
            result_margin, result_total
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    connection.commit()
    connection.close()


def _pinnacle_rows(
    n: int,
    margin_value: float,
    total_value: float,
    source: str = "pinnacle",
) -> list[tuple]:
    rows = []
    for i in range(n):
        # Alternating residuals 0 and 1 around a closing mean of 0, by storing
        # the residual itself as the result and 0 as the closing mean.
        residual = float(i % 2)
        rows.append(
            (
                f"{source}-{i}",
                source,
                0.0,
                0.0,
                residual + margin_value,
                residual + total_value,
            )
        )
    return rows


def test_missing_log_prints_priors_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--log",
            str(tmp_path / "missing.sqlite"),
            "--report-dir",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr().out
    assert code == 0
    assert "margin_sd=12.5" in captured
    assert "total_sd=18" in captured
    assert "pinnacle_settled_games=0" in captured
    assert not (tmp_path / REPORT_NAME).exists()


def test_under_300_pinnacle_games_do_not_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "lines.sqlite"
    rows = _pinnacle_rows(299, 0.0, 0.0)
    rows.append(("unsettled", "pinnacle", 0.0, 0.0, None, None))
    rows.extend(_pinnacle_rows(50, 0.0, 0.0, source="rotowire"))
    _write_log(log, rows)
    code = main(["--log", str(log), "--report-dir", str(tmp_path), "--write"])
    captured = capsys.readouterr().out
    assert code == 0
    assert "pinnacle_settled_games=299" in captured
    assert not (tmp_path / REPORT_NAME).exists()


def test_report_uses_only_pinnacle_rows(tmp_path: Path) -> None:
    log = tmp_path / "lines.sqlite"
    rows = _pinnacle_rows(300, 0.0, 0.0)
    # Contaminants would dominate the sd if they were included.
    rows.extend(_pinnacle_rows(40, 500.0, -500.0, source="rotowire"))
    rows.extend(_pinnacle_rows(40, -400.0, 400.0, source="proxy_line"))
    _write_log(log, rows)
    report_dir = tmp_path / "reports"
    code = main(["--log", str(log), "--report-dir", str(report_dir)])
    assert code == 0
    report = json.loads((report_dir / REPORT_NAME).read_text())
    residuals = np.array([float(i % 2) for i in range(300)])
    assert report["n_pinnacle_settled"] == 300
    assert report["line_source"] == "pinnacle"
    assert report["config_updated"] is False
    assert report["margin_sd"] == pytest.approx(float(np.std(residuals, ddof=1)))
    assert report["total_sd"] == pytest.approx(float(np.std(residuals, ddof=1)))
    assert report["margin_skew"] == pytest.approx(0.0, abs=1e-9)
    package_config = (PKG / "config.yaml").read_bytes()
    assert package_config == (PKG / "config.yaml").read_bytes()


def test_write_refused_below_1000_and_allowed_at_1000(tmp_path: Path) -> None:
    package_before = (PKG / "config.yaml").read_bytes()
    log_300 = tmp_path / "n300.sqlite"
    _write_log(log_300, _pinnacle_rows(300, 0.0, 0.0))
    config_300 = tmp_path / "config300.yaml"
    config_300.write_text((PKG / "config.yaml").read_text())
    report_300 = tmp_path / "r300"
    code = main(
        [
            "--write",
            "--log",
            str(log_300),
            "--report-dir",
            str(report_300),
            "--config",
            str(config_300),
        ]
    )
    assert code == 2
    assert yaml.safe_load(config_300.read_text())["margin_sd"] == 12.5
    assert (report_300 / REPORT_NAME).exists()
    assert (PKG / "config.yaml").read_bytes() == package_before

    log_1000 = tmp_path / "n1000.sqlite"
    _write_log(log_1000, _pinnacle_rows(1000, 0.0, 0.0))
    config_1000 = tmp_path / "config1000.yaml"
    config_1000.write_text((PKG / "config.yaml").read_text())
    report_1000 = tmp_path / "r1000"
    code = main(
        [
            "--write",
            "--log",
            str(log_1000),
            "--report-dir",
            str(report_1000),
            "--config",
            str(config_1000),
        ]
    )
    assert code == 0
    loaded = yaml.safe_load(config_1000.read_text())
    residuals = np.array([float(i % 2) for i in range(1000)])
    expected_sd = float(np.std(residuals, ddof=1))
    assert loaded["margin_sd"] == pytest.approx(expected_sd)
    assert loaded["total_sd"] == pytest.approx(expected_sd)
    assert loaded["devig_method"] == "proportional"
    report = json.loads((report_1000 / REPORT_NAME).read_text())
    assert report["config_updated"] is True
    assert report["n_pinnacle_settled"] == 1000
    assert (PKG / "config.yaml").read_bytes() == package_before


def test_present_log_without_the_table_is_not_swallowed(tmp_path: Path) -> None:
    log = tmp_path / "empty.sqlite"
    connection = sqlite3.connect(log)
    connection.execute("CREATE TABLE unrelated (id INTEGER)")
    connection.commit()
    connection.close()
    with pytest.raises(sqlite3.OperationalError):
        main(["--log", str(log), "--report-dir", str(tmp_path)])


def test_module_entrypoint_tolerates_a_missing_default_log() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "refit_sds", "--log", "does-not-exist-stage5.sqlite"],
        cwd=PKG,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "margin_sd=12.5" in completed.stdout
    assert "total_sd=18" in completed.stdout
    assert "pinnacle_settled_games=0" in completed.stdout
