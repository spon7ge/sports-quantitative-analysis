import pandas as pd

from game_simulation_engine.minutes.minutes_report import BAR_WIDTH, gap_chart, progress_line


def test_progress_line_fills_bar_and_estimates_time_left():
    line = progress_line(done=7, total=28, label="2023-04", elapsed_s=21)

    assert "█" * 10 + "░" * 30 in line
    assert "7/28" in line and "2023-04" in line
    assert "~63s left" in line


def test_gap_chart_marks_months_against_target():
    results = pd.DataFrame({"month": ["2024-11", "2024-12", "2025-01"], "gap": [1.0, 0.25, -0.1]})

    lines = gap_chart(results, target=0.5).splitlines()

    assert "target 0.5" in lines[0]
    assert lines[1].startswith("2024-11  " + "█" * BAR_WIDTH) and lines[1].endswith("✓")
    assert lines[2].startswith("2024-12  " + "█" * 10) and lines[2].endswith("✗")
    assert "│" in lines[2] and lines[3].endswith("✗")
