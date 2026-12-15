"""Game clock on cleaned play-by-play counts down from 12:00."""

import importlib.util
from pathlib import Path

import pandas as pd

from src.pbp_cleaning import _elapsed_tenths, format_game_clocks


def _elapsed_cs():
    # Importing the minutes package runs a broken package init.
    path = Path("src/features/minutes/pbp_role.py")
    spec = importlib.util.spec_from_file_location("pbp_role_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.elapsed_cs


def test_format_game_clocks_counts_down_from_twelve() -> None:
    clock = pd.Series(
        [
            "PT12M00.00S",
            "PT11M48.00S",
            "PT09M05.00S",
            "PT05M00.00S",
            "PT00M54.10S",
            "PT00M00.00S",
            "12:00",
            "0:54.1",
        ]
    )

    assert format_game_clocks(clock).tolist() == [
        "12:00",
        "11:48",
        "9:05",
        "5:00",
        "0:54.1",
        "0:00",
        "12:00",
        "0:54.1",
    ]


def test_elapsed_cs_reads_countdown_and_iso_clocks() -> None:
    period = pd.Series([1, 1, 1, 1])
    elapsed_cs = _elapsed_cs()
    countdown = elapsed_cs(pd.Series(["12:00", "11:48", "0:54.1", "0:00"]), period)
    iso = elapsed_cs(
        pd.Series(["PT12M00.00S", "PT11M48.00S", "PT00M54.10S", "PT00M00.00S"]),
        period,
    )

    assert countdown.tolist() == iso.tolist()
    assert countdown.tolist() == [0, 1_200, 66_590, 72_000]


def test_substitution_clock_accepts_the_countdown() -> None:
    assert _elapsed_tenths("g", 1, "12:00") == _elapsed_tenths("g", 1, "PT12M00.00S")
    assert _elapsed_tenths("g", 1, "0:54.1") == _elapsed_tenths("g", 1, "PT00M54.10S")
    assert _elapsed_tenths("g", 5, "5:00") == 4 * 12 * 60 * 10
