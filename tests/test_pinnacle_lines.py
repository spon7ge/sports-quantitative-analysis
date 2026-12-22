from game_simulation_engine.data.pinnacle_lines import pinnacle_pre_tip_lines
from src.scrapers.snapshot_io import write_snapshot


def _team_snapshot(fetched_at, start_time, home_spread, total, period=0, alternate=False):
    return {
        "fetched_at": fetched_at,
        "league": "nba",
        "games": [
            {
                "label": "Sacramento Kings vs Miami Heat",
                "start_time": start_time,
                "participants": ["Sacramento Kings", "Miami Heat"],
                "team_markets": {
                    "spread": [
                        {
                            "period": 1,
                            "is_alternate": False,
                            "lines": [
                                {
                                    "side": "home",
                                    "team": "Miami Heat",
                                    "points": -7.5,
                                    "american": -110,
                                },
                                {
                                    "side": "away",
                                    "team": "Sacramento Kings",
                                    "points": 7.5,
                                    "american": -110,
                                },
                            ],
                        },
                        {
                            "period": period,
                            "is_alternate": alternate,
                            "lines": [
                                {
                                    "side": "home",
                                    "team": "Miami Heat",
                                    "points": home_spread,
                                    "american": -110,
                                },
                                {
                                    "side": "away",
                                    "team": "Sacramento Kings",
                                    "points": -home_spread,
                                    "american": -110,
                                },
                            ],
                        },
                    ],
                    "total": [
                        {
                            "period": period,
                            "is_alternate": alternate,
                            "lines": [
                                {"side": "over", "points": total, "american": -110},
                                {"side": "under", "points": total, "american": -110},
                            ],
                        }
                    ],
                },
            }
        ],
    }


def test_pinnacle_pre_tip_lines_use_the_home_full_game_spread(tmp_path):
    folder = tmp_path / "pinnacle" / "nba"
    write_snapshot(
        folder / "pinnacle_nba_2026-12-20_140000_team.parquet",
        _team_snapshot(
            "2026-12-20T14:00:00-08:00",
            "2026-12-20T23:10:00Z",
            home_spread=-13.5,
            total=232.0,
        ),
    )

    spread, total = pinnacle_pre_tip_lines(
        tmp_path, home="MIA", away="SAC", slate_date="2026-12-20"
    )

    assert spread == -13.5
    assert total == 232.0


def test_pinnacle_pre_tip_lines_ignore_snapshots_after_tip_off(tmp_path):
    folder = tmp_path / "pinnacle" / "nba"
    write_snapshot(
        folder / "pinnacle_nba_2026-12-20_140000_team.parquet",
        _team_snapshot(
            "2026-12-20T14:00:00-08:00",
            "2026-12-20T23:10:00Z",
            home_spread=-13.5,
            total=232.0,
        ),
    )
    write_snapshot(
        folder / "pinnacle_nba_2026-12-20_160000_team.parquet",
        _team_snapshot(
            "2026-12-20T16:00:00-08:00",
            "2026-12-20T23:10:00Z",
            home_spread=-20.5,
            total=250.0,
        ),
    )

    spread, total = pinnacle_pre_tip_lines(
        tmp_path, home="MIA", away="SAC", slate_date="2026-12-20"
    )

    assert spread == -13.5
    assert total == 232.0


def test_pinnacle_pre_tip_lines_are_none_when_the_game_is_missing(tmp_path):
    spread, total = pinnacle_pre_tip_lines(
        tmp_path, home="MIA", away="SAC", slate_date="2026-12-20"
    )
    assert spread is None
    assert total is None


def test_pinnacle_pre_tip_lines_stay_on_the_slate_date(tmp_path):
    folder = tmp_path / "pinnacle" / "nba"
    write_snapshot(
        folder / "pinnacle_nba_2026-12-20_140000_team.parquet",
        _team_snapshot(
            "2026-12-20T14:00:00-08:00",
            "2026-12-20T23:10:00Z",
            home_spread=-13.5,
            total=232.0,
        ),
    )

    spread, total = pinnacle_pre_tip_lines(
        tmp_path, home="MIA", away="SAC", slate_date="2026-12-21"
    )

    assert spread is None
    assert total is None
