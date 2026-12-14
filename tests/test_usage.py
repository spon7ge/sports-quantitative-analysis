import pandas as pd

from game_simulation_engine.usage.usage import Usage


def _box():
    return pd.DataFrame({
        "game_id": ["g1", "g1"],
        "game_date": ["2026-12-10", "2026-12-10"],
        "team_id": [10, 10],
        "player_id": [1, 2],
        "min": [30.0, 18.0],
        "fga": [20.0, 8.0],
        "fta": [5.0, 2.0],
        "tov": [3.0, 1.0],
    })


def test_play_shares_use_gamelog_columns_and_sum_to_one():
    shares = Usage(_box()).play_shares(pd.Series({1: 36.0, 2: 24.0}), before="2026-12-13")

    assert list(shares.index) == [1, 2]
    assert abs(shares.sum() - 1) < 1e-9


def test_rotation_weight_matches_play_shares():
    usage = Usage(_box())
    minutes = pd.Series({1: 36.0, 2: 24.0})
    shares = usage.play_shares(minutes, before="2026-12-13")
    cum = usage.weight(
        usage.rotation_rates([1, 2], before="2026-12-13"),
        minutes.to_numpy(),
    )

    assert abs(cum[-1] - 1) < 1e-12
    assert all(abs(a - b) < 1e-12 for a, b in zip(cum, shares.cumsum()))


def test_from_logs_reads_the_player_gamelog_loader():
    rates = Usage.from_logs("2026-27").player_usage(before="2026-12-13")

    assert 1641705 in rates.index
    assert rates.between(0, 1).all()
