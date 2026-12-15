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


def test_built_player_game_counts_replace_the_minutes_estimate():
    counts = pd.DataFrame(
        {
            "game_id": ["g1", "g1"],
            "player_id": [1, 2],
            "plays": [10.0, 2.0],
            "on_court_plays": [20.0, 20.0],
        }
    )

    usage = Usage(_box(), pbp=counts)
    raw = usage.box.set_index("player_id")

    assert raw.loc[1, "plays"] == 10
    assert raw.loc[2, "on_court_plays"] == 20
    # Box score would give player 1 about 20 / 48 of a shared play total, not 10 of 20.
    assert raw.loc[1, "plays"] != raw.loc[1, "fga"] + 0.44 * raw.loc[1, "fta"] + raw.loc[1, "tov"]


def test_from_logs_reads_built_player_game_on_court_plays():
    usage = Usage.from_logs("2026-27")
    box = usage.box
    team = box.groupby(["game_id", "team_id"])[["plays", "min"]].transform("sum")
    estimate = team["plays"] * box["min"] / (team["min"] / 5)

    assert (box["on_court_plays"] - estimate).abs().gt(1e-6).any()
