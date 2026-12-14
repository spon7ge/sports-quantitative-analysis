from game_simulation_engine.scoring.scoring import Scoring


def test_from_logs_reads_the_three_point_columns():
    rates = Scoring.from_logs("2026-27").player_rates(before="2026-12-13")

    mix = ["tov", "ft_trip", "fg2", "fg3"]
    assert set(mix + ["fg2_pct", "fg3_pct", "ft_pct"]) <= set(rates.columns)
    assert (rates[mix].sum(axis=1) - 1).abs().max() < 1e-6
    assert rates[["fg2_pct", "fg3_pct", "ft_pct"]].apply(lambda col: col.between(0, 1).all()).all()
