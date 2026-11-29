"""Expected value, sampling bound, and a card that can lose one pick."""

import numpy as np
import pandas as pd
import pytest

from card import covers_one_loss, diversify, is_upcoming, price_main_lines, quote_side, strip_generation


def test_an_empty_offer_table_keeps_columns_when_filtered():
    offers = pd.DataFrame(columns=["book", "game", "player_id", "stat", "line", "side", "american"])
    priced = price_main_lines(offers, {})
    survivors = priced[priced["survives_sampling"].astype(bool)]
    assert survivors.empty
    assert "ev_per_dollar" in survivors.columns


def test_a_game_is_upcoming_only_when_the_tip_is_still_ahead():
    assert is_upcoming("2026-11-28T22:10:00Z", "2026-11-28T05:03:00Z")
    assert not is_upcoming("2026-11-28T02:40:00Z", "2026-11-28T05:03:00Z")
    assert not is_upcoming("2026-11-28T02:40:00+00:00", "2026-11-27T18:40:00-08:00")


def test_a_generational_suffix_is_removed_and_a_bare_name_stays():
    assert strip_generation("jaime jaquez jr") == "jaime jaquez"
    assert strip_generation("derrick jones jr") == "derrick jones"
    assert strip_generation("jalen brunson") == "jalen brunson"
    with pytest.raises(ValueError, match="suffix"):
        strip_generation("jr")


def test_an_even_over_at_plus_money_has_zero_expected_profit():
    quote = quote_side(np.array([6, 6, 4, 4]), line=5.5, american=100, side="over")
    assert quote["p_side"] == pytest.approx(0.5)
    assert quote["ev_per_dollar"] == pytest.approx(0.0)


def test_a_push_returns_the_stake():
    quote = quote_side(np.array([10, 10, 5]), line=10, american=100, side="over")
    assert quote["p_push"] == pytest.approx(2 / 3)
    assert quote["ev_per_dollar"] == pytest.approx(-1 / 3)


def test_a_certain_favorite_earns_the_minus_price():
    quote = quote_side(np.full(20, 8), line=5.5, american=-110, side="over")
    assert quote["ev_per_dollar"] == pytest.approx(100 / 110)
    assert quote["survives_sampling"]


def test_a_thin_edge_in_a_short_sample_does_not_survive():
    values = np.array([6] * 11 + [4] * 9)
    quote = quote_side(values, line=5.5, american=100, side="over")
    assert quote["ev_per_dollar"] == pytest.approx(0.1)
    assert not quote["survives_sampling"]
    assert quote["ev_lower_95"] < 0


def test_a_missing_side_or_a_zero_price_is_rejected():
    with pytest.raises(ValueError, match="side"):
        quote_side(np.array([1.0]), line=0.5, american=-110, side="push")
    with pytest.raises(ValueError, match="price"):
        quote_side(np.array([1.0]), line=0.5, american=0, side="over")


def test_the_balanced_line_is_the_one_priced():
    offers = pd.DataFrame(
        [
            {"book": "A", "game": "G", "player_id": 1, "stat": "points", "line": 9.5, "side": "over", "american": -300},
            {"book": "A", "game": "G", "player_id": 1, "stat": "points", "line": 9.5, "side": "under", "american": 240},
            {"book": "A", "game": "G", "player_id": 1, "stat": "points", "line": 14.5, "side": "over", "american": -110},
            {"book": "A", "game": "G", "player_id": 1, "stat": "points", "line": 14.5, "side": "under", "american": -110},
        ]
    )
    samples = {("G", 1, "points"): np.array([16, 16, 16, 10])}
    priced = price_main_lines(offers, samples)
    assert set(priced["line"]) == {14.5}
    assert len(priced) == 2


def test_one_loss_needs_the_other_edges_to_cover_a_unit():
    assert covers_one_loss(np.array([0.4, 0.4, 0.4, 0.4]))
    assert not covers_one_loss(np.array([0.4, 0.4, 0.4]))
    assert not covers_one_loss(np.array([2.0]))


def test_the_card_takes_one_pick_per_game_and_player():
    rows = []
    for game, player, ev in (
        ("A", 1, 0.50),
        ("A", 2, 0.40),
        ("B", 3, 0.30),
        ("C", 1, 0.20),
    ):
        rows.append(
            {
                "game": game,
                "player_id": player,
                "stat": "points",
                "side": "over",
                "ev_per_dollar": ev,
                "survives_sampling": True,
            }
        )
    card, covers = diversify(pd.DataFrame(rows), max_picks=8)
    assert list(card["game"]) == ["A", "B"]
    assert list(card["player_id"]) == [1, 3]
    assert not covers


def test_adding_games_continues_until_one_loss_is_covered():
    rows = [
        {"game": f"G{i}", "player_id": i, "stat": "points", "side": "under", "ev_per_dollar": 0.25, "survives_sampling": True}
        for i in range(6)
    ]
    card, covers = diversify(pd.DataFrame(rows), max_picks=8)
    assert len(card) == 5
    assert covers
