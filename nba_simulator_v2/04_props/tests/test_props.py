"""Prop probabilities from joint simulated draws. No prices are invented."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from config import (
    devig_method,
    draws_backtest,
    draws_live,
    edge_threshold,
    k,
)
from props import (
    break_even_over,
    evaluate_props,
    joint_correlation,
    mc_se_ratio,
    price_prop,
    prop_probabilities,
)

BASE_STATS = (
    "PTS",
    "FGM",
    "FGA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
    "MIN",
)


def make_draws(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        row = {column: 0 for column in BASE_STATS}
        row.update(record)
        rows.append(row)
    return pd.DataFrame(rows)


def counting_draws(
    values: list[int],
    *,
    player_id: int = 1,
    game_id: int = 10,
    stat: str = "PTS",
    team_id: int = 100,
) -> pd.DataFrame:
    records = []
    for draw_id, value in enumerate(values):
        records.append(
            {
                "game_id": game_id,
                "draw_id": draw_id,
                "player_id": player_id,
                "team_id": team_id,
                stat: value,
            }
        )
    return make_draws(records)


def test_config_defaults_are_declared_not_a_fitted_sample_size() -> None:
    assert draws_live == 10_000
    assert draws_backtest == 2_000
    assert k == 2
    assert edge_threshold == 0.02
    assert devig_method == "proportional"


def test_half_point_line_has_zero_push_and_probabilities_sum_to_one() -> None:
    # Integer counting stats cannot land on 10.5, so the push rate is zero.
    draws = counting_draws([10, 11, 9, 12])
    result = prop_probabilities(draws, 1, "PTS", 10.5)
    assert result["p_over"] == 0.5
    assert result["p_push"] == 0.0
    assert result["p_under"] == 0.5
    assert result["p_over"] + result["p_push"] + result["p_under"] == pytest.approx(
        1.0, abs=1e-12
    )
    assert result["n_draws"] == 4
    assert result["seed"] is None
    assert result["mc_se"] == pytest.approx(math.sqrt(0.5 * 0.5 / 4), abs=1e-12)
    assert result["mc_se"] == 0.25


def test_whole_number_line_including_float_keeps_push_mass() -> None:
    draws = counting_draws([10, 10, 11, 9])
    as_int = prop_probabilities(draws, 1, "PTS", 10)
    as_float = prop_probabilities(draws, 1, "PTS", 10.0)
    assert as_int["p_over"] == 0.25
    assert as_int["p_push"] == 0.5
    assert as_int["p_under"] == 0.25
    assert as_float == as_int
    assert as_int["p_over"] + as_int["p_push"] + as_int["p_under"] == pytest.approx(
        1.0, abs=1e-12
    )
    # SE is the binomial SE of the over rate, not of the no-push conditional.
    assert as_int["mc_se"] == pytest.approx(math.sqrt(0.25 * 0.75 / 4), abs=1e-12)


def test_half_point_exact_tie_is_rejected_so_probabilities_still_partition() -> None:
    draws = counting_draws([10.5, 11.0], stat="MIN")
    with pytest.raises(ValueError, match="half-point"):
        prop_probabilities(draws, 1, "MIN", 10.5)


def test_combo_stats_are_row_sums_not_new_draws() -> None:
    draws = make_draws(
        [
            {
                "game_id": 10,
                "draw_id": 0,
                "player_id": 1,
                "team_id": 100,
                "PTS": 10,
                "REB": 3,
                "AST": 2,
            },
            {
                "game_id": 10,
                "draw_id": 1,
                "player_id": 1,
                "team_id": 100,
                "PTS": 8,
                "REB": 1,
                "AST": 1,
            },
        ]
    )
    # PRA is 15 and 10. A 14.5 line is over then under. PTS alone would be under.
    result = prop_probabilities(draws, 1, "PRA", 14.5)
    assert result["p_over"] == 0.5
    assert result["p_push"] == 0.0
    assert result["p_under"] == 0.5
    pairs = {
        "P+R": (13, 9),
        "P+A": (12, 9),
        "R+A": (5, 2),
    }
    for stat, (first, second) in pairs.items():
        priced = prop_probabilities(draws, 1, stat, (first + second) / 2)
        assert priced["p_over"] == 0.5
        assert priced["p_push"] == 0.0
        assert priced["n_draws"] == 2


def test_fewer_than_two_draws_raises() -> None:
    draws = counting_draws([10])
    with pytest.raises(ValueError, match="n"):
        prop_probabilities(draws, 1, "PTS", 9.5)


def test_missing_player_raises() -> None:
    draws = counting_draws([10, 11])
    with pytest.raises(ValueError, match="player"):
        prop_probabilities(draws, 99, "PTS", 10.5)


def test_unknown_stat_raises() -> None:
    draws = counting_draws([10, 11])
    with pytest.raises(ValueError, match="stat"):
        prop_probabilities(draws, 1, "pts", 10.5)


def test_duplicate_draw_rows_raise() -> None:
    draws = counting_draws([10, 11])
    duplicated = pd.concat([draws, draws.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="draw"):
        prop_probabilities(duplicated, 1, "PTS", 10.5)


def test_probabilities_do_not_depend_on_row_order_or_seed_passthrough() -> None:
    draws = counting_draws([10, 11, 9, 12, 8])
    shuffled = draws.sample(frac=1.0, random_state=0).reset_index(drop=True)
    base = prop_probabilities(draws, 1, "PTS", 9.5)
    again = prop_probabilities(shuffled, 1, "PTS", 9.5, seed=11)
    assert again["p_over"] == base["p_over"]
    assert again["p_push"] == base["p_push"]
    assert again["p_under"] == base["p_under"]
    assert again["mc_se"] == base["mc_se"]
    assert base["seed"] is None
    assert again["seed"] == 11
    assert draws["PTS"].tolist() == [10, 11, 9, 12, 8]


def test_break_even_over_removes_push_mass() -> None:
    assert break_even_over(0.4, 0.2) == 0.5
    assert break_even_over(0.4, 0.0) == 0.4
    with pytest.raises(ValueError, match="push"):
        break_even_over(0.0, 1.0)


def test_proportional_devig_even_money_is_one_half() -> None:
    # Same worked example as Stage 0: -110/-110 -> 0.5/0.5.
    priced = price_prop(
        0.6,
        0.0,
        mc_se=0.0,
        over_american=-110,
        under_american=-110,
    )
    assert priced["devig_method"] == "proportional"
    assert priced["one_sided"] is False
    assert priced["p_implied_over"] == 0.5
    assert priced["p_implied_under"] == 0.5
    assert priced["edge_over"] == pytest.approx(0.1, abs=1e-12)
    assert priced["edge_under"] == pytest.approx(-0.1, abs=1e-12)


def test_proportional_devig_matches_stage0_minus_150_plus_130() -> None:
    raw_fav = 0.6
    raw_dog = 1 / 2.3
    total = raw_fav + raw_dog
    priced = price_prop(
        0.7,
        0.0,
        mc_se=0.0,
        over_american=-150,
        under_american=130,
    )
    assert priced["p_implied_over"] == pytest.approx(raw_fav / total, abs=1e-12)
    assert priced["p_implied_under"] == pytest.approx(raw_dog / total, abs=1e-12)
    assert priced["p_implied_over"] + priced["p_implied_under"] == pytest.approx(1.0)
    assert priced["one_sided"] is False


def test_one_sided_under_does_not_invent_an_over_price() -> None:
    priced = price_prop(
        0.4,
        0.0,
        mc_se=0.0,
        over_american=None,
        under_american=-110,
    )
    assert priced["one_sided"] is True
    assert priced["devig_method"] is None
    assert priced["p_implied_over"] is None
    assert priced["edge_over"] is None
    assert priced["lean_over"] is False
    assert priced["p_implied_under"] == pytest.approx(11 / 21, abs=1e-12)
    # Break-even under is 0.6. Raw -110 is 11/21, and 0.6 - 11/21 clears 0.02.
    assert priced["edge_under"] == pytest.approx(0.6 - 11 / 21, abs=1e-12)
    assert priced["lean_under"] is True


def test_one_sided_quote_is_raw_implied_and_does_not_invent_the_other_side() -> None:
    # Inventing a matching -110 and de-vigging would yield 0.5. Raw -110 is 11/21.
    priced = price_prop(
        0.7,
        0.0,
        mc_se=0.0,
        over_american=-110,
        under_american=None,
    )
    assert priced["one_sided"] is True
    assert priced["devig_method"] is None
    assert priced["p_implied_over"] == pytest.approx(11 / 21, abs=1e-12)
    assert priced["p_implied_over"] != pytest.approx(0.5)
    assert priced["p_implied_under"] is None
    assert priced["edge_under"] is None
    assert priced["lean_under"] is False
    assert priced["edge_over"] == pytest.approx(0.7 - 11 / 21, abs=1e-12)


def test_neither_side_has_no_implied_price_and_no_lean() -> None:
    priced = price_prop(0.99, 0.0, mc_se=0.0, over_american=None, under_american=pd.NA)
    assert priced["one_sided"] is False
    assert priced["p_implied_over"] is None
    assert priced["p_implied_under"] is None
    assert priced["edge_over"] is None
    assert priced["edge_under"] is None
    assert priced["lean_over"] is False
    assert priced["lean_under"] is False
    assert priced["devig_method"] is None


def test_push_edge_uses_break_even_not_raw_over_rate() -> None:
    # p_over=0.3, p_push=0.2 -> break-even over is 0.375, not 0.3.
    priced = price_prop(
        0.3,
        0.2,
        mc_se=0.0,
        over_american=-110,
        under_american=-110,
    )
    assert priced["edge_over"] == pytest.approx(0.375 - 0.5, abs=1e-12)
    assert priced["edge_under"] == pytest.approx(0.625 - 0.5, abs=1e-12)
    assert priced["edge_over"] + priced["edge_under"] == pytest.approx(0.0, abs=1e-12)


def test_lean_is_strict_and_must_clear_threshold_and_monte_carlo_gate() -> None:
    # 0.52 - 0.5 is the edge against a 0.5 implied price. Passing that exact
    # difference as the threshold locks the strict inequality: equal does not lean.
    exact_edge = 0.52 - 0.5
    tied = price_prop(
        0.52,
        0.0,
        mc_se=0.0,
        over_american=-110,
        under_american=-110,
        edge_threshold=exact_edge,
        k=2.0,
    )
    assert tied["edge_over"] == exact_edge
    assert tied["edge_over"] == pytest.approx(0.02, abs=1e-12)
    assert tied["lean_over"] is False

    cleared = price_prop(
        0.53,
        0.0,
        mc_se=0.0,
        over_american=-110,
        under_american=-110,
    )
    assert cleared["edge_over"] == pytest.approx(0.03, abs=1e-12)
    assert cleared["lean_over"] is True
    assert cleared["lean_under"] is False

    # edge 0.03 is above 0.02 but below k * mc_se = 0.04.
    blocked = price_prop(
        0.53,
        0.0,
        mc_se=0.02,
        over_american=-110,
        under_american=-110,
        edge_threshold=0.02,
        k=2.0,
    )
    assert blocked["lean_over"] is False


def test_threshold_binds_when_monte_carlo_gate_is_tighter_noise() -> None:
    # n=500, 475 draws over a 0.5 line. p_over=0.95.
    # SE = sqrt(0.95*0.05/500) and 2*SE < 0.02, so the declared 0.02 threshold binds.
    values = [1] * 475 + [0] * 25
    draws = counting_draws(values)
    result = prop_probabilities(draws, 1, "PTS", 0.5)
    assert result["n_draws"] == 500
    assert result["p_over"] == pytest.approx(0.95, abs=1e-12)
    assert result["p_push"] == 0.0
    assert 2 * result["mc_se"] < 0.02
    over_only = price_prop(
        result["p_over"],
        result["p_push"],
        mc_se=result["mc_se"],
        over_american=-1150,
        under_american=None,
    )
    # -1150 -> decimal 1+100/1150 = 25/23, raw = 23/25.
    assert over_only["p_implied_over"] == pytest.approx(23 / 25, abs=1e-12)
    assert over_only["one_sided"] is True
    assert over_only["edge_over"] == pytest.approx(0.95 - 23 / 25, abs=1e-12)
    assert over_only["edge_over"] > 0.02
    assert over_only["lean_over"] is True

    smaller = price_prop(
        result["p_over"],
        result["p_push"],
        mc_se=result["mc_se"],
        over_american=-1400,
        under_american=None,
    )
    raw_1400 = 1 / (1 + 100 / 1400)
    assert smaller["edge_over"] == pytest.approx(0.95 - raw_1400, abs=1e-12)
    assert smaller["edge_over"] < 0.02
    assert smaller["lean_over"] is False


def test_small_sample_edge_does_not_lean_when_se_gate_is_larger() -> None:
    # 12/20 over 10.5. edge vs -110/-110 is 0.10, but 2*SE is about 0.219.
    draws = counting_draws(
        [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7]
    )
    result = prop_probabilities(draws, 1, "PTS", 10.5)
    assert result["n_draws"] == 20
    assert result["p_over"] == pytest.approx(0.6, abs=1e-12)
    assert result["p_push"] == 0.0
    se = math.sqrt(0.6 * 0.4 / 20)
    assert result["mc_se"] == pytest.approx(se, abs=1e-12)
    priced = price_prop(
        result["p_over"],
        result["p_push"],
        mc_se=result["mc_se"],
        over_american=-110,
        under_american=-110,
    )
    assert priced["edge_over"] == pytest.approx(0.1, abs=1e-12)
    assert priced["edge_over"] < 2 * se
    assert priced["lean_over"] is False
    assert priced["lean_under"] is False


def _add_pair(rows: list[dict], draw_id: int, left: int, right: int) -> None:
    rows.append(
        {
            "game_id": 10,
            "draw_id": draw_id,
            "player_id": 1,
            "team_id": 100,
            "PTS": left,
        }
    )
    rows.append(
        {
            "game_id": 10,
            "draw_id": draw_id,
            "player_id": 2,
            "team_id": 100,
            "PTS": right,
        }
    )


def test_joint_correlation_is_one_zero_and_aligned_on_draw_id() -> None:
    perfect: list[dict] = []
    zero: list[dict] = []
    reversed_pairs: list[dict] = []
    for draw_id, left, right in (
        (0, 1, 1),
        (1, 2, 2),
        (2, 3, 3),
        (3, 4, 4),
    ):
        _add_pair(perfect, draw_id, left, right)
    for draw_id, left, right in (
        (0, 0, 0),
        (1, 1, 0),
        (2, 0, 1),
        (3, 1, 1),
    ):
        _add_pair(zero, draw_id, left, right)
    for draw_id, left, right in (
        (0, 1, 4),
        (1, 2, 3),
        (2, 3, 2),
        (3, 4, 1),
    ):
        _add_pair(reversed_pairs, draw_id, left, right)
    assert joint_correlation(make_draws(perfect), (1, "PTS"), (2, "PTS")) == 1.0
    assert joint_correlation(make_draws(zero), (1, "PTS"), (2, "PTS")) == 0.0
    # Reversed pairing is -1. Sorting each margin independently would yield +1.
    assert joint_correlation(make_draws(reversed_pairs), (1, "PTS"), (2, "PTS")) == -1.0

    combo = make_draws(
        [
            {
                "game_id": 10,
                "draw_id": draw_id,
                "player_id": 1,
                "team_id": 100,
                "PTS": value,
                "REB": 0,
                "AST": 0,
            }
            for draw_id, value in enumerate([1, 2, 3, 4])
        ]
    )
    assert joint_correlation(combo, (1, "PRA"), (1, "PTS")) == 1.0

    shuffled = make_draws(perfect).sample(frac=1.0, random_state=1)
    shuffled = shuffled.reset_index(drop=True)
    assert joint_correlation(shuffled, (1, "PTS"), (2, "PTS")) == 1.0


def test_mc_se_at_four_n_is_half_the_se_at_n() -> None:
    ratio = mc_se_ratio(0.3, 100, 400)
    assert ratio == pytest.approx(2.0, abs=1e-12)
    se_n = math.sqrt(0.3 * 0.7 / 100)
    se_4n = math.sqrt(0.3 * 0.7 / 400)
    assert se_4n == pytest.approx(se_n / 2.0, abs=1e-12)
    assert se_n / se_4n == pytest.approx(ratio, abs=1e-12)


def test_evaluate_props_one_row_per_quote_and_filters_to_the_quoted_game() -> None:
    rows = []
    for game_id, points in ((10, 10), (11, 30)):
        for draw_id in range(4):
            rows.append(
                {
                    "game_id": game_id,
                    "draw_id": draw_id,
                    "player_id": 1,
                    "team_id": 100,
                    "PTS": points,
                }
            )
            rows.append(
                {
                    "game_id": game_id,
                    "draw_id": draw_id,
                    "player_id": 2,
                    "team_id": 200,
                    "PTS": 0,
                    "REB": points,
                    "AST": 0,
                }
            )
    draws = make_draws(rows)
    quotes = pd.DataFrame(
        [
            {
                "game_id": 10,
                "player_id": 1,
                "stat": "PTS",
                "line": 10.5,
                "over_american": -110,
                "under_american": -110,
                "book": "paper",
                "snapshot_ts": "2026-01-01T00:00:00Z",
            },
            {
                "game_id": 10,
                "player_id": 2,
                "stat": "P+R",
                "line": 9.5,
                "over_american": -110,
                "under_american": pd.NA,
                "book": "paper",
                "snapshot_ts": "2026-01-01T00:00:00Z",
            },
            {
                "game_id": 11,
                "player_id": 1,
                "stat": "PTS",
                "line": 10.5,
                "over_american": pd.NA,
                "under_american": pd.NA,
                "book": "paper",
                "snapshot_ts": "2026-01-01T00:00:00Z",
            },
        ]
    )
    evaluated = evaluate_props(draws, quotes, seed=7)
    assert len(evaluated) == 3
    assert list(evaluated["seed"]) == [7, 7, 7]
    assert list(evaluated["n_draws"]) == [4, 4, 4]

    first = evaluated.iloc[0]
    assert first["p_over"] == 0.0
    assert first["p_push"] == 0.0
    assert first["p_under"] == 1.0
    assert first["p_implied_over"] == 0.5
    assert first["one_sided"] == False  # noqa: E712
    assert first["lean_over"] == False  # noqa: E712
    assert first["break_even_over"] == 0.0

    second = evaluated.iloc[1]
    # Player 2 in game 10: P+R = 0 + 10 + 0 = 10, line 9.5, so every draw is over.
    # One-sided -110 stays 11/21. Pooling game 11 would change the rate.
    assert second["p_over"] == 1.0
    assert second["p_push"] == 0.0
    assert second["one_sided"] == True  # noqa: E712
    assert second["p_implied_over"] == pytest.approx(11 / 21, abs=1e-12)
    assert pd.isna(second["p_implied_under"])
    assert second["lean_over"] == True  # noqa: E712

    third = evaluated.iloc[2]
    assert third["p_over"] == 1.0
    assert pd.isna(third["p_implied_over"])
    assert third["lean_over"] == False  # noqa: E712
    assert third["lean_under"] == False  # noqa: E712


def test_readme_states_the_prop_rules() -> None:
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    lowered = text.lower()
    assert "04_player_opportunities" in text
    assert "10.5" in text
    assert "push" in lowered
    assert "binomial" in lowered
    assert "multinomial" in lowered
    assert "one-sided" in lowered
    assert "lean" in lowered
    assert "proportional" in lowered
    assert "0.02" in text
    assert "not a bet" in lowered or "does not place a bet" in lowered
    assert "declared" in lowered
