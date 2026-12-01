"""Portfolio construction for one slate. These tests do not place a bet."""

from __future__ import annotations

import json
import sqlite3
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rows import evaluation_row
from select_props import (
    DEFAULTS,
    build_pnl,
    count_cap,
    kill_switch,
    outcome_pnl,
    run_book,
    score_side,
    select,
    size_stakes,
)
from store import init_log, record_actual, record_evaluation

DECISION = datetime(2026, 11, 27, 23, 5, tzinfo=UTC)
SNAPSHOT = DECISION - timedelta(minutes=5)
PRICE = 1.9090909090909092  # -110


def _cfg(**overrides):
    from select_props import SelectConfig

    return SelectConfig(**overrides)


def _side(**overrides) -> dict:
    base = {
        "cand_id": "g1|p1|PTS|10.5|over",
        "game_id": "g1",
        "team_id": "t1",
        "player_id": "p1",
        "stat": "PTS",
        "side": "over",
        "line": 10.5,
        "price": 2.0,
        "p_win_model": 0.60,
        "p_mkt_win": 0.50,
        "p_push": 0.0,
        "p_over": 0.60,
        "p_under": 0.40,
        "mc_se": 0.01,
        "ev_lcb": 0.10,
    }
    base.update(overrides)
    return base


def _scored(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _pnl(cand_id: str, game_id: str, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cand_id": cand_id,
            "game_id": game_id,
            "draw_id": list(range(len(values))),
            "pnl": values,
        }
    )


def test_readme_lists_every_selector_default() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    for name, value in DEFAULTS.items():
        assert name in text, name
        assert str(value) in text, (name, value)


def test_outcome_pnl_win_loss_and_push_on_whole_and_half_lines() -> None:
    whole = np.array([11.0, 9.0, 10.0])
    over_whole = outcome_pnl(whole, 10.0, "over", 1.91)
    under_whole = outcome_pnl(whole, 10.0, "under", 1.91)
    assert over_whole.tolist() == pytest.approx([0.91, -1.0, 0.0])
    assert under_whole.tolist() == pytest.approx([-1.0, 0.91, 0.0])

    half = np.array([11.0, 10.0])
    over_half = outcome_pnl(half, 10.5, "over", 2.0)
    under_half = outcome_pnl(half, 10.5, "under", 2.0)
    assert over_half.tolist() == pytest.approx([1.0, -1.0])
    assert under_half.tolist() == pytest.approx([-1.0, 1.0])
    with pytest.raises(ValueError):
        outcome_pnl(np.array([10.5]), 10.5, "over", 2.0)


def test_score_shrinks_toward_the_market_and_penalizes_monte_carlo_error() -> None:
    scored = score_side(
        p_win_model=0.60,
        p_mkt_win=0.50,
        p_push=0.10,
        price=2.0,
        mc_se=0.01,
        w=0.5,
        z=2.0,
    )
    assert scored["p_win"] == pytest.approx(0.525)
    assert scored["p_loss"] == pytest.approx(0.375)
    assert scored["ev"] == pytest.approx(0.15)
    assert scored["ev_lcb"] == pytest.approx(0.11)


def test_count_cap_uses_ceil_including_small_n() -> None:
    assert count_cap(0.4, 2) == 1
    assert count_cap(0.7, 2) == 2
    assert count_cap(0.4, 1) == 1
    assert count_cap(0.7, 1) == 1
    assert count_cap(0.4, 10) == 4
    assert count_cap(0.7, 10) == 7


def _flat_pnl(rows: list[dict]) -> pd.DataFrame:
    frames = [
        _pnl(row["cand_id"], row["game_id"], [0.1, -0.2, 0.0, 0.3]) for row in rows
    ]
    return pd.concat(frames, ignore_index=True)


def test_select_respects_every_cap_and_returns_fewer_than_n() -> None:
    # N=2 → stat cap ceil(0.8)=1. Three point props, only one fits.
    stat_rows = [
        _side(cand_id="s1", player_id="p1", game_id="g1", team_id="t1", stat="PTS", ev_lcb=0.5),
        _side(cand_id="s2", player_id="p2", game_id="g2", team_id="t2", stat="PTS", ev_lcb=0.4),
        _side(cand_id="s3", player_id="p3", game_id="g3", team_id="t3", stat="PTS", ev_lcb=0.3),
    ]
    stat_chosen = select(_scored(stat_rows), _flat_pnl(stat_rows), _cfg(n_picks=2))
    assert list(stat_chosen.loc[stat_chosen["selected"], "cand_id"]) == ["s1"]
    assert set(stat_chosen.loc[~stat_chosen["selected"], "reject_reason"]) == {"max_stat_share"}

    # N=4 → side cap ceil(2.8)=3. The fourth over is refused while a slot is still open.
    side_rows = [
        _side(cand_id="o1", player_id="p1", game_id="g1", team_id="t1", stat="PTS", side="over", ev_lcb=0.5),
        _side(cand_id="o2", player_id="p2", game_id="g2", team_id="t2", stat="REB", side="over", ev_lcb=0.4),
        _side(cand_id="o3", player_id="p3", game_id="g3", team_id="t3", stat="AST", side="over", ev_lcb=0.3),
        _side(cand_id="o4", player_id="p4", game_id="g4", team_id="t4", stat="STL", side="over", ev_lcb=0.2),
    ]
    side_chosen = select(
        _scored(side_rows),
        _flat_pnl(side_rows),
        _cfg(n_picks=4, max_stat_share=1.0),
    )
    assert int(side_chosen["selected"].sum()) == 3
    assert side_chosen.loc[side_chosen["cand_id"] == "o4", "reject_reason"].item() == "max_side_share"

    player_rows = [
        _side(cand_id="p-a", player_id="same", game_id="g1", team_id="t1", stat="PTS", ev_lcb=0.5),
        _side(cand_id="p-b", player_id="same", game_id="g2", team_id="t2", stat="REB", ev_lcb=0.4),
    ]
    player_chosen = select(_scored(player_rows), _flat_pnl(player_rows), _cfg(n_picks=5))
    assert player_chosen.loc[player_chosen["cand_id"] == "p-b", "reject_reason"].item() == "max_per_player"

    game_rows = [
        _side(cand_id="g-a", player_id="p1", game_id="same", team_id="t1", stat="PTS", ev_lcb=0.5),
        _side(cand_id="g-b", player_id="p2", game_id="same", team_id="t2", stat="REB", ev_lcb=0.4),
        _side(cand_id="g-c", player_id="p3", game_id="same", team_id="t3", stat="AST", ev_lcb=0.3),
    ]
    game_chosen = select(
        _scored(game_rows),
        _flat_pnl(game_rows),
        _cfg(
            n_picks=5,
            max_stat_share=1.0,
            max_side_share=1.0,
            max_per_team=5,
            max_abs_corr=1.0,
        ),
    )
    assert game_chosen.loc[game_chosen["cand_id"] == "g-c", "reject_reason"].item() == "max_per_game"

    only = select(_scored(stat_rows[:1]), _flat_pnl(stat_rows[:1]), _cfg(n_picks=10))
    assert int(only["selected"].sum()) == 1


def test_team_cap_blocks_a_third_player_on_the_same_team() -> None:
    cfg = _cfg(n_picks=5, max_stat_share=1.0, max_side_share=1.0)
    rows = [
        _side(cand_id="a", player_id="p1", game_id="g1", team_id="t1", ev_lcb=0.3),
        _side(cand_id="b", player_id="p2", game_id="g2", team_id="t1", ev_lcb=0.2),
        _side(cand_id="c", player_id="p3", game_id="g3", team_id="t1", ev_lcb=0.1),
    ]
    pnl = pd.concat(
        [_pnl(row["cand_id"], row["game_id"], [1.0, -1.0]) for row in rows],
        ignore_index=True,
    )
    chosen = select(_scored(rows), pnl, cfg)
    assert list(chosen.loc[chosen["selected"], "cand_id"]) == ["a", "b"]
    assert chosen.loc[chosen["cand_id"] == "c", "reject_reason"].item() == "max_per_team"


def test_correlation_filter_and_negative_pairs() -> None:
    rows = [
        _side(cand_id="a", player_id="p1", ev_lcb=0.3),
        _side(cand_id="b", player_id="p2", team_id="t2", ev_lcb=0.2),
    ]
    positive = pd.concat(
        [
            _pnl("a", "g1", [1.0, 1.0, -1.0, -1.0]),
            _pnl("b", "g1", [1.0, 1.0, -1.0, -1.0]),
        ],
        ignore_index=True,
    )
    blocked = select(_scored(rows), positive, _cfg(n_picks=5))
    assert list(blocked.loc[blocked["selected"], "cand_id"]) == ["a"]
    assert blocked.loc[blocked["cand_id"] == "b", "reject_reason"].item() == "max_abs_corr"

    negative = pd.concat(
        [
            _pnl("a", "g1", [1.0, 1.0, -1.0, -1.0]),
            _pnl("b", "g1", [-1.0, -1.0, 1.0, 1.0]),
        ],
        ignore_index=True,
    )
    still_blocked = select(_scored(rows), negative, _cfg(n_picks=5))
    assert int(still_blocked["selected"].sum()) == 1
    allowed = select(
        _scored(rows),
        negative,
        _cfg(n_picks=5, reject_positive_only=True),
    )
    assert int(allowed["selected"].sum()) == 2


def test_zero_variance_pnl_correlation_is_zero_and_not_nan() -> None:
    rows = [
        _side(cand_id="a", player_id="p1", ev_lcb=0.3),
        _side(cand_id="b", player_id="p2", team_id="t2", ev_lcb=0.2),
    ]
    pnl = pd.concat(
        [
            _pnl("a", "g1", [0.0, 0.0, 0.0, 0.0]),
            _pnl("b", "g1", [1.0, -1.0, 1.0, -1.0]),
        ],
        ignore_index=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chosen = select(_scored(rows), pnl, _cfg(n_picks=5))
    assert int(chosen["selected"].sum()) == 2
    numeric = chosen.drop(columns=["reject_reason"])
    assert not numeric.isna().any().any()
    assert any("zero variance" in str(item.message) for item in caught)


def test_select_never_keeps_both_sides_of_one_prop() -> None:
    rows = [
        _side(cand_id="over", side="over", ev_lcb=0.30),
        _side(cand_id="under", side="under", ev_lcb=0.20),
    ]
    pnl = pd.concat(
        [
            _pnl("over", "g1", [1.0, -1.0, 1.0, -1.0]),
            _pnl("under", "g1", [-1.0, 1.0, -1.0, 1.0]),
        ],
        ignore_index=True,
    )
    chosen = select(_scored(rows), pnl, _cfg(n_picks=5, reject_positive_only=True))
    assert list(chosen.loc[chosen["selected"], "cand_id"]) == ["over"]
    assert chosen.loc[chosen["cand_id"] == "under", "reject_reason"].item() == "both_sides"


def test_tie_break_is_cand_id() -> None:
    rows = [
        _side(cand_id="b", player_id="p2", team_id="t2", game_id="g2", ev_lcb=0.2),
        _side(cand_id="a", player_id="p1", team_id="t1", game_id="g1", ev_lcb=0.2),
    ]
    pnl = pd.concat(
        [_pnl("a", "g1", [1.0, -1.0]), _pnl("b", "g2", [1.0, -1.0])],
        ignore_index=True,
    )
    chosen = select(_scored(rows), pnl, _cfg(n_picks=1))
    assert list(chosen.loc[chosen["selected"], "cand_id"]) == ["a"]


def test_each_stake_and_the_total_stay_inside_the_caps() -> None:
    rows = []
    for index in range(12):
        rows.append(
            _side(
                cand_id=f"c{index:02d}",
                player_id=f"p{index}",
                game_id=f"g{index}",
                team_id=f"t{index}",
                p_win=0.60,
                p_push=0.0,
                price=2.0,
            )
        )
    sized = size_stakes(pd.DataFrame(rows), _cfg(), multiplier=1.0)
    assert (sized["stake"] <= 0.01 + 1e-12).all()
    assert sized["stake"].sum() <= 0.08 + 1e-12
    assert sized["stake"].sum() == pytest.approx(0.08)


def test_screen_drops_wrong_book_one_sided_stale_and_out_players() -> None:
    from select_props import screen_props

    stage4 = pd.DataFrame(
        [
            _quote("keep"),
            _quote("other-book", book="draftkings"),
            _quote("one-sided", one_sided=True, under_american=None, p_implied_under=None),
            _quote("late", snapshot_ts=DECISION + timedelta(minutes=1)),
            _quote("stale", snapshot_ts=DECISION - timedelta(minutes=16)),
            _quote("out-player"),
        ]
    )
    availability = pd.DataFrame(
        {
            "player_id": ["out-player"],
            "status": ["Out"],
            "as_of": [DECISION - timedelta(hours=1)],
        }
    )
    screened = screen_props(stage4, availability, DECISION, _cfg())

    def reason(player_id: str) -> set[object]:
        return set(screened.loc[screened["player_id"] == player_id, "reject_reason"])

    assert reason("keep") == {None}
    assert reason("other-book") == {"wrong_book"}
    assert reason("one-sided") == {"one_sided"}
    assert reason("late") == {"price_after_decision"}
    assert reason("stale") == {"stale_price"}
    assert reason("out-player") == {"player_out"}
    assert screened.loc[screened["player_id"] == "keep", "side"].tolist() == ["over", "under"]


def test_market_stress_on_a_vigged_coin_flip_is_negative() -> None:
    from select_props import stress_market

    picks = pd.DataFrame(
        [
            {
                "stake": 1.0,
                "price": PRICE,
                "p_mkt_win": 0.5,
                "p_push": 0.0,
                "p_win": 0.6,
                "side": "over",
            }
        ]
    )
    market = stress_market(picks)
    assert market < 0


def test_two_runs_with_the_same_seed_match(tmp_path: Path) -> None:
    cfg = _cfg(n_model_samples=300, n_season_paths=200, n_days=20, seed=11)
    stage4 = _two_game_stage4()
    draws = _two_game_draws()
    first = _run(tmp_path / "a.sqlite", stage4, draws, cfg)
    second = _run(tmp_path / "b.sqlite", stage4, draws, cfg)
    pd.testing.assert_frame_equal(
        first["picks"].reset_index(drop=True),
        second["picks"].reset_index(drop=True),
    )
    assert first["stress"] == second["stress"]
    assert first["text"] == second["text"]


def test_kill_switch_zero_logs_every_candidate_and_returns_no_stakes(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        stored = record_evaluation(
            connection,
            evaluation_row(
                decision_ts=DECISION - timedelta(days=1),
                snapshot_ts=DECISION - timedelta(days=1, hours=1),
                stake_or_paper_flag=0.4,
                line=10.5,
                side="over",
                price=-110,
            ),
            paper=False,
        )
        record_actual(connection, stored["rowid"], 0.0)
        result = run_book(
            _two_game_stage4(),
            _two_game_draws(),
            availability=None,
            decision_ts=DECISION,
            cfg=_cfg(n_picks=5, seed=3, n_model_samples=20, n_season_paths=20, n_days=5),
            connection=connection,
            paper=True,
            config_path=_write_config(tmp_path),
            repo_root=Path(__file__).resolve().parents[3],
            draw_source="test",
            line_source="pinnacle",
            output_path=tmp_path / "picks.csv",
        )
        assert result["kill_switch"]["multiplier"] == 0
        assert result["picks"].empty or float(result["picks"]["stake"].sum()) == 0
        logged = connection.execute("SELECT COUNT(*) FROM prop_evaluations").fetchone()[0]
        assert logged == 1 + 4  # the historical loss plus both sides of two props
        selected = connection.execute(
            "SELECT selected, stake_fraction, reject_reason FROM prop_evaluations WHERE cand_id IS NOT NULL"
        ).fetchall()
        assert selected
        assert all(row[1] == 0 or row[1] == 0.0 for row in selected)
    finally:
        connection.close()


def test_log_failure_does_not_return_picks(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    connection.close()
    output = tmp_path / "picks.csv"
    with pytest.raises(sqlite3.ProgrammingError):
        run_book(
            _two_game_stage4(),
            _two_game_draws(),
            availability=None,
            decision_ts=DECISION,
            cfg=_cfg(n_picks=2, n_model_samples=10, n_season_paths=10, n_days=3),
            connection=connection,
            paper=True,
            config_path=_write_config(tmp_path),
            repo_root=Path(__file__).resolve().parents[3],
            draw_source="test",
            line_source="pinnacle",
            output_path=output,
        )
    assert not output.exists()


def test_build_pnl_matches_the_line_comparison() -> None:
    draws = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1"],
            "draw_id": [0, 1, 2],
            "player_id": ["p1", "p1", "p1"],
            "PTS": [11.0, 9.0, 10.0],
        }
    )
    scored = pd.DataFrame([_side(line=10.0, price=1.91, side="over")])
    pnl = build_pnl(draws, scored)
    assert pnl["pnl"].tolist() == pytest.approx([0.91, -1.0, 0.0])


def test_defaults_match_the_policy() -> None:
    assert DEFAULTS["w"] == 0.5
    assert DEFAULTS["z"] == 2
    assert DEFAULTS["min_ev_lcb"] == 0.02
    assert DEFAULTS["max_abs_corr"] == 0.10
    assert DEFAULTS["reject_positive_only"] is False
    assert DEFAULTS["max_per_player"] == 1
    assert DEFAULTS["max_per_game"] == 2
    assert DEFAULTS["max_per_team"] == 2
    assert DEFAULTS["max_stat_share"] == 0.4
    assert DEFAULTS["max_side_share"] == 0.7
    assert DEFAULTS["kelly_frac"] == 0.25
    assert DEFAULTS["max_stake"] == 0.01
    assert DEFAULTS["max_total_stake"] == 0.08
    assert DEFAULTS["dd_halve"] == 0.15
    assert DEFAULTS["dd_stop"] == 0.25
    assert DEFAULTS["clv_window"] == 200
    assert DEFAULTS["calib_max"] == 0.05
    assert DEFAULTS["n_days"] == 150
    assert DEFAULTS["book"] == "pinnacle"
    assert DEFAULTS["bankroll"] is None
    assert DEFAULTS["stake_increment"] is None


def _quote(player_id: str, **overrides) -> dict:
    base = {
        "game_id": "g1",
        "team_id": "t1",
        "player_id": player_id,
        "stat": "PTS",
        "line": 10.5,
        "book": "pinnacle",
        "snapshot_ts": SNAPSHOT,
        "one_sided": False,
        "over_american": -110,
        "under_american": -110,
        "p_over": 0.58,
        "p_push": 0.0,
        "p_under": 0.42,
        "mc_se": 0.01,
        "p_implied_over": 0.5,
        "p_implied_under": 0.5,
    }
    base.update(overrides)
    return base


def _two_game_stage4() -> pd.DataFrame:
    rows = []
    for game, player, team, prob in (
        ("g1", "p1", "t1", 0.62),
        ("g2", "p2", "t2", 0.40),
    ):
        rows.append(
            _quote(
                player,
                game_id=game,
                team_id=team,
                p_over=prob,
                p_under=1 - prob,
                p_implied_over=0.5,
                p_implied_under=0.5,
            )
        )
    return pd.DataFrame(rows)


def _two_game_draws() -> pd.DataFrame:
    rows = []
    for game, player, values in (
        ("g1", "p1", [12.0, 11.0, 9.0, 14.0]),
        ("g2", "p2", [8.0, 9.0, 12.0, 7.0]),
    ):
        for draw_id, pts in enumerate(values):
            rows.append(
                {
                    "game_id": game,
                    "draw_id": draw_id,
                    "player_id": player,
                    "PTS": pts,
                }
            )
    return pd.DataFrame(rows)


def test_book_loader_keeps_each_scrapes_two_way_main_line(tmp_path: Path) -> None:
    from select_props import load_book_quotes

    props = tmp_path / "pinnacle" / "nba"
    props.mkdir(parents=True)
    (props / "pinnacle_nba_2026-11-30_120000_props.json").write_text(
        json.dumps(
            {
                "fetched_at": "2026-11-30T17:48:00+00:00",
                "games": [
                    {
                        "matchup_id": 99,
                        "participants": ["Denver Nuggets", "Detroit Pistons"],
                        "props": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    fanduel = tmp_path / "fanduel" / "nba"
    fanduel.mkdir(parents=True)
    (fanduel / "fanduel_nba_2026-11-30_120000.json").write_text(
        json.dumps(
            {
                "fetched_at": "2026-11-30T17:48:00+00:00",
                "picks": [
                    _pick("over", 148, 2.48),
                    _pick("under", -170, 1.59),
                ],
            }
        ),
        encoding="utf-8",
    )
    novig = tmp_path / "novig" / "nba"
    novig.mkdir(parents=True)
    (novig / "novig_nba_2026-11-30_120000_props.json").write_text(
        json.dumps(
            {
                "fetched_at": "2026-11-30T17:48:00+00:00",
                "games": [
                    {
                        "name": "Denver Nuggets @ Detroit Pistons",
                        "props": [
                            _ladder(19.5, False, -300, 239),
                            _ladder(24.5, True, -104, -104),
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    prophet = tmp_path / "prophetx" / "nba"
    prophet.mkdir(parents=True)
    (prophet / "prophetx_nba_2026-11-30_120000_props.json").write_text(
        json.dumps(
            {
                "fetched_at": "2026-11-30T17:48:00+00:00",
                "games": [
                    {
                        "name": "Denver Nuggets at Detroit Pistons",
                        "props": [_ladder(24.5, True, -110, -110, stat="rebounds")],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    roster = tmp_path / "roster.parquet"
    pd.DataFrame(
        [
            {
                "game_date": "2026-11-01",
                "player_id": 203999,
                "player_name": "Nikola Jokic",
                "team_id": 1610612743,
                "team_abbreviation": "DEN",
            }
        ]
    ).to_parquet(roster, index=False)
    decision = "2026-11-30T18:00:00+00:00"
    for book, stat, line in (
        ("fanduel", "3PM", 1.5),
        ("novig", "PTS", 24.5),
        ("prophetx", "REB", 24.5),
    ):
        cfg = _cfg(book=book, props_dir=str(props), roster_path=str(roster))
        quotes, notes = load_book_quotes("2026-11-30", decision, cfg)
        assert list(quotes["game_id"]) == ["99"], book
        assert list(quotes["stat"]) == [stat], book
        assert list(quotes["line"]) == [line], book
        assert quotes["book"].iloc[0] == book
        assert any(book in note for note in notes)
    with pytest.raises(SystemExit, match="draftkings"):
        load_book_quotes("2026-11-30", decision, _cfg(book="draftkings", props_dir=str(props), roster_path=str(roster)))


def test_roster_join_accepts_accent_and_unique_spelling_variants(tmp_path: Path) -> None:
    from select_props import _attach_roster

    roster = pd.DataFrame(
        [
            _roster(1, "Nikola Jokić", 10, "DEN"),
            _roster(2, "Luka Dončić", 11, "LAL"),
            _roster(3, "Moussa Diabaté", 12, "CHA"),
            _roster(4, "Egor Dëmin", 13, "BKN"),
            _roster(5, "Hugo González", 14, "BOS"),
            _roster(6, "Alex Sarr", 15, "WAS"),
            _roster(7, "Olivier Sarr", 16, "CLE"),
            _roster(8, "Kelly Oubre", 15, "WAS"),
            _roster(9, "Alexander Johnson", 16, "CLE"),
            _roster(10, "Alexandre Johnson", 16, "CLE"),
        ]
    )
    path = tmp_path / "roster.parquet"
    roster.to_parquet(path, index=False)
    quotes = pd.DataFrame(
        [
            _named("Nikola Jokic", "Denver Nuggets"),
            _named("Luka Doncic", "Los Angeles Lakers"),
            _named("Moussa Diabate", "Charlotte Hornets"),
            _named("Egor Demin", "Brooklyn Nets"),
            _named("Hugo González Peña", "Boston Celtics"),
            _named("Alexandre Sarr", "Washington Wizards"),
            _named("Kelly Oubre Jr.", "Washington Wizards"),
            _named("Alexa Johnson", "Cleveland Cavaliers"),
        ]
    )
    matched, unmatched = _attach_roster(quotes, str(path), "2026-11-30")
    found = dict(zip(matched["player_id"], matched["stat"], strict=True))
    assert found == {
        "1": "PTS",
        "2": "PTS",
        "3": "PTS",
        "4": "PTS",
        "5": "PTS",
        "6": "PTS",
        "8": "PTS",
    }
    assert unmatched == ["Alexa Johnson"]
    named = matched.set_index("player_id")
    assert named.loc["1", "player_name"] == "Nikola Jokić"
    assert named.loc["1", "team_abbreviation"] == "DEN"


def test_the_printed_card_names_each_pick() -> None:
    from select_props import _card_lines

    picks = pd.DataFrame(
        [
            {
                "player_name": "Jeremiah Fears",
                "team_abbreviation": "NOP",
                "player_id": "1642847",
                "stat": "AST",
                "side": "under",
                "line": 5.5,
                "price": 2.38,
                "p_win_model": 0.682,
                "p_win": 0.55,
                "ev_lcb": 0.259,
                "stake": 0.008,
            }
        ]
    )
    text = "\n".join(_card_lines(picks))
    assert text.startswith("card")
    assert "Jeremiah Fears NOP  AST under 5.5" in text
    assert "price 2.38" in text
    assert "stake 0.008" in text
    unnamed = picks.drop(columns=["player_name", "team_abbreviation"])
    fallback = "\n".join(_card_lines(unnamed))
    assert "1642847  AST under 5.5" in fallback
    assert _card_lines(picks.iloc[0:0]) == ["card  empty"]


def _roster(player_id: int, name: str, team_id: int, abbr: str) -> dict:
    return {
        "game_date": "2026-11-27",
        "player_id": player_id,
        "player_name": name,
        "team_id": team_id,
        "team_abbreviation": abbr,
    }


def _named(player: str, team: str) -> dict:
    return {
        "game_id": "g",
        "player": player,
        "stat": "PTS",
        "line": 10.5,
        "participants": [team, "Detroit Pistons"],
    }


def _pick(choice: str, american: int, decimal: float) -> dict:
    return {
        "full_name": "Nikola Jokic",
        "stat_name": "three_pointers_made",
        "stat_value": 1.5,
        "choice": choice,
        "american_price": american,
        "decimal_price": decimal,
        "event_name": "Denver Nuggets @ Detroit Pistons",
    }


def _ladder(line: float, is_main: bool, over: int, under: int, stat: str = "points") -> dict:
    return {
        "player": "Nikola Jokic",
        "stat": stat,
        "line": line,
        "is_main": is_main,
        "over": {"american": over},
        "under": {"american": under},
    }


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "select_props.yaml"
    path.write_text("book: pinnacle\n", encoding="utf-8")
    return path


def _run(path: Path, stage4: pd.DataFrame, draws: pd.DataFrame, cfg) -> dict:
    connection = init_log(path)
    try:
        return run_book(
            stage4,
            draws,
            availability=None,
            decision_ts=DECISION,
            cfg=cfg,
            connection=connection,
            paper=True,
            config_path=_write_config(path.parent),
            repo_root=Path(__file__).resolve().parents[3],
            draw_source="test",
            line_source="pinnacle",
            output_path=path.parent / f"{path.stem}.csv",
        )
    finally:
        connection.close()
