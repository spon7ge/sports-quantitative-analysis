"""Append-only prop log: schema, WAL, paper flag, and commit-before-approve."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from rows import evaluation_row
from store import (
    CLOSING_WINDOW_MINUTES,
    DEFAULT_LOG_PATH,
    PAPER_FLAG,
    init_log,
    record_actual,
    record_evaluation,
)

PROP_COLUMNS = [
    "game_id",
    "player_id",
    "stat",
    "line",
    "side",
    "price",
    "book",
    "snapshot_ts",
    "decision_ts",
    "model_version",
    "seed",
    "sim_p_over",
    "sim_p_push",
    "mc_se",
    "edge",
    "stake_or_paper_flag",
    "recorded_at",
    "actual",
    "actual_side",
    "close_line",
    "close_american",
    "cand_id",
    "team_id",
    "selected",
    "reject_reason",
    "p_win_model",
    "p_win",
    "p_mkt_win",
    "ev",
    "ev_lcb",
    "kill_switch_multiplier",
    "config_hash",
    "stake_fraction",
]


def test_default_log_path_is_the_stage0_location() -> None:
    assert Path(DEFAULT_LOG_PATH).as_posix() == (
        "nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite"
    )


def test_import_and_tmp_init_do_not_seed_the_production_log(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    production = repo / DEFAULT_LOG_PATH
    init_log(tmp_path / "nested" / "eval.sqlite").close()
    assert not production.exists()


def test_init_log_creates_empty_wal_database(tmp_path: Path) -> None:
    path = tmp_path / "eval.sqlite"
    connection = init_log(path)
    try:
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert connection.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM team_closing_lines"
        ).fetchone()[0] == 0
        names = [
            row[1]
            for row in connection.execute("PRAGMA table_info(prop_evaluations)")
        ]
        assert names == PROP_COLUMNS
    finally:
        connection.close()
    again = init_log(path)
    try:
        assert again.execute("SELECT COUNT(*) FROM prop_evaluations").fetchone()[0] == 0
    finally:
        again.close()


def test_open_defaults() -> None:
    assert CLOSING_WINDOW_MINUTES == 5
    assert PAPER_FLAG == "paper"


def test_logs_every_evaluation_including_a_non_lean(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        stored = record_evaluation(
            connection, evaluation_row(edge=-0.2, sim_p_over=0.4)
        )
        assert stored["approved"] is True
        assert stored["edge"] == pytest.approx(-0.2)
        assert stored["stake_or_paper_flag"] == PAPER_FLAG
        count = connection.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0]
        assert count == 1
        record_evaluation(connection, evaluation_row())
        count = connection.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0]
        assert count == 2
    finally:
        connection.close()


def test_paper_true_overrides_a_numeric_stake(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        defaulted = record_evaluation(
            connection, evaluation_row(stake_or_paper_flag=25)
        )
        forced = record_evaluation(
            connection,
            evaluation_row(stake_or_paper_flag=25),
            paper=True,
        )
        assert defaulted["stake_or_paper_flag"] == "paper"
        assert forced["stake_or_paper_flag"] == "paper"
        flagged = connection.execute(
            "SELECT stake_or_paper_flag FROM prop_evaluations"
        ).fetchall()
        assert [row[0] for row in flagged] == ["paper", "paper"]
    finally:
        connection.close()


def test_paper_false_stores_the_stake_text_and_does_not_send_it(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        stored = record_evaluation(
            connection,
            evaluation_row(stake_or_paper_flag=2.5),
            paper=False,
        )
        assert stored["approved"] is True
        assert stored["stake_or_paper_flag"] != "paper"
        assert float(stored["stake_or_paper_flag"]) == pytest.approx(2.5)
    finally:
        connection.close()


def test_naive_timestamps_are_rejected_and_not_stored(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        naive = datetime(2026, 11, 29, 18, 0)
        with pytest.raises(ValueError) as caught:
            record_evaluation(connection, evaluation_row(decision_ts=naive))
        assert caught.value.approved is False
        with pytest.raises(ValueError) as caught_text:
            record_evaluation(
                connection,
                evaluation_row(snapshot_ts="2026-11-29T16:00:00"),
            )
        assert caught_text.value.approved is False
        assert connection.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_aware_timestamps_are_stored_as_utc_iso(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        local = datetime(
            2026, 11, 29, 10, 0, tzinfo=timezone(timedelta(hours=-8))
        )
        stored = record_evaluation(
            connection,
            evaluation_row(
                snapshot_ts="2026-11-29T16:00:00Z",
                decision_ts=local,
            ),
        )
        assert stored["snapshot_ts"] == "2026-11-29T16:00:00.000000+00:00"
        assert stored["decision_ts"] == "2026-11-29T18:00:00.000000+00:00"
        recorded = datetime.fromisoformat(str(stored["recorded_at"]))
        assert recorded.utcoffset() == timedelta(0)
    finally:
        connection.close()


class _CommitProxy:
    """Forward a connection, with a replaceable commit.

    ``sqlite3.Connection.commit`` is read-only on this interpreter, so the
    ordering test wraps the connection instead of assigning the method.
    """

    def __init__(self, inner: sqlite3.Connection, commit) -> None:
        self._inner = inner
        self.commit = commit

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def test_commit_happens_before_approved_return(tmp_path: Path) -> None:
    path = tmp_path / "eval.sqlite"
    connection = init_log(path)
    order: list[str] = []

    def spy() -> None:
        order.append("commit")
        connection.commit()

    proxy = _CommitProxy(connection, spy)
    try:
        stored = record_evaluation(proxy, evaluation_row())
        order.append("returned")
        assert stored["approved"] is True
        assert order == ["commit", "returned"]
        other = sqlite3.connect(path)
        try:
            assert other.execute(
                "SELECT COUNT(*) FROM prop_evaluations"
            ).fetchone()[0] == 1
        finally:
            other.close()
    finally:
        connection.close()


def test_failed_commit_propagates_and_is_not_approved(tmp_path: Path) -> None:
    path = tmp_path / "eval.sqlite"
    connection = init_log(path)

    def boom() -> None:
        raise sqlite3.OperationalError("commit failed")

    proxy = _CommitProxy(connection, boom)
    try:
        with pytest.raises(sqlite3.OperationalError) as caught:
            record_evaluation(proxy, evaluation_row())
        assert caught.value.approved is False
    finally:
        connection.close()
    other = sqlite3.connect(path)
    try:
        assert other.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0] == 0
    finally:
        other.close()


def test_bad_side_is_rejected(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        with pytest.raises(ValueError) as caught:
            record_evaluation(connection, evaluation_row(side="middle"))
        assert caught.value.approved is False
        assert connection.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_prop_table_rejects_delete_and_line_rewrite(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        record_evaluation(connection, evaluation_row())
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("DELETE FROM prop_evaluations")
        connection.rollback()
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE prop_evaluations SET line = line + 1")
        connection.rollback()
        assert connection.execute(
            "SELECT COUNT(*) FROM prop_evaluations"
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_record_actual_fills_null_and_does_not_overwrite(tmp_path: Path) -> None:
    connection = init_log(tmp_path / "eval.sqlite")
    try:
        stored = record_evaluation(connection, evaluation_row(line=25.5))
        over = record_actual(connection, stored["rowid"], 30)
        assert over["actual"] == pytest.approx(30)
        assert over["actual_side"] == "over"
        under = record_evaluation(connection, evaluation_row(line=25.5))
        assert record_actual(connection, under["rowid"], 20)["actual_side"] == "under"
        push = record_evaluation(connection, evaluation_row(line=10))
        assert record_actual(connection, push["rowid"], 10)["actual_side"] == "push"
        with pytest.raises(ValueError):
            record_actual(connection, stored["rowid"], 31)
        kept = connection.execute(
            "SELECT actual FROM prop_evaluations WHERE rowid = ?",
            (stored["rowid"],),
        ).fetchone()[0]
        assert kept == pytest.approx(30)
    finally:
        connection.close()


def test_there_is_no_bet_placement_function() -> None:
    import offline
    import store
    import weekly_report

    import select_props

    for module in (store, offline, weekly_report, select_props):
        assert not hasattr(module, "place_bet")
        assert not hasattr(module, "submit_bet")
        text = Path(module.__file__).read_text(encoding="utf-8").lower()
        for banned in ("place_bet", "urllib", "requests.get", "socket.connect"):
            assert banned not in text
