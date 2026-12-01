"""Team closing-line snapshots, the 5-minute window, and the Stage 0 SQL."""

from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest
from rows import NOW, team_row
from store import closing_snapshot, init_log, record_result, record_team_snapshot

# The query Stage 0 refit_sds.py runs. The book filter stays a bound parameter.
STAGE0_SQL = """
SELECT game_id, line_source, mean_margin_home, mean_total, result_margin, result_total
FROM team_closing_lines
WHERE line_source = ?
"""

TEAM_COLUMNS = [
    "game_id",
    "line_source",
    "mean_margin_home",
    "mean_total",
    "result_margin",
    "result_total",
    "snapshot_ts",
    "book",
    "spread_home",
    "total_line",
    "decision_ts",
]


def test_team_table_columns_and_rotowire_is_not_relabeled(tmp_path) -> None:
    connection = init_log(tmp_path / "lines.sqlite")
    try:
        names = [
            row[1]
            for row in connection.execute("PRAGMA table_info(team_closing_lines)")
        ]
        assert names == TEAM_COLUMNS
        stored = record_team_snapshot(
            connection, team_row(line_source="rotowire", book="rotowire")
        )
        assert stored["line_source"] == "rotowire"
        saved = connection.execute(
            "SELECT line_source, result_margin, result_total FROM team_closing_lines"
        ).fetchone()
        assert saved[0] == "rotowire"
        assert saved[1] is None
        assert saved[2] is None
    finally:
        connection.close()


def test_unknown_line_source_is_rejected(tmp_path) -> None:
    connection = init_log(tmp_path / "lines.sqlite")
    try:
        with pytest.raises(ValueError):
            record_team_snapshot(connection, team_row(line_source="pinnacle_close"))
        assert connection.execute(
            "SELECT COUNT(*) FROM team_closing_lines"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_snapshot_results_cannot_be_set_on_insert(tmp_path) -> None:
    connection = init_log(tmp_path / "lines.sqlite")
    try:
        with pytest.raises(ValueError):
            record_team_snapshot(
                connection, team_row(result_margin=4.0, result_total=210.0)
            )
        assert connection.execute(
            "SELECT COUNT(*) FROM team_closing_lines"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_closing_snapshot_respects_both_sides_of_the_window(tmp_path) -> None:
    tipoff = NOW
    connection = init_log(tmp_path / "lines.sqlite")
    try:
        outside = tipoff - timedelta(minutes=5, microseconds=1)
        on_window = tipoff - timedelta(minutes=5)
        later_inside = tipoff - timedelta(minutes=1)
        at_tipoff = tipoff
        after = tipoff + timedelta(microseconds=1)
        for moment, margin in (
            (outside, 1.0),
            (on_window, 2.0),
            (later_inside, 3.0),
            (at_tipoff, 4.0),
            (after, 9.0),
        ):
            record_team_snapshot(
                connection,
                team_row(snapshot_ts=moment, mean_margin_home=margin),
            )
        chosen = closing_snapshot(connection, "0022500001", tipoff)
        assert chosen is not None
        assert chosen["mean_margin_home"] == pytest.approx(4.0)
        assert chosen["snapshot_ts"] <= "2026-11-29T18:00:00.000000+00:00"
        # The post-tipoff row is the latest write and must not be the close.
        assert chosen["mean_margin_home"] != pytest.approx(9.0)

        only_after = init_log(tmp_path / "after.sqlite")
        try:
            record_team_snapshot(
                only_after,
                team_row(game_id="g2", snapshot_ts=after),
            )
            assert closing_snapshot(only_after, "g2", tipoff) is None
        finally:
            only_after.close()

        only_outside = init_log(tmp_path / "outside.sqlite")
        try:
            record_team_snapshot(
                only_outside,
                team_row(game_id="g3", snapshot_ts=outside),
            )
            assert closing_snapshot(only_outside, "g3", tipoff) is None
        finally:
            only_outside.close()
    finally:
        connection.close()


def test_exact_window_edge_is_included(tmp_path) -> None:
    tipoff = NOW
    connection = init_log(tmp_path / "edge.sqlite")
    try:
        record_team_snapshot(
            connection,
            team_row(snapshot_ts=tipoff - timedelta(minutes=5), mean_margin_home=2.0),
        )
        chosen = closing_snapshot(connection, "0022500001", tipoff)
        assert chosen is not None
        assert chosen["mean_margin_home"] == pytest.approx(2.0)
        # Default window is 5 minutes when the caller omits window_minutes.
        wider = closing_snapshot(
            connection, "0022500001", tipoff, window_minutes=5
        )
        assert wider is not None
        assert wider["rowid"] == chosen["rowid"]
    finally:
        connection.close()


def test_tied_closing_timestamps_raise(tmp_path) -> None:
    tipoff = NOW
    connection = init_log(tmp_path / "tie.sqlite")
    try:
        moment = tipoff - timedelta(minutes=1)
        record_team_snapshot(connection, team_row(snapshot_ts=moment, book="pinnacle"))
        record_team_snapshot(connection, team_row(snapshot_ts=moment, book="pinnacle"))
        with pytest.raises(ValueError):
            closing_snapshot(connection, "0022500001", tipoff)
    finally:
        connection.close()


def test_record_result_fills_the_latest_pinnacle_row_only(tmp_path) -> None:
    connection = init_log(tmp_path / "settle.sqlite")
    try:
        early = record_team_snapshot(
            connection,
            team_row(snapshot_ts=NOW - timedelta(hours=3), mean_margin_home=1.0),
        )
        latest = record_team_snapshot(
            connection,
            team_row(snapshot_ts=NOW - timedelta(hours=1), mean_margin_home=3.5),
        )
        record_team_snapshot(
            connection,
            team_row(line_source="rotowire", book="rotowire", mean_margin_home=8.0),
        )
        record_team_snapshot(
            connection,
            team_row(line_source="proxy_line", book="proxy", mean_margin_home=0.0),
        )
        settled = record_result(connection, "0022500001", 6.0, 230.0)
        assert settled["rowid"] == latest["rowid"]
        assert settled["result_margin"] == pytest.approx(6.0)
        assert settled["result_total"] == pytest.approx(230.0)
        assert settled["line_source"] == "pinnacle"

        rows = connection.execute(
            """
            SELECT rowid, line_source, result_margin, result_total
            FROM team_closing_lines
            ORDER BY rowid
            """
        ).fetchall()
        by_id = {row[0]: row for row in rows}
        assert by_id[early["rowid"]][2] is None
        assert by_id[latest["rowid"]][2] == pytest.approx(6.0)
        for row in rows:
            if row[1] != "pinnacle" or row[0] != latest["rowid"]:
                assert row[2] is None
                assert row[3] is None

        pinnacle = connection.execute(STAGE0_SQL, ("pinnacle",)).fetchall()
        assert len(pinnacle) == 2
        settled_rows = [row for row in pinnacle if row[4] is not None]
        assert len(settled_rows) == 1
        assert settled_rows[0][1] == "pinnacle"
        assert settled_rows[0][2] == pytest.approx(3.5)
        assert settled_rows[0][4] == pytest.approx(6.0)
        assert settled_rows[0][5] == pytest.approx(230.0)
        rotowire = connection.execute(STAGE0_SQL, ("rotowire",)).fetchall()
        assert len(rotowire) == 1
        assert rotowire[0][1] == "rotowire"
        assert rotowire[0][4] is None
    finally:
        connection.close()


def test_record_result_with_tipoff_skips_a_post_tipoff_snapshot(tmp_path) -> None:
    tipoff = NOW
    connection = init_log(tmp_path / "tip.sqlite")
    try:
        before = record_team_snapshot(
            connection,
            team_row(snapshot_ts=tipoff - timedelta(minutes=2), mean_margin_home=1.5),
        )
        after = record_team_snapshot(
            connection,
            team_row(snapshot_ts=tipoff + timedelta(minutes=1), mean_margin_home=9.0),
        )
        settled = record_result(
            connection, "0022500001", 4.0, 210.0, tipoff_ts=tipoff
        )
        assert settled["rowid"] == before["rowid"]
        after_results = connection.execute(
            """
            SELECT result_margin, result_total
            FROM team_closing_lines
            WHERE rowid = ?
            """,
            (after["rowid"],),
        ).fetchone()
        assert tuple(after_results) == (None, None)
    finally:
        connection.close()


def test_record_result_refuses_a_non_pinnacle_close(tmp_path) -> None:
    tipoff = NOW
    connection = init_log(tmp_path / "nonpin.sqlite")
    try:
        record_team_snapshot(
            connection,
            team_row(
                line_source="rotowire",
                book="rotowire",
                snapshot_ts=tipoff - timedelta(minutes=1),
            ),
        )
        with pytest.raises(ValueError):
            record_result(connection, "0022500001", 1.0, 200.0, tipoff_ts=tipoff)
        assert connection.execute(
            "SELECT result_margin FROM team_closing_lines"
        ).fetchone()[0] is None
    finally:
        connection.close()


def test_team_delete_is_rejected(tmp_path) -> None:
    connection = init_log(tmp_path / "del.sqlite")
    try:
        record_team_snapshot(connection, team_row())
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("DELETE FROM team_closing_lines")
        connection.rollback()
        assert connection.execute(
            "SELECT COUNT(*) FROM team_closing_lines"
        ).fetchone()[0] == 1
    finally:
        connection.close()


def test_naive_team_timestamp_is_rejected(tmp_path) -> None:
    connection = init_log(tmp_path / "naive.sqlite")
    try:
        with pytest.raises(ValueError):
            record_team_snapshot(
                connection,
                team_row(snapshot_ts="2026-11-29T16:00:00"),
            )
        assert connection.execute(
            "SELECT COUNT(*) FROM team_closing_lines"
        ).fetchone()[0] == 0
    finally:
        connection.close()
