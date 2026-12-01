"""Append-only evaluation log.

This module records prop evaluations and team-line snapshots. It does not
place a bet, and it does not transmit a stake. ``paper`` is only a label.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

DEFAULT_LOG_PATH = Path(
    "nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite"
)
CLOSING_WINDOW_MINUTES = 5
PAPER_FLAG = "paper"
LINE_SOURCES = frozenset({"pinnacle", "rotowire", "proxy_line"})

_PROP_INSERT = """
INSERT INTO prop_evaluations (
    game_id, player_id, stat, line, side, price, book,
    snapshot_ts, decision_ts, model_version, seed,
    sim_p_over, sim_p_push, mc_se, edge, stake_or_paper_flag, recorded_at,
    actual, actual_side, close_line, close_american
) VALUES (
    ?, ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?
)
"""

_TEAM_INSERT = """
INSERT INTO team_closing_lines (
    game_id, line_source, mean_margin_home, mean_total,
    result_margin, result_total, snapshot_ts, book,
    spread_home, total_line, decision_ts
) VALUES (
    ?, ?, ?, ?,
    NULL, NULL, ?, ?,
    ?, ?, ?
)
"""

# Triggers keep the log append-only. Settlement and the close are null fills.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS prop_evaluations (
    game_id TEXT NOT NULL,
    player_id TEXT NOT NULL,
    stat TEXT NOT NULL,
    line REAL NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('over', 'under')),
    price REAL NOT NULL,
    book TEXT NOT NULL,
    snapshot_ts TEXT NOT NULL,
    decision_ts TEXT NOT NULL,
    model_version TEXT NOT NULL,
    seed INTEGER NOT NULL,
    sim_p_over REAL NOT NULL,
    sim_p_push REAL NOT NULL,
    mc_se REAL NOT NULL,
    edge REAL NOT NULL,
    stake_or_paper_flag TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    actual REAL,
    actual_side TEXT CHECK (
        actual_side IS NULL OR actual_side IN ('over', 'under', 'push')
    ),
    close_line REAL,
    close_american REAL,
    cand_id TEXT,
    team_id TEXT,
    selected INTEGER CHECK (selected IS NULL OR selected IN (0, 1)),
    reject_reason TEXT,
    p_win_model REAL,
    p_win REAL,
    p_mkt_win REAL,
    ev REAL,
    ev_lcb REAL,
    kill_switch_multiplier REAL,
    config_hash TEXT,
    stake_fraction REAL,
    CHECK ((actual IS NULL) = (actual_side IS NULL)),
    CHECK ((close_line IS NULL) = (close_american IS NULL)),
    CHECK (stake_fraction IS NULL OR stake_fraction >= 0)
);

CREATE TABLE IF NOT EXISTS team_closing_lines (
    game_id TEXT NOT NULL,
    line_source TEXT NOT NULL CHECK (
        line_source IN ('pinnacle', 'rotowire', 'proxy_line')
    ),
    mean_margin_home REAL NOT NULL,
    mean_total REAL NOT NULL,
    result_margin REAL,
    result_total REAL,
    snapshot_ts TEXT NOT NULL,
    book TEXT NOT NULL,
    spread_home REAL NOT NULL,
    total_line REAL NOT NULL,
    decision_ts TEXT NOT NULL,
    CHECK ((result_margin IS NULL) = (result_total IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_prop_decision
    ON prop_evaluations (decision_ts);
CREATE INDEX IF NOT EXISTS idx_team_game_ts
    ON team_closing_lines (game_id, snapshot_ts);

DROP TRIGGER IF EXISTS prop_evaluations_no_delete;
DROP TRIGGER IF EXISTS prop_evaluations_append_only;

CREATE TRIGGER IF NOT EXISTS prop_evaluations_no_delete
BEFORE DELETE ON prop_evaluations
BEGIN
    SELECT RAISE(ABORT, 'prop_evaluations is append-only');
END;

CREATE TRIGGER IF NOT EXISTS prop_evaluations_append_only
BEFORE UPDATE ON prop_evaluations
FOR EACH ROW
WHEN
    NEW.game_id IS NOT OLD.game_id
    OR NEW.player_id IS NOT OLD.player_id
    OR NEW.stat IS NOT OLD.stat
    OR NEW.line IS NOT OLD.line
    OR NEW.side IS NOT OLD.side
    OR NEW.price IS NOT OLD.price
    OR NEW.book IS NOT OLD.book
    OR NEW.snapshot_ts IS NOT OLD.snapshot_ts
    OR NEW.decision_ts IS NOT OLD.decision_ts
    OR NEW.model_version IS NOT OLD.model_version
    OR NEW.seed IS NOT OLD.seed
    OR NEW.sim_p_over IS NOT OLD.sim_p_over
    OR NEW.sim_p_push IS NOT OLD.sim_p_push
    OR NEW.mc_se IS NOT OLD.mc_se
    OR NEW.edge IS NOT OLD.edge
    OR NEW.stake_or_paper_flag IS NOT OLD.stake_or_paper_flag
    OR NEW.recorded_at IS NOT OLD.recorded_at
    OR (OLD.actual IS NOT NULL AND NEW.actual IS NOT OLD.actual)
    OR (OLD.actual_side IS NOT NULL AND NEW.actual_side IS NOT OLD.actual_side)
    OR (OLD.close_line IS NOT NULL AND NEW.close_line IS NOT OLD.close_line)
    OR (
        OLD.close_american IS NOT NULL
        AND NEW.close_american IS NOT OLD.close_american
    )
    OR NEW.cand_id IS NOT OLD.cand_id
    OR NEW.team_id IS NOT OLD.team_id
    OR NEW.selected IS NOT OLD.selected
    OR NEW.reject_reason IS NOT OLD.reject_reason
    OR NEW.p_win_model IS NOT OLD.p_win_model
    OR NEW.p_win IS NOT OLD.p_win
    OR NEW.p_mkt_win IS NOT OLD.p_mkt_win
    OR NEW.ev IS NOT OLD.ev
    OR NEW.ev_lcb IS NOT OLD.ev_lcb
    OR NEW.kill_switch_multiplier IS NOT OLD.kill_switch_multiplier
    OR NEW.config_hash IS NOT OLD.config_hash
    OR NEW.stake_fraction IS NOT OLD.stake_fraction
BEGIN
    SELECT RAISE(ABORT, 'prop_evaluations is append-only');
END;

CREATE TRIGGER IF NOT EXISTS team_closing_lines_no_delete
BEFORE DELETE ON team_closing_lines
BEGIN
    SELECT RAISE(ABORT, 'team_closing_lines is append-only');
END;

CREATE TRIGGER IF NOT EXISTS team_closing_lines_append_only
BEFORE UPDATE ON team_closing_lines
FOR EACH ROW
WHEN
    NEW.game_id IS NOT OLD.game_id
    OR NEW.line_source IS NOT OLD.line_source
    OR NEW.mean_margin_home IS NOT OLD.mean_margin_home
    OR NEW.mean_total IS NOT OLD.mean_total
    OR NEW.snapshot_ts IS NOT OLD.snapshot_ts
    OR NEW.book IS NOT OLD.book
    OR NEW.spread_home IS NOT OLD.spread_home
    OR NEW.total_line IS NOT OLD.total_line
    OR NEW.decision_ts IS NOT OLD.decision_ts
    OR OLD.line_source IS NOT 'pinnacle'
    OR OLD.result_margin IS NOT NULL
    OR OLD.result_total IS NOT NULL
    OR NEW.result_margin IS NULL
    OR NEW.result_total IS NULL
BEGIN
    SELECT RAISE(ABORT, 'team_closing_lines is append-only');
END;
"""


# Literals only. SQLite cannot bind a column name, and these are not user input.
_PORTFOLIO_ALTERS = (
    ("cand_id", "ALTER TABLE prop_evaluations ADD COLUMN cand_id TEXT"),
    ("team_id", "ALTER TABLE prop_evaluations ADD COLUMN team_id TEXT"),
    ("selected", "ALTER TABLE prop_evaluations ADD COLUMN selected INTEGER"),
    ("reject_reason", "ALTER TABLE prop_evaluations ADD COLUMN reject_reason TEXT"),
    ("p_win_model", "ALTER TABLE prop_evaluations ADD COLUMN p_win_model REAL"),
    ("p_win", "ALTER TABLE prop_evaluations ADD COLUMN p_win REAL"),
    ("p_mkt_win", "ALTER TABLE prop_evaluations ADD COLUMN p_mkt_win REAL"),
    ("ev", "ALTER TABLE prop_evaluations ADD COLUMN ev REAL"),
    ("ev_lcb", "ALTER TABLE prop_evaluations ADD COLUMN ev_lcb REAL"),
    (
        "kill_switch_multiplier",
        "ALTER TABLE prop_evaluations ADD COLUMN kill_switch_multiplier REAL",
    ),
    ("config_hash", "ALTER TABLE prop_evaluations ADD COLUMN config_hash TEXT"),
    ("stake_fraction", "ALTER TABLE prop_evaluations ADD COLUMN stake_fraction REAL"),
)

_PORTFOLIO_INSERT = """
INSERT INTO prop_evaluations (
    game_id, player_id, stat, line, side, price, book,
    snapshot_ts, decision_ts, model_version, seed,
    sim_p_over, sim_p_push, mc_se, edge, stake_or_paper_flag, recorded_at,
    actual, actual_side, close_line, close_american,
    cand_id, team_id, selected, reject_reason,
    p_win_model, p_win, p_mkt_win, ev, ev_lcb,
    kill_switch_multiplier, config_hash, stake_fraction
) VALUES (
    ?, ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?, ?
)
"""


def init_log(path: Path | str) -> sqlite3.Connection:
    """Create an empty WAL database at ``path`` if it does not exist yet.

    The caller chooses the path. This function inserts no rows. Tests pass
    ``tmp_path``. The default production location is ``DEFAULT_LOG_PATH``.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(destination)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    mode = connection.execute("PRAGMA journal_mode = WAL").fetchone()
    if mode is None or str(mode[0]).lower() != "wal":
        connection.close()
        raise sqlite3.OperationalError("journal_mode must be wal")
    _add_portfolio_columns(connection)
    connection.executescript(_SCHEMA)
    connection.commit()
    return connection


def _add_portfolio_columns(connection: sqlite3.Connection) -> None:
    """Add selector columns to a log created before those columns existed."""
    found = connection.execute(
        """
        SELECT name FROM sqlite_master
        WHERE type = 'table' AND name = 'prop_evaluations'
        """
    ).fetchone()
    if found is None:
        return
    have = {row[1] for row in connection.execute("PRAGMA table_info(prop_evaluations)")}
    for column, sql in _PORTFOLIO_ALTERS:
        if column not in have:
            connection.execute(sql)


def to_utc_iso(value: datetime | str, field: str) -> str:
    """Store an aware timestamp as UTC ISO-8601 text. Naive values raise."""
    moment = _aware_datetime(value, field).astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def record_evaluation(
    connection: sqlite3.Connection,
    row: Mapping[str, object],
    *,
    paper: bool = True,
) -> dict[str, object]:
    """Insert one evaluated prop and commit before returning it.

    ``paper=True`` (the default) stores ``stake_or_paper_flag`` as ``paper``
    even when the row carries a number. The number is not sent anywhere.
    A failed insert sets ``approved`` False on the exception and propagates.
    """
    try:
        values = _validated_prop(row, paper=paper)
        rowid = _insert(connection, _PROP_INSERT, values)
        stored = _fetch(connection, "prop_evaluations", rowid)
    except Exception as exc:
        setattr(exc, "approved", False)
        raise
    stored["approved"] = True
    return stored


def record_portfolio(
    connection: sqlite3.Connection,
    rows: list[Mapping[str, object]],
    *,
    paper: bool,
) -> list[dict[str, object]]:
    """Insert every candidate in one transaction.

    A zero stake is stored as the paper flag, because the stake column only
    accepts a positive number. ``stake_fraction`` keeps the number, including
    zero. Nothing in this function sends a stake. The commit happens before
    the rows are returned. A failed batch rolls back and sets ``approved``
    False on the exception.
    """
    if not isinstance(paper, bool):
        raise ValueError("paper must be a bool")
    prepared: list[tuple[object, ...]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("row must be a mapping")
        stake = _optional_stake(row.get("stake_fraction"))
        use_paper = paper or stake <= 0
        payload = dict(row)
        payload["stake_or_paper_flag"] = stake
        try:
            base = _validated_prop(payload, paper=use_paper)
            extra = _portfolio_values(row, stake)
        except Exception as exc:
            setattr(exc, "approved", False)
            raise
        prepared.append(base + extra)
    rowids: list[int] = []
    try:
        for values in prepared:
            cursor = connection.execute(_PORTFOLIO_INSERT, values)
            if cursor.lastrowid is None:
                raise sqlite3.OperationalError("insert did not return a rowid")
            rowids.append(int(cursor.lastrowid))
        connection.commit()
    except Exception as exc:
        try:
            connection.rollback()
        except Exception as rollback_exc:
            raise exc from rollback_exc
        setattr(exc, "approved", False)
        raise
    stored = []
    for rowid in rowids:
        packed = _fetch(connection, "prop_evaluations", rowid)
        packed["approved"] = True
        stored.append(packed)
    return stored


def record_actual(
    connection: sqlite3.Connection,
    rowid: int,
    actual: float,
) -> dict[str, object]:
    """Fill a null ``actual``. A second write raises; the first value stays."""
    existing = _fetch(connection, "prop_evaluations", int(rowid))
    if existing["actual"] is not None:
        raise ValueError("actual is already recorded")
    number = _finite_float(actual, "actual")
    side = _actual_side(number, float(existing["line"]))
    _update(
        connection,
        """
        UPDATE prop_evaluations
        SET actual = ?, actual_side = ?
        WHERE rowid = ? AND actual IS NULL AND actual_side IS NULL
        """,
        (number, side, int(rowid)),
        "actual was not stored",
    )
    return _fetch(connection, "prop_evaluations", int(rowid))


def attach_close(
    connection: sqlite3.Connection,
    rowid: int,
    *,
    close_line: float,
    close_american: float,
) -> dict[str, object]:
    """Fill a null closing line and American price. This does not place a bet."""
    line = _finite_float(close_line, "close_line")
    price = _american(close_american, "close_american")
    existing = _fetch(connection, "prop_evaluations", int(rowid))
    if existing["close_line"] is not None or existing["close_american"] is not None:
        raise ValueError("closing price is already stored")
    _update(
        connection,
        """
        UPDATE prop_evaluations
        SET close_line = ?, close_american = ?
        WHERE rowid = ? AND close_line IS NULL AND close_american IS NULL
        """,
        (line, price, int(rowid)),
        "closing price was not stored",
    )
    return _fetch(connection, "prop_evaluations", int(rowid))


def record_team_snapshot(
    connection: sqlite3.Connection,
    row: Mapping[str, object],
) -> dict[str, object]:
    """Append one team-line snapshot. Results stay null until ``record_result``."""
    if row.get("result_margin") is not None or row.get("result_total") is not None:
        raise ValueError("results are recorded with record_result, not on the snapshot")
    source = _line_source(row.get("line_source"))
    values = (
        _text(row.get("game_id"), "game_id"),
        source,
        _finite_float(row.get("mean_margin_home"), "mean_margin_home"),
        _finite_float(row.get("mean_total"), "mean_total"),
        to_utc_iso(row.get("snapshot_ts"), "snapshot_ts"),  # type: ignore[arg-type]
        _text(row.get("book"), "book"),
        _finite_float(row.get("spread_home"), "spread_home"),
        _finite_float(row.get("total_line"), "total_line"),
        to_utc_iso(row.get("decision_ts"), "decision_ts"),  # type: ignore[arg-type]
    )
    rowid = _insert(connection, _TEAM_INSERT, values)
    return _fetch(connection, "team_closing_lines", rowid)


def closing_snapshot(
    connection: sqlite3.Connection,
    game_id: str,
    tipoff_ts: datetime | str,
    window_minutes: float = CLOSING_WINDOW_MINUTES,
) -> dict[str, object] | None:
    """Last snapshot in ``[tipoff - window, tipoff]``.

    A snapshot after tipoff is never the close. The window is inclusive on
    both ends. The default window is 5 minutes. Tied timestamps raise.
    """
    if window_minutes < 0:
        raise ValueError("window_minutes must be non-negative")
    tipoff = _aware_datetime(tipoff_ts, "tipoff_ts")
    start = tipoff - timedelta(minutes=float(window_minutes))
    rows = connection.execute(
        """
        SELECT rowid, * FROM team_closing_lines
        WHERE game_id = ? AND snapshot_ts <= ? AND snapshot_ts >= ?
        ORDER BY snapshot_ts DESC, rowid DESC
        """,
        (
            _text(game_id, "game_id"),
            to_utc_iso(tipoff, "tipoff_ts"),
            to_utc_iso(start, "window_start"),
        ),
    ).fetchall()
    if not rows:
        return None
    if len(rows) > 1 and rows[0]["snapshot_ts"] == rows[1]["snapshot_ts"]:
        raise ValueError("tied closing snapshot timestamps")
    return _pack(rows[0])


def record_result(
    connection: sqlite3.Connection,
    game_id: str,
    result_margin: float,
    result_total: float,
    tipoff_ts: datetime | str | None = None,
    window_minutes: float = CLOSING_WINDOW_MINUTES,
) -> dict[str, object]:
    """Fill null results on the closing Pinnacle row only.

    Without ``tipoff_ts``, that row is the latest Pinnacle snapshot. With
    ``tipoff_ts``, it is the in-window close, and a Rotowire or proxy close
    is refused. A snapshot after tipoff is not the close.
    """
    margin = _finite_float(result_margin, "result_margin")
    total = _finite_float(result_total, "result_total")
    if tipoff_ts is None:
        target = _latest_pinnacle(connection, game_id)
    else:
        chosen = closing_snapshot(
            connection, game_id, tipoff_ts, window_minutes=window_minutes
        )
        if chosen is None:
            raise ValueError("no closing snapshot in the window")
        if chosen["line_source"] != "pinnacle":
            raise ValueError(
                "refusing to write a result onto a non-pinnacle close"
            )
        target = chosen
    if target["result_margin"] is not None or target["result_total"] is not None:
        raise ValueError("result is already recorded")
    _update(
        connection,
        """
        UPDATE team_closing_lines
        SET result_margin = ?, result_total = ?
        WHERE rowid = ?
          AND line_source = 'pinnacle'
          AND result_margin IS NULL
          AND result_total IS NULL
        """,
        (margin, total, int(target["rowid"])),
        "result was not stored on the closing pinnacle row",
    )
    return _fetch(connection, "team_closing_lines", int(target["rowid"]))


def _validated_prop(row: Mapping[str, object], *, paper: bool) -> tuple[object, ...]:
    if not isinstance(row, Mapping):
        raise ValueError("row must be a mapping")
    if not isinstance(paper, bool):
        raise ValueError("paper must be a bool")
    if row.get("close_line") is not None or row.get("close_american") is not None:
        raise ValueError("close_line and close_american are filled by attach_close")
    side = row.get("side")
    if side not in ("over", "under"):
        raise ValueError("side must be 'over' or 'under'")
    sim_p_over = _unit_interval(row.get("sim_p_over"), "sim_p_over")
    sim_p_push = _unit_interval(row.get("sim_p_push"), "sim_p_push")
    if sim_p_over + sim_p_push > 1.0 + 1e-12:
        raise ValueError("sim_p_over + sim_p_push must be <= 1")
    mc_se = _finite_float(row.get("mc_se"), "mc_se")
    if mc_se < 0:
        raise ValueError("mc_se must be >= 0")
    line = _finite_float(row.get("line"), "line")
    actual, actual_side = _optional_actual(
        row.get("actual"), row.get("actual_side"), line
    )
    recorded_at = to_utc_iso(datetime.now(UTC), "recorded_at")
    return (
        _text(row.get("game_id"), "game_id"),
        _text(row.get("player_id"), "player_id"),
        _text(row.get("stat"), "stat"),
        line,
        side,
        _american(row.get("price"), "price"),
        _text(row.get("book"), "book"),
        to_utc_iso(row.get("snapshot_ts"), "snapshot_ts"),  # type: ignore[arg-type]
        to_utc_iso(row.get("decision_ts"), "decision_ts"),  # type: ignore[arg-type]
        _text(row.get("model_version"), "model_version"),
        _seed(row.get("seed")),
        sim_p_over,
        sim_p_push,
        mc_se,
        _finite_float(row.get("edge"), "edge"),
        _stake_flag(row, paper=paper),
        recorded_at,
        actual,
        actual_side,
        None,
        None,
    )


def _stake_flag(row: Mapping[str, object], *, paper: bool) -> str:
    # The stake stays in this log. Nothing in this module sends it.
    if paper:
        return PAPER_FLAG
    if "stake_or_paper_flag" not in row:
        raise ValueError("paper=False requires stake_or_paper_flag")
    raw = row["stake_or_paper_flag"]
    if raw == PAPER_FLAG:
        raise ValueError("paper=False requires a numeric stake")
    return _format_stake(raw)


def _optional_stake(value: object) -> float:
    if value is None:
        return 0.0
    number = _finite_float(value, "stake_fraction")
    if number < 0:
        raise ValueError("stake_fraction must be >= 0")
    return number


def _portfolio_values(row: Mapping[str, object], stake: float) -> tuple[object, ...]:
    selected = row.get("selected")
    if selected in (True, 1):
        selected_bit = 1
    elif selected in (False, 0):
        selected_bit = 0
    else:
        raise ValueError("selected must be 0 or 1")
    reason = row.get("reject_reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("reject_reason must be a string or None")
    multiplier = row.get("kill_switch_multiplier")
    if multiplier is None:
        raise ValueError("kill_switch_multiplier is required")
    multiplier_number = _finite_float(multiplier, "kill_switch_multiplier")
    if multiplier_number < 0 or multiplier_number > 1:
        raise ValueError("kill_switch_multiplier must be in [0, 1]")
    return (
        _text(row.get("cand_id"), "cand_id"),
        _text(row.get("team_id"), "team_id"),
        selected_bit,
        reason,
        _optional_unit(row.get("p_win_model"), "p_win_model"),
        _optional_unit(row.get("p_win"), "p_win"),
        _optional_unit(row.get("p_mkt_win"), "p_mkt_win"),
        _optional_finite(row.get("ev"), "ev"),
        _optional_finite(row.get("ev_lcb"), "ev_lcb"),
        multiplier_number,
        _text(row.get("config_hash"), "config_hash"),
        stake,
    )


def _optional_unit(value: object, field: str) -> float | None:
    if value is None:
        return None
    return _unit_interval(value, field)


def _optional_finite(value: object, field: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, field)


def _format_stake(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("stake must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("stake must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError("stake must be a positive finite number")
    return format(number, ".12g")


def _optional_actual(
    actual: object,
    actual_side: object,
    line: float,
) -> tuple[float | None, str | None]:
    if actual is None and actual_side is None:
        return None, None
    if actual is None:
        raise ValueError("actual_side requires actual")
    number = _finite_float(actual, "actual")
    derived = _actual_side(number, line)
    if actual_side is not None and actual_side != derived:
        raise ValueError("actual_side does not match actual and line")
    return number, derived


def _actual_side(actual: float, line: float) -> str:
    if actual > line:
        return "over"
    if actual < line:
        return "under"
    return "push"


def _latest_pinnacle(connection: sqlite3.Connection, game_id: str) -> dict[str, object]:
    rows = connection.execute(
        """
        SELECT rowid, * FROM team_closing_lines
        WHERE game_id = ? AND line_source = 'pinnacle'
        ORDER BY snapshot_ts DESC, rowid DESC
        """,
        (_text(game_id, "game_id"),),
    ).fetchall()
    if not rows:
        raise ValueError("no pinnacle snapshot for this game")
    if len(rows) > 1 and rows[0]["snapshot_ts"] == rows[1]["snapshot_ts"]:
        raise ValueError("tied pinnacle snapshot timestamps")
    return _pack(rows[0])


def _insert(
    connection: sqlite3.Connection,
    sql: str,
    values: tuple[object, ...],
) -> int:
    try:
        cursor = connection.execute(sql, values)
        rowid = cursor.lastrowid
        if rowid is None:
            raise sqlite3.OperationalError("insert did not return a rowid")
        connection.commit()
    except Exception as exc:
        try:
            connection.rollback()
        except Exception as rollback_exc:
            raise exc from rollback_exc
        raise
    return int(rowid)


def _update(
    connection: sqlite3.Connection,
    sql: str,
    values: tuple[object, ...],
    failure: str,
) -> None:
    try:
        cursor = connection.execute(sql, values)
        if cursor.rowcount != 1:
            raise ValueError(failure)
        connection.commit()
    except Exception as exc:
        try:
            connection.rollback()
        except Exception as rollback_exc:
            raise exc from rollback_exc
        raise


def _fetch(connection: sqlite3.Connection, table: str, rowid: int) -> dict[str, object]:
    if table == "prop_evaluations":
        sql = "SELECT rowid, * FROM prop_evaluations WHERE rowid = ?"
    elif table == "team_closing_lines":
        sql = "SELECT rowid, * FROM team_closing_lines WHERE rowid = ?"
    else:
        raise ValueError(f"unknown table {table}")
    row = connection.execute(sql, (rowid,)).fetchone()
    if row is None:
        raise sqlite3.OperationalError("row is not visible after commit")
    return _pack(row)


def _pack(row: sqlite3.Row) -> dict[str, object]:
    return {key: row[key] for key in row.keys()}


def _aware_datetime(value: datetime | str | object, field: str) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field} rejects naive timestamps; pass UTC")
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{field} must be ISO-8601 with a timezone") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{field} rejects naive timestamps; pass UTC")
        return parsed
    raise ValueError(f"{field} must be a timezone-aware datetime or ISO-8601 string")


def _line_source(value: object) -> str:
    if value not in LINE_SOURCES:
        raise ValueError("line_source must be pinnacle, rotowire, or proxy_line")
    return str(value)


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _seed(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an int")
    return value


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, bool) or isinstance(value, str):
        raise ValueError(f"{field} must be a real number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a real number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _unit_interval(value: object, field: str) -> float:
    number = _finite_float(value, field)
    if number < 0 or number > 1:
        raise ValueError(f"{field} must be in [0, 1]")
    return number


def _american(value: object, field: str) -> float:
    number = _finite_float(value, field)
    if abs(number) < 100:
        raise ValueError(
            f"{field} must be American odds with absolute value at least 100"
        )
    return number
