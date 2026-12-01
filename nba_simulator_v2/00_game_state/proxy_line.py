"""Shrunk team-strength line used only when a game has no posted number.

The caller decides that Rotowire and Pinnacle are both absent. This function
always labels the result ``proxy_line``.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time

import pandas as pd
from config import load_config
from validation import is_missing, require_finite

from models import MarketTargets

_COLUMNS = ("game_id", "game_date", "team_id", "points_for", "points_against")
_SHRINK_GAMES = 10
_COLD_LEAGUE_PPG = 112.0


def build_proxy_line(
    team_games: pd.DataFrame,
    game_id: str,
    game_date: date | datetime | str,
    home_team_id: object,
    away_team_id: object,
) -> MarketTargets:
    """Prior team-games only: ``game_date`` strictly before the target date.

    ``team_net = sum(points_for - points_against) / (n + 10)`` shrinks toward 0.
    ``team_pf = (sum(points_for) + 10 * league_ppg) / (n + 10)``.
    With no history at all, league points per team-game are 112.
    Prices are even, so both probabilities are 0.5 and both shifts are zero.
    """
    if not isinstance(team_games, pd.DataFrame):
        raise TypeError("team_games must be a DataFrame")
    if str(game_id).strip() == "" or str(game_id) == "None":
        raise ValueError("game_id is required")
    if str(home_team_id) == str(away_team_id):
        raise ValueError("home_team_id and away_team_id must differ")
    target = _as_date(game_date)
    config = load_config()
    if len(team_games) == 0:
        return _assemble(
            str(game_id),
            target,
            0.0,
            _COLD_LEAGUE_PPG * 2,
            config.margin_sd,
            config.total_sd,
            config.devig_method,
        )
    missing = [column for column in _COLUMNS if column not in team_games.columns]
    if missing:
        raise ValueError(f"team_games missing columns: {missing}")

    prior: list[dict[str, float | str]] = []
    for record in team_games.to_dict(orient="records"):
        points_for = _points(record["points_for"], "points_for")
        points_against = _points(record["points_against"], "points_against")
        played = _as_date(record["game_date"])
        if played < target:
            prior.append(
                {
                    "team_id": str(record["team_id"]),
                    "points_for": points_for,
                    "points_against": points_against,
                }
            )
    if not prior:
        return _assemble(
            str(game_id),
            target,
            0.0,
            _COLD_LEAGUE_PPG * 2,
            config.margin_sd,
            config.total_sd,
            config.devig_method,
        )

    league_ppg = sum(float(row["points_for"]) for row in prior) / len(prior)
    home_net, home_pf = _team_rate(prior, str(home_team_id), league_ppg)
    away_net, away_pf = _team_rate(prior, str(away_team_id), league_ppg)
    return _assemble(
        str(game_id),
        target,
        home_net - away_net,
        home_pf + away_pf,
        config.margin_sd,
        config.total_sd,
        config.devig_method,
    )


def _team_rate(
    prior: list[dict[str, float | str]],
    team_id: str,
    league_ppg: float,
) -> tuple[float, float]:
    rows = [row for row in prior if row["team_id"] == team_id]
    games = len(rows)
    net = sum(float(row["points_for"]) - float(row["points_against"]) for row in rows)
    scored = sum(float(row["points_for"]) for row in rows)
    denominator = games + _SHRINK_GAMES
    return net / denominator, (scored + _SHRINK_GAMES * league_ppg) / denominator


def _assemble(
    game_id: str,
    game_date: date,
    mean_margin_home: float,
    total_line: float,
    margin_sd: float,
    total_sd: float,
    devig_method: str,
) -> MarketTargets:
    # No market clock exists for a proxy. Both stamps are the game date at 00:00 UTC.
    stamped = datetime.combine(game_date, time.min, tzinfo=UTC)
    return MarketTargets(
        game_id=game_id,
        decision_ts=stamped,
        snapshot_ts=stamped,
        line_source="proxy_line",
        spread_home=-mean_margin_home,
        total_line=total_line,
        mean_margin_home=mean_margin_home,
        mean_total=total_line,
        p_home_cover=0.5,
        p_away_cover=0.5,
        p_over=0.5,
        p_under=0.5,
        devig_method=devig_method,
        margin_sd=float(margin_sd),
        total_sd=float(total_sd),
        margin_shifted=False,
        total_shifted=False,
    )


def _points(value: object, name: str) -> float:
    if is_missing(value):
        raise ValueError(f"{name} is missing")
    number = require_finite(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        if value.tzinfo is not None and value.utcoffset() is not None:
            return value.astimezone(UTC).date()
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            return value.tz_convert("UTC").date()
        return value.date()
    if isinstance(value, str):
        try:
            parsed = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unrecognized game_date: {value!r}") from exc
        if parsed.tzinfo is not None:
            return parsed.tz_convert("UTC").date()
        return parsed.date()
    raise ValueError(f"unrecognized game_date: {value!r}")
