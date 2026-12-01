"""Attach pregame lines and build the game-level design columns.

Stage 0 owns the live de-vig. This module only reads numbers it is given.
Rotowire ``game_total`` / spread columns are labeled ``rotowire``. They are
never relabeled ``pinnacle``. When those fields are missing, the proxy below
is a copy of the agreed shrinkage, computed from team-games dated strictly
before the target game. The current game's points are not a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from l1env.possession_state_config import LINE_SOURCES, PossessionStateConfig

SPREAD_COLUMNS: tuple[str, ...] = ("player_team_spread", "home_spread", "team_spread")
POINTS_FOR_COLUMNS: tuple[str, ...] = ("points_for", "team_points", "team_pts")
POINTS_AGAINST_COLUMNS: tuple[str, ...] = ("points_against", "opponent_points", "opp_pts")
_ALLOWED_SOURCES = set(LINE_SOURCES)


def game_feature_frame(
    games: pd.DataFrame,
    config: PossessionStateConfig | None = None,
) -> pd.DataFrame:
    """Return ``x_league`` and, when ``use_market_lines`` is set, market columns.

    ``x_league`` matches ``pace_model._game_features``: ``log(league_pace / 100)``.
    With the flag on, missing or non-finite ``devig_total`` / ``abs_spread``
    raise. With the flag off, those columns are omitted even if present.

    ``x_total = log(devig_total / total_ref)`` and ``x_abs_spread = abs_spread / 10``.
    The 10-point divisor and ``total_ref`` are scales, not fitted coefficients.
    """
    config = config or PossessionStateConfig()
    if "league_pace" not in games.columns:
        raise ValueError("games must include league_pace")
    league = pd.to_numeric(games["league_pace"], errors="coerce")
    if league.isna().any() or (league <= 0).any():
        raise ValueError("league_pace must be positive")
    out = pd.DataFrame({"x_league": np.log(league.to_numpy(dtype=float) / 100.0)})
    if not config.use_market_lines:
        return out
    missing = [column for column in ("devig_total", "abs_spread") if column not in games.columns]
    if missing:
        raise ValueError(
            "use_market_lines requires devig_total and abs_spread; missing " + ", ".join(missing)
        )
    devig = pd.to_numeric(games["devig_total"], errors="coerce")
    spread = pd.to_numeric(games["abs_spread"], errors="coerce")
    if devig.isna().any() or spread.isna().any():
        raise ValueError("use_market_lines requires finite devig_total and abs_spread")
    if (devig <= 0).any():
        raise ValueError("devig_total must be positive")
    if (spread < 0).any():
        raise ValueError("abs_spread must be non-negative")
    if config.total_ref <= 0:
        raise ValueError("total_ref must be positive")
    out["x_total"] = np.log(devig.to_numpy(dtype=float) / float(config.total_ref))
    out["x_abs_spread"] = spread.to_numpy(dtype=float) / 10.0
    return out


def attach_market_lines(
    games: pd.DataFrame,
    team_games: pd.DataFrame | None = None,
    config: PossessionStateConfig | None = None,
) -> pd.DataFrame:
    """Add ``devig_total``, ``abs_spread``, and ``line_source`` on a copy of ``games``.

    A row that already has a finite total, a non-negative absolute spread, and
    a known ``line_source`` is kept, including ``pinnacle``. Otherwise a finite
    ``game_total`` plus ``player_team_spread``, ``home_spread``, or
    ``team_spread`` (first finite one) becomes ``line_source='rotowire'``.
    Anything still missing becomes ``proxy_line``.

    ``team_games`` is optional history (one row per team-game). When it is
    omitted, prior games are taken from ``home_points`` / ``away_points`` on
    ``games``. Passing ``team_games`` does not also read those score columns.
    """
    config = config or PossessionStateConfig()
    out = games.copy()
    if not config.use_market_lines:
        return out
    if len(out) == 0:
        return out
    if config.shrink_k <= 0:
        raise ValueError("shrink_k must be positive")

    source = _source_column(out)
    labeled = source.notna()
    invalid = labeled & ~source.isin(_ALLOWED_SOURCES)
    if invalid.any():
        bad = sorted(set(source.loc[invalid].astype(str)))
        raise ValueError(f"line_source must be one of {list(LINE_SOURCES)}, got {bad}")

    devig = _numeric_column(out, "devig_total")
    spread = _numeric_column(out, "abs_spread")
    complete = devig.notna() & spread.notna() & labeled
    if (complete & (devig <= 0)).any():
        raise ValueError("devig_total must be positive")
    if (complete & (spread < 0)).any():
        raise ValueError("abs_spread must be non-negative")
    if (source.eq("pinnacle") & ~complete).any():
        raise ValueError("pinnacle rows require devig_total, abs_spread, and line_source")

    game_total = _numeric_column(out, "game_total")
    signed_spread = _first_numeric(out, SPREAD_COLUMNS)
    rotowire_ok = game_total.notna() & signed_spread.notna() & ~complete & ~source.eq("pinnacle")
    if (source.eq("rotowire") & ~rotowire_ok & ~complete).any():
        raise ValueError(
            "rotowire rows require game_total and a spread "
            "(player_team_spread, home_spread, or team_spread)"
        )

    out["devig_total"] = devig.to_numpy(dtype=float)
    out["abs_spread"] = spread.to_numpy(dtype=float)
    out["line_source"] = source.to_numpy(dtype=object)
    out.loc[rotowire_ok, "devig_total"] = game_total.loc[rotowire_ok].to_numpy(dtype=float)
    out.loc[rotowire_ok, "abs_spread"] = np.abs(signed_spread.loc[rotowire_ok].to_numpy(dtype=float))
    out.loc[rotowire_ok, "line_source"] = "rotowire"

    proxy = ~complete & ~rotowire_ok
    if proxy.any():
        history = (
            _normalize_team_games(team_games)
            if team_games is not None
            else _team_games_from_results(games)
        )
        _fill_proxy(out, proxy, history, config)
    return out


def _source_column(frame: pd.DataFrame) -> pd.Series:
    if "line_source" not in frame.columns:
        return pd.Series(pd.NA, index=frame.index, dtype="object")
    return frame["line_source"].astype("object").where(frame["line_source"].notna(), pd.NA)


def _numeric_column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce")


def _first_numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for column in columns:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        out = out.where(out.notna(), values)
    return out


def _pick(frame: pd.DataFrame, columns: tuple[str, ...]) -> str | None:
    for column in columns:
        if column in frame.columns:
            return column
    return None


def _normalize_team_games(team_games: pd.DataFrame) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["team_id", "game_date", "points_for", "points_against"])
    if team_games is None or len(team_games) == 0:
        return empty
    points_for = _pick(team_games, POINTS_FOR_COLUMNS)
    points_against = _pick(team_games, POINTS_AGAINST_COLUMNS)
    if "team_id" not in team_games.columns or "game_date" not in team_games.columns:
        raise ValueError("team_games needs team_id and game_date")
    if points_for is None or points_against is None:
        raise ValueError("team_games needs points_for and points_against")
    out = pd.DataFrame(
        {
            "team_id": pd.to_numeric(team_games["team_id"]).astype("int64"),
            "game_date": pd.to_datetime(team_games["game_date"]).dt.normalize(),
            "points_for": pd.to_numeric(team_games[points_for], errors="coerce").to_numpy(dtype=float),
            "points_against": pd.to_numeric(team_games[points_against], errors="coerce").to_numpy(dtype=float),
        }
    )
    if not np.isfinite(out[["points_for", "points_against"]].to_numpy()).all():
        raise ValueError("team_games points must be finite")
    return out


def _team_games_from_results(games: pd.DataFrame) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["team_id", "game_date", "points_for", "points_against"])
    home_points = _pick(games, ("home_points", "home_team_points"))
    away_points = _pick(games, ("away_points", "away_team_points"))
    needed = {"home_team_id", "away_team_id", "game_date"}
    if home_points is None or away_points is None or not needed <= set(games.columns):
        return empty
    home_scored = pd.to_numeric(games[home_points], errors="coerce")
    away_scored = pd.to_numeric(games[away_points], errors="coerce")
    keep = home_scored.notna() & away_scored.notna()
    if not keep.any():
        return empty
    used = games.loc[keep]
    home_scored = home_scored.loc[keep].to_numpy(dtype=float)
    away_scored = away_scored.loc[keep].to_numpy(dtype=float)
    dates = pd.to_datetime(used["game_date"]).dt.normalize()
    home = pd.DataFrame(
        {
            "team_id": pd.to_numeric(used["home_team_id"]).astype("int64"),
            "game_date": dates.to_numpy(),
            "points_for": home_scored,
            "points_against": away_scored,
        }
    )
    away = pd.DataFrame(
        {
            "team_id": pd.to_numeric(used["away_team_id"]).astype("int64"),
            "game_date": dates.to_numpy(),
            "points_for": away_scored,
            "points_against": home_scored,
        }
    )
    return pd.concat([home, away], ignore_index=True)


def _fill_proxy(
    out: pd.DataFrame,
    mask: pd.Series,
    history: pd.DataFrame,
    config: PossessionStateConfig,
) -> None:
    needed = {"home_team_id", "away_team_id", "game_date"}
    if not needed <= set(out.columns):
        raise ValueError("proxy_line rows need home_team_id, away_team_id, and game_date")
    dates = pd.to_datetime(out["game_date"]).dt.normalize()
    home_ids = pd.to_numeric(out["home_team_id"]).astype("int64")
    away_ids = pd.to_numeric(out["away_team_id"]).astype("int64")
    for idx in out.index[mask]:
        devig, abs_spread = _proxy_line(
            history,
            int(home_ids.loc[idx]),
            int(away_ids.loc[idx]),
            pd.Timestamp(dates.loc[idx]),
            float(config.shrink_k),
            float(config.league_ppg_fallback),
        )
        out.loc[idx, "devig_total"] = devig
        out.loc[idx, "abs_spread"] = abs_spread
        out.loc[idx, "line_source"] = "proxy_line"


def _proxy_line(
    history: pd.DataFrame,
    home_id: int,
    away_id: int,
    game_date: pd.Timestamp,
    shrink_k: float,
    league_ppg_fallback: float,
) -> tuple[float, float]:
    """Shrinkage line from team-games with ``game_date`` strictly earlier.

    ``team_net = sum(points_for - points_against) / (n + k)``
    ``league_ppg = mean team points before the date, else the fallback``
    ``team_pf = (sum(points_for) + k * league_ppg) / (n + k)``
    ``spread_home = -(home_net - away_net)``
    ``devig_total = home_pf + away_pf``

    A team with no prior games has ``n = 0``, so ``net = 0`` and
    ``team_pf = league_ppg``.
    """
    if history.empty:
        prior = history
    else:
        prior = history.loc[history["game_date"] < game_date]
    if prior.empty:
        league_ppg = float(league_ppg_fallback)
    else:
        league_ppg = float(prior["points_for"].mean())
    home_net, home_pf = _team_rate(prior, home_id, league_ppg, shrink_k)
    away_net, away_pf = _team_rate(prior, away_id, league_ppg, shrink_k)
    spread_home = -(home_net - away_net)
    return home_pf + away_pf, abs(spread_home)


def _team_rate(
    prior: pd.DataFrame,
    team_id: int,
    league_ppg: float,
    shrink_k: float,
) -> tuple[float, float]:
    team = prior.loc[prior["team_id"].eq(team_id)] if len(prior) else prior
    n = int(len(team))
    points_for = float(team["points_for"].sum()) if n else 0.0
    points_against = float(team["points_against"].sum()) if n else 0.0
    net = (points_for - points_against) / (n + shrink_k)
    team_pf = (points_for + shrink_k * league_ppg) / (n + shrink_k)
    return net, team_pf
