"""Candidate player-games and features that are fixed before tipoff."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from minutes_dist.config import (
    HISTORY_SEASONS,
    LOOKBACK_TEAM_GAMES,
    REST_CAP_DAYS,
    ROTATION_MINUTES,
    SHORT_CAP,
    SHORT_DEFAULT,
    SHORT_FLOOR,
    SHORT_FRACTION,
    box_file,
    registry_path,
)

MODEL_FEATURES: tuple[str, ...] = (
    "minutes_last",
    "minutes_last_played",
    "roll_mean_5",
    "roll_mean_10",
    "roll_mean_20",
    "roll_median_10",
    "roll_std_10",
    "minutes_trend",
    "prev_starter",
    "starting",
    "starter_rate_l10",
    "days_rest",
    "team_days_rest",
    "is_b2b",
    "is_home",
    "abs_spread",
    "game_total",
    "spread_missing",
    "foul_rate_l10",
    "foul_rate_season",
    "vacated_minutes_last",
    "teammates_out_last",
    "played_rate_l10",
    "short_threshold",
)

_BOX_COLUMNS = (
    "season_year",
    "game_id",
    "game_date",
    "team_id",
    "player_id",
    "player_name",
    "min",
    "min_sec",
    "start_position",
    "pf",
    "matchup",
    "game_total",
    "player_team_spread",
    "season_type",
)


def load_registry() -> list[dict]:
    raw = yaml.safe_load(registry_path().read_text())
    rows = raw.get("features") if isinstance(raw, dict) else None
    if not rows:
        raise ValueError(f"feature registry has no features: {registry_path()}")
    return rows


def load_box(seasons: tuple[str, ...] = HISTORY_SEASONS) -> pd.DataFrame:
    frames = []
    for season in seasons:
        path = box_file(season)
        if not path.exists():
            raise FileNotFoundError(f"missing box score for {season}: {path}")
        frame = pd.read_parquet(path, columns=[column for column in _BOX_COLUMNS if column != "season_type"])
        frame["season"] = season
        frames.append(frame)
    return _normalize_box(pd.concat(frames, ignore_index=True))


def _clock_minutes(min_sec: pd.Series) -> pd.Series:
    parts = min_sec.astype("string").str.strip().str.extract(r"^(\d+):(\d{1,2})$")
    minutes = pd.to_numeric(parts[0], errors="coerce")
    seconds = pd.to_numeric(parts[1], errors="coerce")
    return (minutes + seconds / 60.0).where(seconds.lt(60))


def _normalize_box(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per player appearance. Minutes prefer the M:SS clock."""
    if "minutes" in raw.columns and "min_sec" not in raw.columns:
        minutes = pd.to_numeric(raw["minutes"], errors="coerce")
    else:
        clock = _clock_minutes(raw["min_sec"]) if "min_sec" in raw.columns else pd.Series(np.nan, index=raw.index)
        decimal = pd.to_numeric(raw["min"], errors="coerce") if "min" in raw.columns else pd.Series(np.nan, index=raw.index)
        minutes = clock.where(clock.notna(), decimal)
    starter = raw["starter"] if "starter" in raw.columns else raw["start_position"].fillna("").astype(str).str.strip().ne("")
    season = raw["season"] if "season" in raw.columns else raw["season_year"].astype(str)
    frame = pd.DataFrame(
        {
            "season": season.astype(str),
            "game_id": raw["game_id"].astype(str),
            "game_date": pd.to_datetime(raw["game_date"]).dt.normalize(),
            "team_id": pd.to_numeric(raw["team_id"], errors="raise").astype(int),
            "player_id": pd.to_numeric(raw["player_id"], errors="raise").astype(int),
            "player_name": raw["player_name"].astype(str) if "player_name" in raw.columns else "",
            "minutes": minutes.astype(float),
            "starter": starter.fillna(False).astype(bool),
            "pf": pd.to_numeric(raw["pf"], errors="coerce") if "pf" in raw.columns else np.nan,
            "matchup": raw["matchup"].astype(str) if "matchup" in raw.columns else "",
            "game_total": pd.to_numeric(raw["game_total"], errors="coerce") if "game_total" in raw.columns else np.nan,
            "player_team_spread": (pd.to_numeric(raw["player_team_spread"], errors="coerce") if "player_team_spread" in raw.columns else np.nan),
        }
    )
    frame = frame[frame["minutes"].notna() & frame["minutes"].ge(0) & frame["minutes"].le(70)]
    frame = frame.drop_duplicates(["game_id", "team_id", "player_id"], keep="first")
    return frame.sort_values(["team_id", "game_date", "game_id", "player_id"], kind="mergesort").reset_index(drop=True)


def _shifted_rolling(values: pd.Series, window: int, stat: str) -> pd.Series:
    lagged = values.shift(1)
    roller = lagged.rolling(window, min_periods=1 if stat != "std" else 2)
    if stat == "mean":
        return roller.mean()
    if stat == "median":
        return roller.median()
    if stat == "std":
        return roller.std()
    raise ValueError(stat)


def build_panel(box: pd.DataFrame, lookback_games: int = LOOKBACK_TEAM_GAMES) -> pd.DataFrame:
    """Players who appeared for the team in a prior lookback, labeled with this game's minutes or 0."""
    appearances = _normalize_box(box) if "min_sec" in box.columns or "season_year" in box.columns else box.copy()
    if "minutes" not in appearances.columns:
        appearances = _normalize_box(box)
    panel = _candidate_rows(appearances, lookback_games)
    panel = _attach_outcomes(panel, appearances)
    panel = _attach_starting(panel, appearances)
    panel = _attach_box_history(panel, appearances)
    panel = _attach_panel_history(panel)
    panel = _attach_team_schedule(panel, appearances)
    panel = _attach_market(panel)
    panel = _attach_vacated(panel)
    panel = _attach_threshold(panel)
    missing = [feature for feature in MODEL_FEATURES if feature not in panel.columns]
    if missing:
        raise RuntimeError(f"panel is missing features: {missing}")
    return panel.sort_values(["game_date", "game_id", "team_id", "player_id"], kind="mergesort").reset_index(drop=True)


def _candidate_rows(box: pd.DataFrame, lookback_games: int) -> pd.DataFrame:
    games = (
        box.groupby(["team_id", "game_id"], sort=False)
        .agg(
            game_date=("game_date", "min"),
            season=("season", "first"),
            matchup=("matchup", "first"),
            game_total=("game_total", "first"),
            player_team_spread=("player_team_spread", "first"),
        )
        .reset_index()
        .sort_values(["team_id", "game_date", "game_id"], kind="mergesort")
    )
    roster = box.groupby(["team_id", "game_id"], sort=False)["player_id"].agg(lambda ids: tuple(sorted(set(ids.tolist()))))
    rows: list[dict] = []
    for team_id, team_games in games.groupby("team_id", sort=False):
        game_ids = team_games["game_id"].tolist()
        meta = team_games.to_dict("records")
        seen = [roster[(team_id, game_id)] for game_id in game_ids]
        for index in range(1, len(game_ids)):
            window = seen[max(0, index - lookback_games) : index]
            players = sorted(set().union(*window))
            info = meta[index]
            for player_id in players:
                rows.append(
                    {
                        "season": info["season"],
                        "game_id": info["game_id"],
                        "game_date": info["game_date"],
                        "team_id": int(team_id),
                        "player_id": int(player_id),
                        "matchup": info["matchup"],
                        "game_total": info["game_total"],
                        "player_team_spread": info["player_team_spread"],
                    }
                )
    if not rows:
        raise ValueError("candidate panel is empty; lookback produced no player-games")
    return pd.DataFrame(rows)


def _attach_outcomes(panel: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    outcome = box[["game_id", "team_id", "player_id", "minutes", "player_name"]].rename(columns={"minutes": "box_minutes"})
    merged = panel.merge(outcome, on=["game_id", "team_id", "player_id"], how="left")
    merged["in_box"] = merged["box_minutes"].notna()
    merged["minutes"] = merged["box_minutes"].fillna(0.0)
    merged["played"] = merged["minutes"].gt(0)
    return merged.drop(columns=["box_minutes"])


def _attach_starting(panel: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """1 for the confirmed five, 0 for every other candidate, blank if the five are not known.

    Historical games use the box: a non-blank start_position is a start, and
    a team-game is used only when that flag is true for exactly five players.
    A candidate with no box row is 0 on those games, which means "not one of
    the five," not "came off the bench." A live row must set this from the
    confirmed lineup. Minutes tonight do not enter the flag.
    """
    flags = box.loc[box["starter"], ["team_id", "game_id", "player_id"]].drop_duplicates()
    counts = flags.groupby(["team_id", "game_id"], sort=False).size()
    valid = counts[counts.eq(5)].reset_index()[["team_id", "game_id"]].assign(lineup_known=1.0)
    listed = flags.assign(is_listed_starter=1.0)
    out = panel.merge(valid, on=["team_id", "game_id"], how="left")
    out = out.merge(listed, on=["team_id", "game_id", "player_id"], how="left")
    known = out["lineup_known"].eq(1.0)
    out["starting"] = np.where(known, out["is_listed_starter"].fillna(0.0), np.nan)
    return out.drop(columns=["lineup_known", "is_listed_starter"])


def _attach_box_history(panel: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Post-game state of each appearance, joined only to later candidate games."""
    state = box.sort_values(["player_id", "game_date", "game_id"], kind="mergesort").copy()
    grouped = state.groupby("player_id", sort=False)
    state["minutes_last_played"] = grouped["minutes"].transform(lambda s: s.rolling(1, min_periods=1).mean())
    state["starter_rate_l10"] = grouped["starter"].transform(lambda s: s.astype(float).rolling(10, min_periods=1).mean())
    state["prev_starter"] = state["starter"].astype(float)
    pf = state["pf"].fillna(0.0)
    state["_pf"] = pf
    state["foul_rate_l10"] = grouped["_pf"].transform(lambda s: s.rolling(10, min_periods=1).sum()) / grouped["minutes"].transform(
        lambda s: s.rolling(10, min_periods=1).sum()
    ).replace(0, np.nan)
    season_group = state.groupby(["player_id", "season"], sort=False)
    season_pf = season_group["_pf"].cumsum()
    season_min = season_group["minutes"].cumsum().replace(0, np.nan)
    state["foul_rate_season_post"] = season_pf / season_min
    state["history_season"] = state["season"]
    keep = state[
        [
            "player_id",
            "game_date",
            "minutes_last_played",
            "starter_rate_l10",
            "prev_starter",
            "foul_rate_l10",
            "foul_rate_season_post",
            "history_season",
            "player_name",
        ]
    ].rename(columns={"player_name": "history_name"})
    # merge_asof requires the `on` key to be globally sorted.
    left = panel.sort_values(["game_date", "player_id"], kind="mergesort")
    right = keep.sort_values(["game_date", "player_id"], kind="mergesort")
    merged = pd.merge_asof(left, right, on="game_date", by="player_id", direction="backward", allow_exact_matches=False)
    same_season = merged["history_season"].eq(merged["season"])
    merged["foul_rate_season"] = merged["foul_rate_season_post"].where(same_season)
    names = merged["player_name"].fillna("").astype(str)
    merged["player_name"] = np.where(names.str.len().eq(0), merged["history_name"].fillna(""), names)
    return merged.drop(columns=["foul_rate_season_post", "history_season", "history_name"])


def _attach_panel_history(panel: pd.DataFrame) -> pd.DataFrame:
    ordered = panel.sort_values(["player_id", "game_date", "game_id"], kind="mergesort").copy()
    grouped = ordered.groupby("player_id", sort=False)
    ordered["minutes_last"] = grouped["minutes"].shift(1)
    ordered["roll_mean_5"] = grouped["minutes"].transform(lambda s: _shifted_rolling(s, 5, "mean"))
    ordered["roll_mean_10"] = grouped["minutes"].transform(lambda s: _shifted_rolling(s, 10, "mean"))
    ordered["roll_mean_20"] = grouped["minutes"].transform(lambda s: _shifted_rolling(s, 20, "mean"))
    ordered["roll_median_10"] = grouped["minutes"].transform(lambda s: _shifted_rolling(s, 10, "median"))
    ordered["roll_std_10"] = grouped["minutes"].transform(lambda s: _shifted_rolling(s, 10, "std"))
    ordered["minutes_trend"] = ordered["roll_mean_5"] - ordered["roll_mean_20"]
    ordered["played_rate_l10"] = grouped["played"].transform(lambda s: _shifted_rolling(s.astype(float), 10, "mean"))
    previous = grouped["game_date"].shift(1)
    days = (ordered["game_date"] - previous).dt.days.astype(float)
    ordered["days_rest"] = days.clip(upper=REST_CAP_DAYS)
    return ordered


def _attach_team_schedule(panel: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    # Rest comes from the team schedule, including the opening game that has no candidates.
    games = (
        box.groupby(["team_id", "game_id"], sort=False)
        .agg(game_date=("game_date", "min"))
        .reset_index()
        .sort_values(["team_id", "game_date", "game_id"], kind="mergesort")
    )
    raw_rest = games.groupby("team_id", sort=False)["game_date"].diff().dt.days.astype(float)
    games["team_days_raw"] = raw_rest
    games["team_days_rest"] = raw_rest.clip(upper=REST_CAP_DAYS)
    games["is_b2b"] = raw_rest.le(1).fillna(False).astype(float)
    return panel.merge(games[["team_id", "game_id", "team_days_rest", "is_b2b"]], on=["team_id", "game_id"], how="left")


def _attach_market(panel: pd.DataFrame) -> pd.DataFrame:
    spread = pd.to_numeric(panel["player_team_spread"], errors="coerce")
    panel = panel.copy()
    panel["abs_spread"] = spread.abs()
    panel["spread_missing"] = spread.isna().astype(float)
    panel["game_total"] = pd.to_numeric(panel["game_total"], errors="coerce")
    matchup = panel["matchup"].astype(str)
    panel["is_home"] = matchup.str.contains("vs", regex=False).astype(float)
    return panel


def _attach_vacated(panel: pd.DataFrame) -> pd.DataFrame:
    """Previous team-game's missing rotation minutes. The current game's zeros are not used."""
    rotation_out = panel["roll_mean_10"].ge(ROTATION_MINUTES) & panel["minutes"].le(0)
    work = panel.assign(_vacated=np.where(rotation_out, panel["roll_mean_10"].fillna(0.0), 0.0), _out=rotation_out.astype(float))
    summary = (
        work.groupby(["team_id", "game_id"], sort=False)
        .agg(game_date=("game_date", "min"), vacated=("_vacated", "sum"), n_out=("_out", "sum"))
        .reset_index()
        .sort_values(["team_id", "game_date", "game_id"], kind="mergesort")
    )
    grouped = summary.groupby("team_id", sort=False)
    summary["vacated_minutes_last"] = grouped["vacated"].shift(1)
    summary["teammates_out_last"] = grouped["n_out"].shift(1)
    merged = panel.merge(
        summary[["team_id", "game_id", "vacated_minutes_last", "teammates_out_last"]],
        on=["team_id", "game_id"],
        how="left",
    )
    merged["vacated_minutes_last"] = merged["vacated_minutes_last"].fillna(0.0)
    merged["teammates_out_last"] = merged["teammates_out_last"].fillna(0.0)
    return merged


def _attach_threshold(panel: pd.DataFrame) -> pd.DataFrame:
    raw = panel["roll_median_10"] * SHORT_FRACTION
    clipped = raw.clip(lower=SHORT_FLOOR, upper=SHORT_CAP)
    panel = panel.copy()
    panel["short_threshold"] = clipped.where(panel["roll_median_10"].notna(), SHORT_DEFAULT)
    return panel


def assert_features_lagged(panel: pd.DataFrame) -> None:
    """Same-row minutes are not the rolling inputs. Raises if a shift was dropped."""
    ordered = panel.sort_values(["player_id", "game_date", "game_id"], kind="mergesort")
    lagged = ordered.groupby("player_id", sort=False)["minutes"].shift(1)
    if not np.allclose(ordered["minutes_last"].to_numpy(dtype=float), lagged.to_numpy(dtype=float), equal_nan=True):
        raise RuntimeError("minutes_last does not match the previous candidate-game minutes")
