"""Load silver NBA gamelogs and run pre-training data checks.

Team box scores are already merged onto player rows. There is no
separate team gamelog file under ``data/silver/nba``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

ALL_SEASONS = (
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
)
DEV_SEASONS = (
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
)
HOLDOUT_SEASONS = ("2025-26", "2026-27")
MIN_PRIOR_GAMES = 10
MINUTE_CUTS = (5.0, 8.0, 10.0, 12.0)
CLEAN_PARQUET = Path("data/silver/nba/points_player_games_clean.parquet")

# Closing lines and schedule fields are known before tip-off.
# Roster identity is treated as known before tip-off. Everything
# measured during the game is after-game and may only be lagged.
PREGAME_COLUMNS = frozenset(
    {
        "season_year",
        "season_type",
        "player_id",
        "player_name",
        "nickname",
        "first_name",
        "family_name",
        "name_i",
        "player_slug",
        "team_id",
        "team_abbreviation",
        "team_name",
        "team_city",
        "team_tricode",
        "team_slug",
        "opp_team_id",
        "game_id",
        "game_date",
        "matchup",
        "jersey_num",
        "pos",
        "game_total",
        "team_spread",
        "player_team_spread",
    }
)
LABEL_COLUMNS = frozenset({"pts"})
DROP_COLUMNS = frozenset(
    {
        "wnba_fantasy_pts",
        "fgm_pg",
        "fga_pg",
        "comment",
        "min",
        "min_sec",
        "team_count",
        "nba_fantasy_pts",
        "fp_high_score",
        "dd2",
        "td3",
    }
)


def repo_root(start: Path | None = None) -> Path:
    """Walk parents until ``pyproject.toml`` is found."""
    here = Path(start or __file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"could not find repo root from {here}")


def silver_player_gamelog_path(root: Path, season: str) -> Path:
    return (
        root
        / "data"
        / "silver"
        / "nba"
        / season
        / "regular_season"
        / "player_gamelogs.parquet"
    )


def list_silver_files(
    root: Path,
    seasons: Sequence[str] = ALL_SEASONS,
) -> list[dict[str, object]]:
    """Return the real silver gamelog files for the requested seasons."""
    files: list[dict[str, object]] = []
    silver_root = root / "data" / "silver" / "nba"
    if not silver_root.is_dir():
        raise FileNotFoundError(silver_root)

    for season in seasons:
        path = silver_player_gamelog_path(root, season)
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append(
            {
                "season": season,
                "path": path,
                "relative_path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
            }
        )
    extras = sorted(
        path
        for path in silver_root.rglob("*")
        if path.is_file() and path.name != ".DS_Store"
        and path.name != "player_gamelogs.parquet"
        and path.name != CLEAN_PARQUET.name
    )
    if extras:
        raise ValueError(
            "unexpected files under data/silver/nba: "
            + ", ".join(str(path.relative_to(root)) for path in extras)
        )
    return files


def load_regular_season_logs(
    root: Path,
    seasons: Sequence[str] = ALL_SEASONS,
) -> pd.DataFrame:
    """Concatenate listed regular-season player gamelogs."""
    files = list_silver_files(root, seasons=seasons)
    frames = [pd.read_parquet(item["path"]) for item in files]
    frame = pd.concat(frames, ignore_index=True, sort=False)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    unexpected = set(frame["season_type"].dropna().unique()) - {"Regular Season"}
    if unexpected:
        raise ValueError(f"non regular-season rows present: {sorted(unexpected)}")
    return frame.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def column_inventory(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, nulls, and unique counts."""
    rows = []
    n = len(frame)
    for column in frame.columns:
        series = frame[column]
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "nulls": int(series.isna().sum()),
                "null_share": float(series.isna().mean()) if n else 0.0,
                "nunique": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def column_availability(columns: Iterable[str]) -> pd.DataFrame:
    """Tag every loaded column as pregame, after-game, label, or drop."""
    rows = []
    for column in columns:
        if column in DROP_COLUMNS:
            availability = "drop"
            note = "duplicate, empty, or not an NBA modeling field"
        elif column in LABEL_COLUMNS:
            availability = "label"
            note = "target; known only after the game"
        elif column in PREGAME_COLUMNS:
            availability = "known_before_tip"
            note = (
                "closing line, known before tip when present"
                if column in {"game_total", "team_spread", "player_team_spread"}
                else "schedule or roster identity"
            )
        else:
            availability = "known_after_game"
            note = "box score, tracking, or result; use only as a lag"
        rows.append(
            {
                "column": column,
                "availability": availability,
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def pregame_columns(columns: Iterable[str]) -> list[str]:
    tags = column_availability(columns)
    return tags.loc[tags["availability"] == "known_before_tip", "column"].tolist()


def after_game_columns(columns: Iterable[str]) -> list[str]:
    tags = column_availability(columns)
    return tags.loc[
        tags["availability"].isin(["known_after_game", "label"]),
        "column",
    ].tolist()


def assert_dev_only(frame: pd.DataFrame) -> None:
    """Refuse holdout seasons in label, drift, or coverage analysis."""
    if "season_year" not in frame.columns:
        raise ValueError("season_year is required")
    holdout = sorted(set(frame["season_year"].astype(str)) & set(HOLDOUT_SEASONS))
    if holdout:
        raise ValueError(
            "holdout seasons cannot be used for label analysis: "
            + ", ".join(holdout)
        )


def split_dev_holdout(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seasons = frame["season_year"].astype(str)
    dev = frame.loc[seasons.isin(DEV_SEASONS)].copy()
    holdout = frame.loc[seasons.isin(HOLDOUT_SEASONS)].copy()
    return dev, holdout


def is_home_game(matchup: pd.Series) -> pd.Series:
    text = matchup.astype("string")
    home = text.str.contains("vs.", regex=False, na=False)
    away = text.str.contains("@", regex=False, na=False)
    if bool((home == away).any()):
        raise ValueError("matchup is neither home nor away for some rows")
    return home


def universe_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    minutes = pd.to_numeric(frame["minutes"], errors="coerce")
    comments = frame["comment"].fillna("").astype(str).str.strip()
    team_sizes = frame.groupby(["game_id", "team_id"]).size()
    return {
        "rows": int(len(frame)),
        "players": int(frame["player_id"].nunique()),
        "games": int(frame["game_id"].nunique()),
        "team_games": int(frame.groupby(["game_id", "team_id"]).ngroups),
        "zero_minute_rows": int((minutes.fillna(0) == 0).sum()),
        "positive_minute_rows": int((minutes > 0).sum()),
        "available_flag_not_one": int((frame["available_flag"] != 1).sum()),
        "dnp_comment_rows": int((comments != "").sum()),
        "median_players_per_team_game": float(team_sizes.median()),
        "min_players_per_team_game": int(team_sizes.min()),
        "max_players_per_team_game": int(team_sizes.max()),
    }


def filter_cascade(
    frame: pd.DataFrame,
    minute_cuts: Sequence[float] = MINUTE_CUTS,
) -> pd.DataFrame:
    """Show how many rows each universe filter removes."""
    minutes = pd.to_numeric(frame["minutes"], errors="coerce")
    rows = [
        {
            "filter": "raw",
            "rows_remaining": int(len(frame)),
            "rows_removed": 0,
        }
    ]
    remaining = frame.loc[minutes > 0]
    rows.append(
        {
            "filter": "minutes > 0",
            "rows_remaining": int(len(remaining)),
            "rows_removed": int(len(frame) - len(remaining)),
        }
    )
    for cut in minute_cuts:
        kept = remaining.loc[
            pd.to_numeric(remaining["minutes"], errors="coerce") >= cut
        ]
        rows.append(
            {
                "filter": f"minutes >= {cut:g}",
                "rows_remaining": int(len(kept)),
                "rows_removed": int(len(remaining) - len(kept)),
            }
        )
    return pd.DataFrame(rows)


def _nearest_regulation_minutes(total: float) -> float:
    candidates = [240.0 + 25.0 * extra for extra in range(0, 6)]
    return min(candidates, key=lambda value: abs(value - total))


def integrity_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    """Player-game uniqueness, missing labels, minutes, and point add-up."""
    duplicate_player_games = int(
        frame.duplicated(["game_id", "player_id"]).sum()
    )
    team_games = (
        frame.groupby(["game_id", "team_id"], as_index=False)
        .agg(
            player_pts=("pts", "sum"),
            team_pts=("team_pts", "first"),
            team_minutes=("minutes", "sum"),
            n_players=("player_id", "size"),
            n_team_pts=("team_pts", "nunique"),
        )
    )
    minute_gap = (
        team_games["team_minutes"]
        - team_games["team_minutes"].map(_nearest_regulation_minutes)
    ).abs()
    missing_core = {
        column: int(frame[column].isna().sum())
        for column in (
            "game_id",
            "player_id",
            "game_date",
            "minutes",
            "pts",
            "team_pts",
            "team_pace",
        )
        if column in frame.columns
    }
    return {
        "rows": int(len(frame)),
        "duplicate_player_games": duplicate_player_games,
        "full_row_duplicates": int(frame.duplicated().sum()),
        "missing_pts": missing_core.get("pts", 0),
        "missing_minutes": missing_core.get("minutes", 0),
        "missing_team_pts": missing_core.get("team_pts", 0),
        "missing_team_pace": missing_core.get("team_pace", 0),
        "team_games": int(len(team_games)),
        "inconsistent_team_pts_within_team_game": int(
            (team_games["n_team_pts"] != 1).sum()
        ),
        "player_points_mismatch_team_games": int(
            (team_games["player_pts"] != team_games["team_pts"]).sum()
        ),
        "team_minutes_min": float(team_games["team_minutes"].min()),
        "team_minutes_median": float(team_games["team_minutes"].median()),
        "team_minutes_max": float(team_games["team_minutes"].max()),
        "team_minutes_below_239": int((team_games["team_minutes"] < 239).sum()),
        "team_minutes_outside_one_minute": int((minute_gap > 1.0).sum()),
        "max_team_minute_gap": float(minute_gap.max()) if len(minute_gap) else 0.0,
        "games_without_two_teams": int(
            (frame.groupby("game_id")["team_id"].nunique() != 2).sum()
        ),
    }


def missing_by_season(frame: pd.DataFrame) -> pd.DataFrame:
    """Null counts for columns that are missing in at least one row."""
    pieces = []
    for season, group in frame.groupby("season_year", sort=True):
        nulls = group.isna().sum()
        nulls = nulls[nulls > 0]
        for column, count in nulls.items():
            pieces.append(
                {
                    "season_year": season,
                    "column": column,
                    "nulls": int(count),
                    "rows": int(len(group)),
                }
            )
    if not pieces:
        return pd.DataFrame(columns=["season_year", "column", "nulls", "rows"])
    return pd.DataFrame(pieces)


def label_summary(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Points and points-per-minute distributions. Development seasons only."""
    assert_dev_only(frame)
    played = frame.loc[pd.to_numeric(frame["minutes"], errors="coerce") > 0].copy()
    played["pts_per_min"] = played["pts"] / played["minutes"]
    by_season = (
        played.groupby("season_year", as_index=False)
        .agg(
            appearances=("pts", "size"),
            pts_mean=("pts", "mean"),
            pts_std=("pts", "std"),
            pts_p50=("pts", "median"),
            pts_p90=("pts", lambda s: float(s.quantile(0.90))),
            pts_max=("pts", "max"),
            zero_pts_share=("pts", lambda s: float((s == 0).mean())),
            ppm_mean=("pts_per_min", "mean"),
            ppm_p50=("pts_per_min", "median"),
            ppm_p90=("pts_per_min", lambda s: float(s.quantile(0.90))),
            ppm_max=("pts_per_min", "max"),
            minutes_mean=("minutes", "mean"),
        )
    )
    extremes = played.nlargest(10, "pts_per_min")[
        ["season_year", "player_name", "game_date", "minutes", "pts", "pts_per_min"]
    ]
    return {"by_season": by_season, "ppm_extremes": extremes, "played": played}


def drift_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Season averages of minutes, pace, scoring, and 3PA. Development only."""
    assert_dev_only(frame)
    played = frame.loc[pd.to_numeric(frame["minutes"], errors="coerce") > 0]
    team_games = frame.drop_duplicates(["game_id", "team_id"])
    player = (
        played.groupby("season_year", as_index=False)
        .agg(
            appearances=("player_id", "size"),
            minutes_mean=("minutes", "mean"),
            pts_mean=("pts", "mean"),
            fg3_a_mean=("fg3_a", "mean"),
        )
    )
    team = (
        team_games.groupby("season_year", as_index=False)
        .agg(
            games=("game_id", "nunique"),
            team_games=("game_id", "size"),
            team_pts_mean=("team_pts", "mean"),
            team_pace_mean=("team_pace", "mean"),
            team_fg3_a_mean=("team_fg3_a", "mean"),
            team_poss_mean=("team_poss", "mean"),
        )
    )
    return player.merge(team, on="season_year", how="left")


def coverage_summary(
    frame: pd.DataFrame,
    min_prior_games: int = MIN_PRIOR_GAMES,
) -> dict[str, object]:
    """Games per player and rows that already have enough prior games."""
    ordered = frame.sort_values(
        ["player_id", "game_date", "game_id"]
    ).copy()
    ordered["prior_games"] = ordered.groupby("player_id").cumcount()
    player_games = (
        ordered.groupby("player_id", as_index=False)
        .agg(
            games=("game_id", "size"),
            player_name=("player_name", "last"),
            first_season=("season_year", "first"),
            last_season=("season_year", "last"),
        )
    )
    by_season = (
        ordered.groupby("season_year", as_index=False)
        .agg(
            rows=("player_id", "size"),
            players=("player_id", "nunique"),
            rows_with_min_prior=(
                "prior_games",
                lambda s: int((s >= min_prior_games).sum()),
            ),
        )
    )
    by_season["share_with_min_prior"] = (
        by_season["rows_with_min_prior"] / by_season["rows"]
    )
    return {
        "player_games": player_games,
        "by_season": by_season,
        "rows": int(len(ordered)),
        "players": int(player_games["player_id"].nunique()),
        "median_games_per_player": float(player_games["games"].median()),
        "players_below_min_games": int(
            (player_games["games"] < min_prior_games).sum()
        ),
        "rows_with_min_prior": int((ordered["prior_games"] >= min_prior_games).sum()),
        "share_with_min_prior": float(
            (ordered["prior_games"] >= min_prior_games).mean()
        ),
        "frame": ordered,
    }


def season_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per season: dates, games, and whether the season looks complete."""
    rows = []
    expected_games = {
        "2018-19": 1230,
        "2019-20": 1230,
        "2020-21": 1080,
        "2021-22": 1230,
        "2022-23": 1230,
        "2023-24": 1230,
        "2024-25": 1230,
        "2025-26": 1230,
        "2026-27": 1230,
    }
    for season, group in frame.groupby("season_year", sort=True):
        games = int(group["game_id"].nunique())
        expected = expected_games.get(str(season))
        rows.append(
            {
                "season_year": season,
                "start": group["game_date"].min(),
                "end": group["game_date"].max(),
                "games": games,
                "expected_games": expected,
                "complete_schedule": bool(expected is not None and games == expected),
                "players": int(group["player_id"].nunique()),
                "rows": int(len(group)),
                "holdout": str(season) in HOLDOUT_SEASONS,
            }
        )
    return pd.DataFrame(rows)


def build_clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep appearances, drop junk columns, and flag holdout rows.

    The clean table still contains after-game box scores so later
    notebooks can build lagged features. Those columns are not
    pregame features.
    """
    minutes = pd.to_numeric(frame["minutes"], errors="coerce")
    clean = frame.loc[minutes > 0].copy()
    drop = [column for column in DROP_COLUMNS if column in clean.columns]
    clean = clean.drop(columns=drop)
    clean["is_home"] = is_home_game(clean["matchup"]).astype(int)
    clean["is_holdout"] = clean["season_year"].astype(str).isin(HOLDOUT_SEASONS)
    clean["pts_per_min"] = clean["pts"] / clean["minutes"]
    clean = clean.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)
    clean["prior_appearances"] = clean.groupby("player_id").cumcount()
    if clean.duplicated(["game_id", "player_id"]).any():
        raise ValueError("clean frame still has duplicate player-games")
    return clean.sort_values(
        ["game_date", "game_id", "team_id", "player_id"]
    ).reset_index(drop=True)


def save_clean_parquet(frame: pd.DataFrame, root: Path) -> Path:
    path = root / CLEAN_PARQUET
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def availability_counts(tags: pd.DataFrame) -> pd.DataFrame:
    return (
        tags.groupby("availability", as_index=False)
        .agg(columns=("column", "size"))
        .sort_values("availability")
        .reset_index(drop=True)
    )
