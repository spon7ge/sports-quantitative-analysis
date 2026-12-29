"""Three waves of play-by-play.

Wave 1 fetches the raw feed into ``data/PlayByPlay/raw``.
Wave 2 is the lineup cleaner: raw rows become the cleaned file, and the
clock stays ``PT12M00.00S``.
Wave 3 reads that cleaned file and writes events, stints, and player/team games.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.paths import cleaned_pbp, repo_root
from src.pbp_cleaning import clean_pbp, restore_blank_substitutions
from src.pipeline.bronze.play_by_play import (
    completed_game_ids,
    normalize_game_id,
    play_by_play_path,
    validate_season,
)

logger = logging.getLogger(__name__)


def _blank_substitution_games(pbp: pd.DataFrame) -> list[str]:
    if "actionType" not in pbp.columns or "description" not in pbp.columns:
        return []
    blank = pbp["actionType"].astype(str).str.lower().eq("substitution") & pbp[
        "description"
    ].map(lambda value: pd.isna(value) or not str(value).strip())
    if not blank.any():
        return []
    return sorted(pbp.loc[blank, "gameId"].astype(str).unique())


def fetch_rotations(game_ids: list[str]) -> pd.DataFrame:
    """GameRotation rows for games whose substitution text is blank."""

    from nba_api.stats.endpoints import gamerotation

    from src.pipeline.bronze.retry import call_with_retry

    frames = []
    for game_id in game_ids:

        def request(game_id: str = game_id) -> pd.DataFrame:
            endpoint = gamerotation.GameRotation(game_id=game_id, timeout=60)
            return pd.concat(
                [
                    endpoint.home_team.get_data_frame(),
                    endpoint.away_team.get_data_frame(),
                ],
                ignore_index=True,
            )

        frames.append(call_with_retry(request, label=f"rotation {game_id}"))
    return pd.concat(frames, ignore_index=True)


def clean_fetched_pbp(
    raw: str | Path,
    logs: str | Path | pd.DataFrame,
    dest: str | Path,
    rotation: pd.DataFrame | None = None,
) -> Path:
    """Wave 2. Turn a fetched play-by-play file into the cleaned lineup file.

    A game with blank substitutions is filled from GameRotation. A game that
    still has no lineup is left out and reported, so the rest of the season
    still reaches the next cleaner.
    """

    box = logs if isinstance(logs, pd.DataFrame) else pd.read_parquet(logs)
    pbp = pd.read_parquet(raw)
    blanks = _blank_substitution_games(pbp)
    if blanks and rotation is None:
        logger.info(
            "Fetching rotation for %d games with blank substitutions", len(blanks)
        )
        rotation = fetch_rotations(blanks)
    if rotation is not None and blanks:
        pbp = restore_blank_substitutions(pbp, box, rotation)

    box = box.copy()
    box["game_id"] = box["game_id"].astype(str)
    pbp["gameId"] = pbp["gameId"].astype(str)
    frames = []
    failed: list[tuple[str, str]] = []
    for game_id, game in pbp.groupby("gameId", sort=False):
        game_box = box[box["game_id"].eq(game_id)]
        try:
            frames.append(clean_pbp(game, game_box, repair=False))
            continue
        except Exception as error:
            first_error = error
        try:
            repaired = clean_pbp(game, game_box)
        except Exception:
            failed.append((str(game_id), str(first_error)))
            logger.warning("lineup cleaner skipped %s: %s", game_id, first_error)
            continue
        game_rotation = _rotation_for_game(rotation, str(game_id))
        if game_rotation is None:
            try:
                game_rotation = fetch_rotations([str(game_id)])
            except Exception as rotation_error:
                logger.warning(
                    "rotation fetch failed for %s: %s", game_id, rotation_error
                )
        if game_rotation is None:
            frames.append(repaired)
            continue
        try:
            frames.append(clean_pbp(game, game_box, rotation=game_rotation))
        except Exception:
            frames.append(repaired)
    if not frames:
        raise RuntimeError("lineup cleaner produced no games")
    cleaned = pd.concat(frames, ignore_index=True)
    cleaned = cleaned.sort_values(["gameId", "actionId"], kind="stable")
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(destination, index=False)
    if failed:
        logger.warning(
            "lineup cleaner skipped %d games: %s",
            len(failed),
            [game_id for game_id, _message in failed],
        )
    return destination


def build_from_cleaned(
    cleaned: str | Path,
    dest_dir: str | Path,
    logs: str | Path | None = None,
) -> Path:
    """Wave 3. Run the new cleaner on a cleaned lineup file."""

    from src.pbp_clean import main

    destination = Path(dest_dir)
    logs_path = None if logs is None else str(logs)
    main(str(cleaned), str(destination), logs_path)
    return destination


def season_gamelogs(season: str, root: str | Path | None = None) -> pd.DataFrame:
    """Box scores for every season type, the roster wave 2 and wave 3 share."""

    folder = (
        (Path(root) if root is not None else repo_root())
        / "data"
        / "silver"
        / "nba"
        / validate_season(season)
    )
    paths = sorted(folder.glob("*/player_gamelogs.parquet"))
    if not paths:
        raise FileNotFoundError(f"no player_gamelogs.parquet under {folder}")
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


def _rotation_for_game(
    rotation: pd.DataFrame | None, game_id: str
) -> pd.DataFrame | None:
    """Rows for this game, or None when the frame is missing or for other games."""

    if rotation is None or rotation.empty or "GAME_ID" not in rotation.columns:
        return None
    wanted = normalize_game_id(game_id)
    matched = rotation.loc[rotation["GAME_ID"].map(normalize_game_id).eq(wanted)]
    if matched.empty:
        return None
    return matched


def _game_ids(values: pd.Series) -> set[str]:
    return {normalize_game_id(value) for value in values.dropna().tolist()}


def assert_pbp_ready(
    season: str,
    root: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> None:
    """Fail unless raw and cleaned play-by-play cover the current gamelogs.

    Older games the lineup cleaner skipped can stay out of events. Games on
    the latest gamelog date cannot: those are the ones a stats refresh just
    added, and the engine reads cleaned events for them.
    """
    if data_dir is not None:
        data = Path(data_dir)
        logs = season_gamelogs_from_data(season, data)
    else:
        base = Path(root) if root is not None else repo_root()
        data = base / "data"
        logs = season_gamelogs(season, base)

    season = validate_season(season)
    logs = logs.copy()
    logs["game_id"] = logs["game_id"].map(normalize_game_id)
    logs["game_date"] = pd.to_datetime(logs["game_date"])
    log_ids = set(logs["game_id"])
    raw_path = play_by_play_path(data / "PlayByPlay" / "raw", season)
    raw_ids = completed_game_ids(raw_path)
    missing_raw = sorted(log_ids - raw_ids)
    if missing_raw:
        raise RuntimeError(
            "raw play-by-play is missing "
            f"{len(missing_raw)} gamelog games, e.g. {missing_raw[:5]}"
        )

    events_path = data / "PlayByPlay" / "built" / f"s{season[-2:]}" / "events.parquet"
    if not events_path.is_file():
        raise RuntimeError(f"cleaned play-by-play is missing {events_path}")
    events = pd.read_parquet(events_path, columns=["gameId"])
    event_ids = _game_ids(events["gameId"])
    last = logs["game_date"].max()
    latest_ids = set(logs.loc[logs["game_date"].eq(last), "game_id"])
    missing_latest = sorted(latest_ids - event_ids)
    if missing_latest:
        raise RuntimeError(
            f"cleaned play-by-play is missing latest games {missing_latest[:5]}"
        )


def season_gamelogs_from_data(season: str, data_dir: str | Path) -> pd.DataFrame:
    folder = Path(data_dir) / "silver" / "nba" / validate_season(season)
    paths = sorted(folder.glob("*/player_gamelogs.parquet"))
    if not paths:
        raise FileNotFoundError(f"no player_gamelogs.parquet under {folder}")
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


def run_pbp_waves(
    season: str,
    *,
    fetch: bool = False,
    root: str | Path | None = None,
) -> Path:
    """Run wave 2 and wave 3. Pass ``fetch=True`` to refresh the raw file first."""

    base = Path(root) if root is not None else repo_root()
    season = validate_season(season)
    raw_dir = base / "data" / "PlayByPlay" / "raw"
    if fetch:
        from src.pipeline.bronze.play_by_play import fetch_season_play_by_play

        fetched = fetch_season_play_by_play(
            season,
            silver_dir=base / "data" / "silver",
            output_dir=raw_dir,
        )
        if fetched.failed:
            raise RuntimeError(
                "play-by-play fetch failed for "
                f"{len(fetched.failed)} games: {list(fetched.failed)}"
            )

    logs = season_gamelogs(season, base)
    cleaned = clean_fetched_pbp(
        play_by_play_path(raw_dir, season),
        logs,
        cleaned_pbp(season, base),
    )
    built = base / "data" / "PlayByPlay" / "built" / f"s{season[-2:]}"
    built.mkdir(parents=True, exist_ok=True)
    logs_path = built / "gamelogs.parquet"
    logs.to_parquet(logs_path, index=False)
    built_path = build_from_cleaned(cleaned, built, logs_path)
    repaired = _repair_minute_gaps(
        season,
        play_by_play_path(raw_dir, season),
        logs,
        cleaned,
        built,
        logs_path,
    )
    if repaired:
        built_path = built
    assert_pbp_ready(season, base)
    return built_path


_EVENT_LINEUP_IDS = tuple(
    [f"home_{number}_id" for number in range(1, 6)]
    + [f"away_{number}_id" for number in range(1, 6)]
)


def minute_gap_games(
    events: pd.DataFrame, logs: pd.DataFrame, threshold: float = 0.5
) -> list[str]:
    """Games whose on-court minutes miss the box score by more than the threshold."""

    needed = ("gameId", "dur", *_EVENT_LINEUP_IDS)
    missing = [column for column in needed if column not in events.columns]
    if missing:
        raise ValueError(f"events missing minute columns: {missing}")
    played_rows = []
    for record in events.loc[:, list(needed)].itertuples(index=False):
        game_id = normalize_game_id(record.gameId)
        duration = float(record.dur)
        for column in _EVENT_LINEUP_IDS:
            player_id = getattr(record, column)
            if pd.isna(player_id):
                continue
            played_rows.append(
                {
                    "game_id": game_id,
                    "player_id": int(player_id),
                    "seconds": duration,
                }
            )
    if not played_rows:
        return []
    played = (
        pd.DataFrame(played_rows)
        .groupby(["game_id", "player_id"], as_index=False)["seconds"]
        .sum()
    )
    played["minutes"] = played["seconds"] / 60.0
    box = logs.loc[:, ["game_id", "player_id", "min"]].copy()
    box["game_id"] = box["game_id"].map(normalize_game_id)
    box["player_id"] = box["player_id"].astype("int64")
    joined = box.merge(
        played.loc[:, ["game_id", "player_id", "minutes"]],
        on=["game_id", "player_id"],
        how="left",
    )
    joined["minutes"] = joined["minutes"].fillna(0.0)
    event_games = set(played["game_id"])
    bad = joined.loc[
        joined["game_id"].isin(event_games)
        & (joined["minutes"] - joined["min"]).abs().gt(threshold)
    ]
    return sorted(bad["game_id"].unique().tolist())


def _repair_minute_gaps(
    season: str,
    raw: Path,
    logs: pd.DataFrame,
    cleaned: Path,
    built: Path,
    logs_path: Path,
) -> list[str]:
    """Re-clean only games whose minutes miss, using GameRotation."""

    events_path = built / "events.parquet"
    if not events_path.is_file():
        return []
    events = pd.read_parquet(events_path)
    failed = minute_gap_games(events, logs)
    if not failed:
        return []
    logger.info(
        "Re-cleaning %d games whose minutes miss the box score: %s",
        len(failed),
        failed,
    )
    try:
        rotation = fetch_rotations(failed)
    except Exception as error:
        logger.warning("rotation fetch failed for minute gaps: %s", error)
        return []
    raw_pbp = pd.read_parquet(raw)
    raw_pbp["gameId"] = raw_pbp["gameId"].map(normalize_game_id)
    box = logs.copy()
    box["game_id"] = box["game_id"].map(normalize_game_id)
    cleaned_frame = pd.read_parquet(cleaned)
    cleaned_frame["gameId"] = cleaned_frame["gameId"].map(normalize_game_id)
    repaired_ids = []
    for game_id in failed:
        game = raw_pbp.loc[raw_pbp["gameId"].eq(game_id)]
        game_box = box.loc[box["game_id"].eq(game_id)]
        game_rotation = _rotation_for_game(rotation, game_id)
        if game.empty or game_box.empty or game_rotation is None:
            logger.warning(
                "minute repair skipped %s: missing feed or rotation", game_id
            )
            continue
        try:
            fixed = clean_pbp(game, game_box, rotation=game_rotation)
        except Exception as error:
            logger.warning("minute repair failed for %s: %s", game_id, error)
            continue
        cleaned_frame = cleaned_frame.loc[cleaned_frame["gameId"].ne(game_id)]
        cleaned_frame = pd.concat([cleaned_frame, fixed], ignore_index=True)
        repaired_ids.append(game_id)
    if not repaired_ids:
        return []
    cleaned_frame = cleaned_frame.sort_values(["gameId", "actionId"], kind="stable")
    cleaned_frame.to_parquet(cleaned, index=False)
    build_from_cleaned(cleaned, built, logs_path)
    logger.info("minute repair rewrote %s", repaired_ids)
    return repaired_ids


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Clean fetched play-by-play, then build events and player games"
    )
    parser.add_argument("--season", default="2026-27")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Wave 1: download raw play-by-play before cleaning",
    )
    args = parser.parse_args(argv)
    try:
        run_pbp_waves(args.season, fetch=args.fetch)
    except Exception as error:
        logger.error("play-by-play refresh failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
