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
from src.pipeline.bronze.play_by_play import play_by_play_path, validate_season

logger = logging.getLogger(__name__)


def _blank_substitution_games(pbp: pd.DataFrame) -> list[str]:
    if "actionType" not in pbp.columns or "description" not in pbp.columns:
        return []
    blank = pbp["actionType"].astype(str).str.lower().eq("substitution") & pbp["description"].map(
        lambda value: pd.isna(value) or not str(value).strip()
    )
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
        logger.info("Fetching rotation for %d games with blank substitutions", len(blanks))
        rotation = fetch_rotations(blanks)
    if rotation is not None and blanks:
        pbp = restore_blank_substitutions(pbp, box, rotation)

    box = box.copy()
    box["game_id"] = box["game_id"].astype(str)
    pbp["gameId"] = pbp["gameId"].astype(str)
    frames = []
    failed: list[tuple[str, str]] = []
    for game_id, game in pbp.groupby("gameId", sort=False):
        try:
            frames.append(clean_pbp(game, box[box["game_id"].eq(game_id)]))
        except Exception as error:
            failed.append((str(game_id), str(error)))
            logger.warning("lineup cleaner skipped %s: %s", game_id, error)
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

    folder = (Path(root) if root is not None else repo_root()) / "data" / "silver" / "nba" / validate_season(season)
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

        fetch_season_play_by_play(
            season,
            silver_dir=base / "data" / "silver",
            output_dir=raw_dir,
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
    return build_from_cleaned(cleaned, built, logs_path)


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
    run_pbp_waves(args.season, fetch=args.fetch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
