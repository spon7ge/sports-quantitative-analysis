"""Pinnacle full-game spread and total available before tip-off."""

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from src.scrapers.arbitrage import canonical_team
from src.scrapers.game_clock import parse_start
from src.scrapers.snapshot_io import read_snapshot, snapshot_paths

_ARCHIVE_TZ = ZoneInfo("America/Los_Angeles")


def pinnacle_pre_tip_lines(props_root, home, away, slate_date):
    """Home spread and game total from the latest pre-tip Pinnacle team snapshot.

    Spread uses the home side's line, the same convention as
    TeamOutcome.spread(): -8.5 means home is favored by 8.5. Missing files,
    a missing game, or a game with no full-game line return None for that
    market. Snapshots fetched after tip-off are ignored.
    """
    home_id = canonical_team(home, "nba")
    away_id = canonical_team(away, "nba")
    if home_id is None or away_id is None:
        return None, None
    wanted = frozenset({home_id, away_id})
    slate = date.fromisoformat(slate_date)
    folder = Path(props_root) / "pinnacle" / "nba"
    best = None
    for day in (slate - timedelta(days=1), slate, slate + timedelta(days=1)):
        pattern = f"pinnacle_nba_{day.isoformat()}_??????_team"
        for path in snapshot_paths(folder, pattern):
            payload = read_snapshot(path)
            fetched = _fetched_at(payload, path)
            game = _match_game(payload, wanted)
            if game is None:
                continue
            tip = parse_start(game.get("start_time") or game.get("scheduled"))
            if tip is None or fetched > tip:
                continue
            if tip.astimezone(_ARCHIVE_TZ).date() != slate:
                continue
            spread, total = _full_game_lines(game, home_id)
            if spread is None and total is None:
                continue
            if best is None or fetched >= best[0]:
                best = (fetched, spread, total)
    if best is None:
        return None, None
    return best[1], best[2]


def _fetched_at(payload, path):
    raw = payload.get("fetched_at")
    if raw:
        fetched = datetime.fromisoformat(str(raw))
        if fetched.tzinfo is None:
            raise ValueError(f"{path.name}: fetched_at must include a timezone offset")
        return fetched
    stamp = path.stem.split("_")[2:4]
    return datetime.fromisoformat(f"{stamp[0]}T{stamp[1]}").replace(tzinfo=_ARCHIVE_TZ)


def _match_game(payload, wanted):
    for game in payload.get("games") or []:
        if not isinstance(game, dict):
            continue
        teams = set()
        label = str(game.get("label") or game.get("name") or "")
        for part in game.get("participants") or []:
            team_id = canonical_team(str(part), "nba")
            if team_id:
                teams.add(team_id)
        if len(teams) != 2:
            for token in label.replace(" vs ", " @ ").split(" @ "):
                team_id = canonical_team(token, "nba")
                if team_id:
                    teams.add(team_id)
        if teams == set(wanted):
            return game
    return None


def _full_game_lines(game, home_id):
    markets = game.get("team_markets") or {}
    spread = _home_spread(markets.get("spread") or [], home_id)
    total = _game_total(markets.get("total") or [])
    return spread, total


def _main_period_zero(blocks):
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("period") not in (0, None):
            continue
        if block.get("is_alternate"):
            continue
        return block
    return None


def _home_spread(blocks, home_id):
    block = _main_period_zero(blocks)
    if block is None:
        return None
    home_line = None
    away_line = None
    for line in block.get("lines") or []:
        if not isinstance(line, dict) or line.get("points") is None:
            continue
        points = float(line["points"])
        side = str(line.get("side") or "")
        team_id = canonical_team(str(line.get("team") or ""), "nba")
        if side == "home" or team_id == home_id:
            home_line = points
        elif side == "away" or (team_id is not None and team_id != home_id):
            away_line = points
    if home_line is not None:
        return home_line
    if away_line is not None:
        return -away_line
    return None


def _game_total(blocks):
    block = _main_period_zero(blocks)
    if block is None:
        return None
    for line in block.get("lines") or []:
        if isinstance(line, dict) and line.get("points") is not None:
            return float(line["points"])
    return None
