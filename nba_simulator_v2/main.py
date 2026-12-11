"""Run one upcoming slate through the five layers and return the prop portfolio.

Game state turns the newest Pinnacle spread and total into a margin and a
total. Pace and the minutes model read that market line. The latent shocks
are drawn and are not passed to pace. Each usage path draws minutes from
the quantile model and retargets the rotation template, so the lineup
changes with the minute draw. ``select_props`` prices the draws. This
script does not place a bet.

Personal fouls are 0 because the fitted usage model does not simulate them.
The quantile draw is the minute distribution. A second noise layer is not
added on top of it.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SIMULATOR = REPO / "nba_simulator_v2"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LAYERS = {
    "l0": SIMULATOR / "00_game_state",
    "l1": SIMULATOR / "01_game_enviroment",
    "l2": SIMULATOR / "02_player_rotation",
    "l3": SIMULATOR / "03_usage_distribution",
}
_COLLISIONS = ("config", "models", "snapshots", "latent", "devig", "validation", "proxy_line")
_SHORT_NAME = {
    "LA Lakers": "LAL",
    "LA Clippers": "LAC",
    "GS Warriors": "GSW",
    "NY Knicks": "NYK",
    "NO Pelicans": "NOP",
    "SA Spurs": "SAS",
    "PHO Suns": "PHX",
}
_DRAW_COLUMNS = (
    "game_id",
    "draw_id",
    "player_id",
    "team_id",
    "PTS",
    "FGM",
    "FGA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
    "MIN",
)
_STAT_COLUMN = {
    "pts": "PTS",
    "fgm": "FGM",
    "fga": "FGA",
    "fg3m": "3PM",
    "fg3a": "3PA",
    "ftm": "FTM",
    "fta": "FTA",
    "reb": "REB",
    "ast": "AST",
    "tov": "TOV",
    "stl": "STL",
    "blk": "BLK",
}


@dataclass(frozen=True)
class SlateGame:
    matchup_id: str
    slate_date: str
    start: str
    home_abbr: str
    away_abbr: str
    home_team_id: int
    away_team_id: int
    spread_home: float
    total_line: float
    spread_home_american: float
    spread_away_american: float
    over_american: float
    under_american: float
    home_lineup: dict
    away_lineup: dict
    lineup_fetched_at: str
    snapshot_ts: str


class _Layer:
    """Put one stage on the path. Each stage has its own ``src`` package."""

    def __init__(self, root: Path):
        self.root = str(root)

    def __enter__(self):
        self._path = list(sys.path)
        self._saved = {}
        for key in list(sys.modules):
            if self._owned(key):
                self._saved[key] = sys.modules.pop(key)
        sys.path.insert(0, self.root)
        return self

    def __exit__(self, *_exc):
        for key in list(sys.modules):
            if self._owned(key):
                sys.modules.pop(key, None)
        for key, module in self._saved.items():
            if module is not None:
                sys.modules[key] = module
        sys.path[:] = self._path
        return False

    @staticmethod
    def _owned(key: str) -> bool:
        return (
            key == "src"
            or key.startswith("src.")
            or key in _COLLISIONS
            or key == "l1env"
            or key.startswith("l1env.")
        )


def name_key(name: object) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(character for character in text if not unicodedata.combining(character))
    return " ".join(text.lower().replace(".", "").replace("'", "").split())


def lineup_dir(props_dir: Path) -> Path:
    """Rotowire sits next to the book folder: ``data/props/rotowire_nba_lineup``."""
    return Path(props_dir).parents[1] / "rotowire_nba_lineup"


def require_games(games: list[SlateGame]) -> list[SlateGame]:
    if not games:
        raise SystemExit(
            "no upcoming game has a lineup and a full-game Pinnacle spread and total"
        )
    return games


def simulation_to_draws(
    game_id: str,
    simulation,
    minutes: dict,
    home_team_id: int,
    away_team_id: int,
    sides: dict,
    draw_offset: int = 0,
) -> pd.DataFrame:
    """One Stage 4 row per player per usage draw."""
    if isinstance(draw_offset, bool) or not isinstance(draw_offset, (int, np.integer)) or draw_offset < 0:
        raise ValueError("draw_offset must be a non-negative integer")
    stats = _usage_stats()
    index = {name: position for position, name in enumerate(stats)}
    values = np.asarray(simulation.stats)
    rows = []
    for player_position, player_id in enumerate(np.asarray(simulation.player_ids)):
        player = int(player_id)
        side = sides[player]
        team_id = home_team_id if side == "home" else away_team_id
        played = float(minutes.get(player, 0.0))
        for draw_id in range(values.shape[0]):
            row = {
                "game_id": str(game_id),
                "draw_id": int(draw_id) + int(draw_offset),
                "player_id": str(player),
                "team_id": str(int(team_id)),
                "PF": 0,
                "MIN": played,
            }
            for stat_name, column in _STAT_COLUMN.items():
                row[column] = int(values[draw_id, player_position, index[stat_name]])
            rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.loc[:, list(_DRAW_COLUMNS)]


def retarget_paths(
    home_template: dict,
    away_template: dict,
    quantiles: pd.DataFrame,
    home_team_id: int,
    away_team_id: int,
    *,
    n_paths: int,
    seed: int,
    retarget,
) -> list[tuple[dict, dict]]:
    """One quantile minute draw per path, retargeted so the lineup follows it.

    Home and away each get their own seed. The same seed repeats the draws.
    """
    if isinstance(n_paths, bool) or not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")
    home_rows = quantiles.loc[quantiles["team_id"].eq(home_team_id)]
    away_rows = quantiles.loc[quantiles["team_id"].eq(away_team_id)]
    paths = []
    for home_seed, away_seed in _path_seeds(seed, int(n_paths)):
        paths.append(
            (
                retarget(home_template, home_rows, random_state=int(home_seed), mode="draw"),
                retarget(away_template, away_rows, random_state=int(away_seed), mode="draw"),
            )
        )
    return paths


def _path_seeds(seed: int, n_paths: int) -> np.ndarray:
    sequence = np.random.SeedSequence([int(seed), int(n_paths)])
    seeds = np.empty((n_paths, 2), dtype=np.uint32)
    for index, child in enumerate(sequence.spawn(n_paths)):
        pair = child.spawn(2)
        seeds[index, 0] = pair[0].generate_state(1, dtype=np.uint32)[0]
        seeds[index, 1] = pair[1].generate_state(1, dtype=np.uint32)[0]
    return seeds


def quotes_on_the_floor(quotes: pd.DataFrame, draws: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop a price whose player was not on that game's simulated floor."""
    floor = set(zip(draws["game_id"].astype(str), draws["player_id"].astype(str), strict=True))
    notes = []
    kept = []
    for record in quotes.to_dict(orient="records"):
        key = (str(record["game_id"]), str(record["player_id"]))
        if key in floor:
            kept.append(record)
            continue
        notes.append(f"game {key[0]} player {key[1]} is not on the simulated floor")
    if not kept:
        return quotes.iloc[0:0].copy(), notes
    return pd.DataFrame(kept), notes


def load_slate(
    *,
    decision_ts: str,
    props_dir: Path | str,
    lineup_dir: Path | str,
    abbreviations: dict[str, str],
    team_ids: dict[str, int],
) -> tuple[list[SlateGame], list[str]]:
    """Upcoming games in the newest Pinnacle scrape that have a lineup and a line."""
    decision = _utc(decision_ts)
    _props_path, props = _latest_payload(Path(props_dir), "pinnacle_nba_*_props.json", decision)
    _team_path, teams = _latest_payload(Path(props_dir), "pinnacle_nba_*_team.json", decision)
    _lineup_path, lineups = _latest_payload(Path(lineup_dir), "rotowire_nba_*.json", decision)
    markets = {str(game.get("matchup_id")): game for game in teams.get("games") or []}
    by_teams = {}
    for game in lineups.get("games") or []:
        away = (game.get("away") or {}).get("team")
        home = (game.get("home") or {}).get("team")
        if away and home:
            by_teams[(str(away).upper(), str(home).upper())] = game
    notes = [
        f"pinnacle props {_props_path.name} fetched_at {props.get('fetched_at')}",
        f"pinnacle team {_team_path.name} fetched_at {teams.get('fetched_at')}",
        f"rotowire {_lineup_path.name} fetched_at {lineups.get('fetched_at')}",
    ]
    chosen = []
    for game in props.get("games") or []:
        matchup_id = str(game.get("matchup_id"))
        start = game.get("start_time")
        if not start:
            notes.append(f"matchup {matchup_id} has no tip time")
            continue
        if not _upcoming(start, decision):
            notes.append(f"matchup {matchup_id} tipped")
            continue
        market = markets.get(matchup_id)
        if market is None:
            notes.append(f"matchup {matchup_id} has no full-game spread and total")
            continue
        try:
            prices = _full_game_prices(market, abbreviations, team_ids)
        except (KeyError, ValueError) as error:
            notes.append(f"matchup {matchup_id} price: {error}")
            continue
        lineup = by_teams.get((prices["away_abbr"], prices["home_abbr"]))
        if lineup is None:
            notes.append(f"matchup {matchup_id} has no Rotowire lineup")
            continue
        chosen.append(
            SlateGame(
                matchup_id=matchup_id,
                slate_date=_nba_date(start),
                start=str(start),
                home_lineup=lineup["home"],
                away_lineup=lineup["away"],
                lineup_fetched_at=str(lineups.get("fetched_at")),
                snapshot_ts=str(teams.get("fetched_at")),
                **prices,
            )
        )
    return chosen, notes


def project_slate(
    games: list[SlateGame],
    *,
    n_sims: int,
    seed: int,
    roster_getter=None,
) -> tuple[pd.DataFrame, list[str]]:
    """Run game state, pace, rotation, and usage. Return the draw rows."""
    if n_sims < 2:
        raise ValueError("n_sims must be at least 2")
    slate_date = min(game.slate_date for game in games)
    season = _season_of(slate_date)
    through = (pd.Timestamp(slate_date) - pd.Timedelta(days=1)).date().isoformat()
    history = _history(season, slate_date)
    notes = [f"minutes trained through {through}", f"usage paths {n_sims}", f"usage seed {seed}"]
    targets = _game_state(games, seed)
    paces = _pace(games, targets, seed)
    templates, quantiles, rotation_notes = _rotations(games, history, through, seed, roster_getter)
    notes.extend(rotation_notes)
    schedule_for = _possession_schedule()
    frames = []
    from src.paths import usage_params_dir

    params_dir = usage_params_dir(LAYERS["l3"] / "artifacts")
    drawn_paths = {}
    with _Layer(LAYERS["l2"]):
        retarget_rotation = importlib.import_module("minutes_gbm.retarget").retarget_rotation
        for index, game in enumerate(games):
            template = templates.get(game.matchup_id)
            if template is None or paces.get(game.matchup_id) is None:
                continue
            try:
                drawn_paths[game.matchup_id] = retarget_paths(
                    template["home"],
                    template["away"],
                    quantiles,
                    game.home_team_id,
                    game.away_team_id,
                    n_paths=n_sims,
                    seed=seed + index,
                    retarget=retarget_rotation,
                )
            except ValueError as error:
                notes.append(f"matchup {game.matchup_id} minutes: {error}")
    with _Layer(LAYERS["l3"]):
        usage_params = importlib.import_module("src.fit").UsageParams
        simulate_game = importlib.import_module("src.simulate").simulate_game
        params = usage_params.load(params_dir)
        for index, game in enumerate(games):
            pace = paces.get(game.matchup_id)
            paths = drawn_paths.get(game.matchup_id)
            if pace is None or paths is None:
                continue
            game_frames = []
            scores = []
            possessions = {
                "home": pace["expected_home_possessions"],
                "away": pace["expected_away_possessions"],
            }
            for path, (home_rotation, away_rotation) in enumerate(paths):
                try:
                    schedule = schedule_for(possessions, home_rotation, away_rotation)
                except ValueError as error:
                    notes.append(f"matchup {game.matchup_id} path {path} schedule: {error}")
                    continue
                simulation = simulate_game(
                    schedule, params, n_sims=1, seed=seed + index * n_sims + path
                )
                minutes = {}
                minutes.update(home_rotation["minutes"])
                minutes.update(away_rotation["minutes"])
                sides = {
                    int(player): str(side)
                    for player, side in zip(simulation.player_ids, simulation.player_side, strict=True)
                }
                game_frames.append(
                    simulation_to_draws(
                        game.matchup_id,
                        simulation,
                        minutes,
                        game.home_team_id,
                        game.away_team_id,
                        sides,
                        draw_offset=path,
                    )
                )
                scores.append(np.asarray(simulation.score[0], dtype=float))
            if not game_frames:
                notes.append(f"matchup {game.matchup_id} produced no minute draws")
                continue
            frames.append(pd.concat(game_frames, ignore_index=True))
            score = np.vstack(scores)
            print(
                f"{game.away_abbr}@{game.home_abbr}  "
                f"mean {score[:, 0].mean():.1f}-{score[:, 1].mean():.1f}"
            )
    if not frames:
        raise SystemExit("no upcoming game produced a usage simulation")
    notes.append("personal fouls are 0; the fitted usage model does not simulate them")
    notes.append(
        "each draw samples minutes from the quantile model and retargets the rotation; the team still sums to 240"
    )
    notes.append("usage runs on that draw's lineup, so a shorter minute draw moves possessions to teammates")
    notes.append("latent shocks were drawn and were not passed to pace")
    return pd.concat(frames, ignore_index=True), notes


def main(argv: list[str] | None = None) -> int:
    """CLI. ``--paper`` only flips the Stage 5 log flag."""
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(
        description="Project the upcoming Pinnacle slate and print the prop portfolio. Does not place a bet."
    )
    parser.add_argument("--n", required=True, type=int, help="maximum picks")
    parser.add_argument("--decision-ts", default=None, help="aware UTC timestamp; default is now")
    parser.add_argument("--n-sims", type=int, default=2000, help="usage paths per game")
    parser.add_argument("--config", default=None, help="select_props YAML; default is the Stage 5 file")
    parser.add_argument("--paper", action="store_true", help="set the Stage 5 paper flag")
    parser.add_argument(
        "--book",
        choices=("pinnacle", "fanduel", "novig", "prophetx"),
        default=None,
        help="scraped book for the prop prices; the spread and total stay on Pinnacle",
    )
    args = parser.parse_args(argv)
    if args.n < 1:
        raise SystemExit("n must be positive")
    decision = args.decision_ts or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    selector = _select_props()
    config_path = Path(args.config) if args.config else SIMULATOR / "05_evaluation" / "select_props.yaml"
    base = selector.load_config(config_path)
    props_dir = _resolve(base.props_dir)
    roster_path = _resolve(base.roster_path)
    abbreviations, team_ids = _team_lookup(roster_path, _nba_date(decision))
    games, notes = load_slate(
        decision_ts=decision,
        props_dir=props_dir,
        lineup_dir=lineup_dir(props_dir),
        abbreviations=abbreviations,
        team_ids=team_ids,
    )
    for note in notes:
        print(note)
    require_games(games)
    slate_date = games[0].slate_date
    seed = int(slate_date.replace("-", ""))
    draws, project_notes = project_slate(games, n_sims=args.n_sims, seed=seed)
    for note in project_notes:
        print(note)
    output_dir = _resolve(base.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    draws_path = output_dir / f"draws_{slate_date}.parquet"
    draws.to_parquet(draws_path, index=False)
    values = asdict(base)
    values["draws_path"] = str(draws_path)
    values["n_picks"] = int(args.n)
    if args.book:
        values["book"] = args.book
    for key in ("log_path", "props_dir", "output_dir", "roster_path", "availability_path"):
        if values.get(key):
            values[key] = str(_resolve(values[key]))
    run_config = output_dir / f"select_props_{slate_date}.yaml"
    import yaml

    run_config.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    cfg = selector.load_config(run_config)
    quotes, quote_notes = selector.load_book_quotes(slate_date, decision, cfg)
    quotes, floor_notes = quotes_on_the_floor(quotes, draws)
    if quotes.empty:
        raise SystemExit("no quoted player is on a simulated floor")
    stage4 = selector.price_with_stage4(quotes, draws, cfg.seed)
    availability = selector._read_table(cfg.availability_path) if cfg.availability_path else None
    connection = selector.init_log(cfg.log_path)
    try:
        result = selector.run_book(
            stage4,
            draws,
            availability,
            decision_ts=decision,
            cfg=cfg,
            connection=connection,
            paper=bool(args.paper),
            config_path=run_config,
            repo_root=REPO,
            draw_source="stage4",
            line_source="pinnacle",
            output_path=output_dir / f"picks_{slate_date}.csv",
            notes=[*notes, *project_notes, *quote_notes, *floor_notes],
        )
    finally:
        connection.close()
    print(result["text"], end="")
    return 0


def _game_state(games: list[SlateGame], seed: int) -> dict:
    targets = {}
    with _Layer(LAYERS["l0"]):
        market_targets = importlib.import_module("snapshots").market_targets
        sample_latent = importlib.import_module("latent").sample_latent
        load_config = importlib.import_module("config").load_config
        config = load_config()
        for index, game in enumerate(games):
            snapshots = pd.DataFrame(
                [
                    {
                        "game_id": game.matchup_id,
                        "snapshot_ts": _utc(game.snapshot_ts),
                        "book": "pinnacle",
                        "spread_home": game.spread_home,
                        "spread_home_american": game.spread_home_american,
                        "spread_away_american": game.spread_away_american,
                        "total": game.total_line,
                        "over_american": game.over_american,
                        "under_american": game.under_american,
                    }
                ]
            )
            found = market_targets(snapshots, _utc(game.snapshot_ts), config)
            sample_latent(found, 5, seed + index)
            targets[game.matchup_id] = found
            print(
                f"{game.away_abbr}@{game.home_abbr}  "
                f"line {found.spread_home} / {found.total_line}  "
                f"mean margin {found.mean_margin_home:.2f}  mean total {found.mean_total:.2f}"
            )
    return targets


def _pace(games: list[SlateGame], targets: dict, seed: int) -> dict:
    paces = {}
    with _Layer(LAYERS["l1"]):
        configure_runtime_env = importlib.import_module("l1env.config").configure_runtime_env
        configure_runtime_env()
        predict = importlib.import_module("l1env.predict")
        environment = predict.Environment.load()
        for index, game in enumerate(games):
            found = targets[game.matchup_id]
            features = predict.build_matchup_features(
                environment.team_game_history,
                game.home_team_id,
                game.away_team_id,
                game.slate_date,
                game_total=found.total_line,
                home_spread=found.spread_home,
            )
            paces[game.matchup_id] = environment.predict_game_pace(
                game.home_team_id,
                game.away_team_id,
                game.slate_date,
                pregame_features=features,
                n_samples=200,
                seed=seed + index,
            )
    print(f"pace projected for {len(paces)} games")
    return paces


def _rotations(games, history, through: str, seed: int, roster_getter) -> tuple[dict, pd.DataFrame, list[str]]:
    notes = []
    rotations = {}
    with _Layer(LAYERS["l2"]):
        rotation_inputs = importlib.import_module("src.pregame_roster").rotation_inputs
        simulate_rotation = importlib.import_module("src.simulate").simulate_rotation
        load_store = importlib.import_module("src.backtest").load_store
        predict_slate = importlib.import_module("minutes_gbm.predict").predict_slate
        fetch_active_roster = importlib.import_module("src.active_roster").fetch_active_roster
        minute_role_ranks = importlib.import_module("src.active_roster").minute_role_ranks
        store = load_store()
        season = _season_of(games[0].slate_date)
        active = fetch_active_roster(season, getter=roster_getter) if roster_getter else fetch_active_roster(season)
        prepared = []
        slate_rows = []
        for game in games:
            try:
                sides = {}
                for side_name, team_id, block, spread in (
                    ("home", game.home_team_id, game.home_lineup, game.spread_home),
                    ("away", game.away_team_id, game.away_lineup, -game.spread_home),
                ):
                    roster = rotation_inputs(
                        _align_side(block, team_id, history),
                        history,
                        team_id=team_id,
                        pulled_at=game.lineup_fetched_at,
                        as_of=game.slate_date,
                        active_roster=active,
                    )
                    available = list(roster["available_player_ids"])
                    starters = list(roster["starting_five"])
                    if not set(starters) <= set(available):
                        raise ValueError("a starter is not on the active roster")
                    if len(available) < 5:
                        raise ValueError(f"fewer than five available players ({len(available)})")
                    sides[side_name] = {
                        "team_id": team_id,
                        "available": available,
                        "starters": starters,
                        "spread": spread,
                    }
                    opponent = game.away_team_id if side_name == "home" else game.home_team_id
                    for player in available:
                        slate_rows.append(
                            {
                                "game_date": game.slate_date,
                                "season": season,
                                "team_id": team_id,
                                "opp_team_id": opponent,
                                "player_id": player,
                                "is_home": side_name == "home",
                                "player_team_spread": spread,
                                "game_total": game.total_line,
                                "starter": player in starters,
                            }
                        )
                prepared.append((game, sides))
            except (ValueError, KeyError) as error:
                notes.append(f"matchup {game.matchup_id} rotation: {error}")
        if not slate_rows:
            raise SystemExit("no team had a usable roster")
        quantiles = predict_slate(pd.DataFrame(slate_rows), through=through)
        print(f"minutes model train end {pd.Timestamp(quantiles['train_end'].iloc[0]).date()}")
        for index, (game, sides) in enumerate(prepared):
            try:
                edited = {}
                for side_name, block in sides.items():
                    drawn = simulate_rotation(
                        block["team_id"],
                        game.slate_date,
                        season,
                        block["available"],
                        block["starters"],
                        n_overtime_periods=0,
                        role_ranks=minute_role_ranks(block["available"], history),
                        random_state=seed + index,
                        store=store,
                        input_provenance={
                            "setting": "pregame",
                            "source": "rotowire",
                            "pulled_at": game.lineup_fetched_at,
                        },
                    )
                    if drawn.get("status") != "supported":
                        raise ValueError(drawn.get("unsupported_reason") or "rotation unsupported")
                    edited[side_name] = drawn
                rotations[game.matchup_id] = edited
            except (ValueError, KeyError) as error:
                notes.append(f"matchup {game.matchup_id} rotation: {error}")
    print(f"rotation templates {len(rotations)}")
    return rotations, quantiles, notes


def _align_side(block: dict, team_id: int, history: pd.DataFrame) -> dict:
    card = _pregame_card()
    rows = history[history["team_id"].eq(team_id)].sort_values("game_date").groupby("player_id").tail(1)
    exact = {row.name_key: row.player_name for row in rows.itertuples(index=False)}
    stems: dict[str, list[str]] = {}
    for row in rows.itertuples(index=False):
        stems.setdefault(row.stem, [])
        if row.player_name not in stems[row.stem]:
            stems[row.stem].append(row.player_name)

    def canon(label: str) -> str:
        found = exact.get(name_key(label))
        if found:
            return found
        hits = stems.get(card.strip_generation(name_key(label)), [])
        if len(hits) == 1:
            return hits[0]
        return label

    side = {"status": block.get("status"), "lineup": [], "may_not_play": []}
    for row in block.get("lineup") or []:
        side["lineup"].append({**row, "name": canon(row["name"])})
    for row in block.get("may_not_play") or []:
        side["may_not_play"].append({**row, "name": canon(row.get("name", ""))})
    return side


def _history(season: str, slate_date: str) -> pd.DataFrame:
    from src.paths import player_gamelogs

    box = pd.read_parquet(
        player_gamelogs(season, REPO),
        columns=["player_id", "player_name", "team_id", "team_abbreviation", "game_date", "min", "season_year"],
    )
    box["game_date"] = pd.to_datetime(box["game_date"])
    box["minutes"] = pd.to_numeric(box["min"], errors="coerce")
    if "season_year" in box.columns:
        box = box.loc[box["season_year"].eq(season)]
    history = box.loc[(box["game_date"] < slate_date) & (box["minutes"] > 0)].copy()
    card = _pregame_card()
    history["name_key"] = history["player_name"].map(name_key)
    history["stem"] = history["name_key"].map(card.strip_generation)
    return history


def _team_lookup(roster_path: Path, slate_date: str) -> tuple[dict[str, str], dict[str, int]]:
    roster = pd.read_parquet(roster_path, columns=["game_date", "team_id", "team_abbreviation"])
    roster["game_date"] = pd.to_datetime(roster["game_date"])
    prior = roster.loc[roster["game_date"] < pd.Timestamp(slate_date)]
    latest = prior.sort_values("game_date").groupby("team_abbreviation", sort=False).tail(1)
    team_ids = {
        str(row.team_abbreviation).upper(): int(row.team_id) for row in latest.itertuples(index=False)
    }
    abbreviations = {name_key(label): abbr for label, abbr in _SHORT_NAME.items()}
    from src.paths import player_gamelogs

    names = pd.read_parquet(
        player_gamelogs(_season_of(slate_date), REPO),
        columns=["game_date", "team_abbreviation", "team_name"],
    )
    names["game_date"] = pd.to_datetime(names["game_date"])
    named = names.loc[names["game_date"] < pd.Timestamp(slate_date)].dropna(subset=["team_name"])
    named = named.sort_values("game_date").groupby("team_abbreviation", sort=False).tail(1)
    for row in named.itertuples(index=False):
        abbreviations[name_key(row.team_name)] = str(row.team_abbreviation).upper()
    return abbreviations, team_ids


def _full_game_prices(market: dict, abbreviations: dict[str, str], team_ids: dict[str, int]) -> dict:
    spread = _even_market(market.get("team_markets", {}).get("spread") or [])
    total = _even_market(market.get("team_markets", {}).get("total") or [])
    home = next(line for line in spread if line.get("side") == "home")
    away = next(line for line in spread if line.get("side") == "away")
    over = next(line for line in total if str(line.get("side")).lower() == "over")
    under = next(line for line in total if str(line.get("side")).lower() == "under")
    home_abbr = _abbr(home["team"], abbreviations, team_ids)
    away_abbr = _abbr(away.get("team") or "", abbreviations, team_ids)
    return {
        "home_abbr": home_abbr,
        "away_abbr": away_abbr,
        "home_team_id": int(team_ids[home_abbr]),
        "away_team_id": int(team_ids[away_abbr]),
        "spread_home": float(home["points"]),
        "total_line": float(over["points"]),
        "spread_home_american": float(home["american"]),
        "spread_away_american": float(away["american"]),
        "over_american": float(over["american"]),
        "under_american": float(under["american"]),
    }


def _even_market(markets: list) -> list:
    best = None
    for market in markets:
        if int(market.get("period", -1)) != 0:
            continue
        lines = market.get("lines") or []
        if len(lines) != 2:
            continue
        implied = [_raw_implied(line["american"]) for line in lines]
        gap = abs(implied[0] / sum(implied) - 0.5)
        if best is None or gap < best[0]:
            best = (gap, lines)
    if best is None:
        raise ValueError("no full-game two-way market")
    return best[1]


def _abbr(label: str, abbreviations: dict[str, str], team_ids: dict[str, int]) -> str:
    text = str(label).strip()
    if text.upper() in team_ids:
        return text.upper()
    key = name_key(text)
    found = abbreviations.get(key)
    if found is None and key.startswith("los angeles "):
        found = abbreviations.get("la " + key.removeprefix("los angeles "))
    if found is None:
        raise KeyError(f"no abbreviation for {label}")
    return found


def _raw_implied(american) -> float:
    number = float(american)
    if number < 0:
        return 1.0 / (1.0 + 100.0 / abs(number))
    return 1.0 / (1.0 + number / 100.0)


def _latest_payload(directory: Path, pattern: str, decision: datetime):
    best = None
    if not directory.is_dir():
        raise FileNotFoundError(f"no snapshot directory {directory}")
    from src.scrapers.snapshot_io import read_snapshot, snapshot_paths

    for path in snapshot_paths(directory, pattern):
        payload = read_snapshot(path)
        fetched = _utc(payload.get("fetched_at"), path.name)
        if fetched <= decision and (best is None or fetched > best[0]):
            best = (fetched, path, payload)
    if best is None:
        raise FileNotFoundError(f"no {pattern} at or before {decision.isoformat()} in {directory}")
    return best[1], best[2]


def _upcoming(start, decision: datetime) -> bool:
    return _utc(start) > decision


def _nba_date(start) -> str:
    stamp = pd.Timestamp(_utc(start))
    return str(stamp.tz_convert("America/New_York").date())


def _season_of(day: str) -> str:
    stamp = pd.Timestamp(day)
    start_year = stamp.year if stamp.month >= 8 else stamp.year - 1
    return f"{start_year}-{str(start_year + 1)[2:]}"


def _utc(value, label: str = "timestamp") -> datetime:
    if value is None:
        raise ValueError(f"{label} is missing")
    if isinstance(value, datetime):
        stamp = value
    else:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO / candidate


def _usage_stats() -> tuple[str, ...]:
    spec = importlib.util.spec_from_file_location(
        "usage_layer_config",
        LAYERS["l3"] / "src" / "config.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["usage_layer_config"] = module
    spec.loader.exec_module(module)
    return tuple(module.STATS)


def _possession_schedule():
    spec = importlib.util.spec_from_file_location(
        "pregame_possession_schedule",
        SIMULATOR / "pregame" / "simulate.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.possession_schedule


def _pregame_card():
    spec = importlib.util.spec_from_file_location("pregame_card", SIMULATOR / "pregame" / "card.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["pregame_card"] = module
    spec.loader.exec_module(module)
    return module


def _select_props():
    folder = SIMULATOR / "05_evaluation"
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("select_props", folder / "select_props.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["select_props"] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
