"""Compare simulated plays with box scores replayed from play-by-play.

The replay is a test sample. It is not a rate, a prior, or a feature, and
nothing here is shrunk or passed back into the possession model. A game
whose shots, free throws, assists, or points miss the official box is
flagged and left out. Heaves are absent from the replay, so the official
field-goal attempts may be higher by a few.

The same three summaries are computed on the kept games and on the plays:

* mean correlation of teammates' points, across pairs who both vary
* mean correlation of one player's FGA with his FTA and his AST
* sample variance of team true shooting across team-games

True shooting is points divided by ``2 * (FGA + 0.44 * FTA)``. The 0.44
is the free-throw weight in that rate. A team-game with nothing in the
denominator is left out. Pairs and players with no variation are left
out, because a correlation is not defined for them. Each eligible pair
counts once, whether they shared two games or eighty.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from game_boxscore.types import BoxScoreSet
from game_events.links import event_links
from pbp_guard import HEAVE_ALLOWANCE
from possession_table import possession_table

# Free-throw weight in true shooting. A trip to the line is not a full
# field-goal possession, and this is the weight the rate uses.
_TS_FTA_WEIGHT = 0.44
_ZONE_POINTS = {"rim": 2, "mid": 2, "corner3": 3, "atb3": 3}
_BOX_COLUMNS = (
    "game_id",
    "team_id",
    "player_id",
    "fga",
    "fgm",
    "two_pm",
    "three_pm",
    "fta",
    "ftm",
    "pts",
    "ast",
)
_JOINT_COLUMNS = ("game_id", "team_id", "player_id", "fga", "fta", "ast", "pts")
_EXACT_STATS = ("fgm", "fta", "ftm", "ast")
_FLAG_COLUMNS = ("game_id", "stat", "pbp", "official", "reason")
_PLAY_STATS = ("FGA", "FGM", "FTA", "FTM", "PTS", "AST")


@dataclass(frozen=True)
class JointStructure:
    """The three joints, with the number of pairs or team-games behind each."""

    teammate_pts_correlation: float
    n_teammate_pairs: int
    fga_fta_correlation: float
    n_fga_fta: int
    fga_ast_correlation: float
    n_fga_ast: int
    fta_ast_correlation: float
    n_fta_ast: int
    team_ts_mean: float
    team_ts_variance: float
    n_team_games: int


def replay_box_scores(
    pbp: pd.DataFrame,
    starters: pd.DataFrame | None = None,
    logs: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay each game into a player box of shots, free throws, points, and assists.

    ``logs`` are the official player lines. When they are supplied, a game
    that does not add up is returned only in the flag frame. Without them
    every parsed game is kept, and the flag frame is empty.
    """

    possessions = possession_table(pbp, starters)
    links = event_links(pbp, starters)
    boxes = _player_lines(possessions, links)
    if logs is None:
        return boxes, _flags()
    return _drop_mismatches(boxes, logs)


def joint_structure(boxes: pd.DataFrame, *, min_games: int = 2) -> JointStructure:
    """Summarize teammate points, shot joints, and team true shooting.

    ``min_games`` is the smallest number of shared games that defines a
    correlation. Two is the smallest sample a correlation can use.
    """

    if min_games < 2:
        raise ValueError("a correlation needs at least two games")
    frame = _joint_frame(boxes)
    points, n_points = _pair_correlation(frame, "pts", min_games)
    fga_fta, n_fga_fta = _player_correlation(frame, "fga", "fta", min_games)
    fga_ast, n_fga_ast = _player_correlation(frame, "fga", "ast", min_games)
    fta_ast, n_fta_ast = _player_correlation(frame, "fta", "ast", min_games)
    ts_mean, ts_variance, n_team_games = _team_shooting(frame)
    return JointStructure(
        teammate_pts_correlation=points,
        n_teammate_pairs=n_points,
        fga_fta_correlation=fga_fta,
        n_fga_fta=n_fga_fta,
        fga_ast_correlation=fga_ast,
        n_fga_ast=n_fga_ast,
        fta_ast_correlation=fta_ast,
        n_fta_ast=n_fta_ast,
        team_ts_mean=ts_mean,
        team_ts_variance=ts_variance,
        n_team_games=n_team_games,
    )


def plays_as_box_scores(box: BoxScoreSet) -> pd.DataFrame:
    """One row per player per simulated play, in the replayed box columns.

    Row ``k`` of both teams is the same play, so teammates share a game id
    and opponents do not share a team id.
    """

    if not isinstance(box, BoxScoreSet):
        raise ValueError("simulated plays must be a BoxScoreSet")
    if box.n_sims < 1:
        raise ValueError("simulated plays are empty")
    if not isinstance(box.environment, pd.DataFrame) or len(box.environment) != box.n_sims:
        raise ValueError("simulated plays need one environment row per play")
    if not box.environment.index.is_unique:
        raise ValueError("each simulated play needs its own row")

    game_ids = [str(value) for value in box.environment.index]
    frames = []
    for team_id, team in box.teams.items():
        n_players = len(team.player_ids)
        if n_players < 1:
            raise ValueError(f"{team_id} plays have no players")
        counts = {}
        for stat in _PLAY_STATS:
            if stat not in team.stats:
                raise ValueError(f"{team_id} plays need {stat}")
            values = np.asarray(team.stats[stat])
            if values.shape != (box.n_sims, n_players):
                raise ValueError(f"{team_id} {stat} must have one column per player")
            counts[stat.lower()] = _whole(values.reshape(-1), f"{team_id} {stat}")
        frames.append(
            pd.DataFrame(
                {
                    "game_id": np.repeat(game_ids, n_players),
                    "team_id": team_id,
                    "player_id": np.tile(
                        np.asarray(team.player_ids, dtype=object), box.n_sims
                    ),
                    "fga": counts["fga"],
                    "fta": counts["fta"],
                    "ast": counts["ast"],
                    "pts": counts["pts"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def compare_joint_structure(
    observed: JointStructure, simulated: JointStructure
) -> pd.DataFrame:
    """Simulated joint minus the replayed joint, one row per summary.

    A positive difference means the plays move together, or spread out,
    more than the replayed games. ``observed_n`` and ``simulated_n`` are
    the pairs, players, or team-games behind that summary.
    """

    if not isinstance(observed, JointStructure) or not isinstance(simulated, JointStructure):
        raise ValueError("compare two joint structures")

    rows = []
    for metric, count in (
        ("teammate_pts_correlation", "n_teammate_pairs"),
        ("fga_fta_correlation", "n_fga_fta"),
        ("fga_ast_correlation", "n_fga_ast"),
        ("fta_ast_correlation", "n_fta_ast"),
        ("team_ts_mean", "n_team_games"),
        ("team_ts_variance", "n_team_games"),
    ):
        left = getattr(observed, metric)
        right = getattr(simulated, metric)
        rows.append(
            {
                "metric": metric,
                "observed": left,
                "simulated": right,
                "difference": right - left,
                "observed_n": getattr(observed, count),
                "simulated_n": getattr(simulated, count),
            }
        )
    return pd.DataFrame(rows)


class _Line:
    __slots__ = ("fga", "fgm", "two_pm", "three_pm", "fta", "ftm", "pts", "ast")

    def __init__(self) -> None:
        self.fga = self.fgm = self.two_pm = self.three_pm = 0
        self.fta = self.ftm = self.pts = self.ast = 0


def _player_lines(possessions: pd.DataFrame, links) -> pd.DataFrame:
    lines: dict[tuple, _Line] = {}

    def touch(game_id, team_id, player_id) -> _Line:
        key = (_game_id(game_id), _team_id(team_id, game_id), int(player_id))
        if key not in lines:
            lines[key] = _Line()
        return lines[key]

    if not possessions.empty:
        for row in possessions.itertuples(index=False):
            game_id = row.game_id
            offense = _team_id(row.offense_team_id, game_id)
            defense = _team_id(row.defense_team_id, game_id)
            for index in range(1, 6):
                touch(game_id, offense, getattr(row, f"off_{index}"))
                touch(game_id, defense, getattr(row, f"def_{index}"))
            _add_shots(touch, game_id, offense, row)
            _add_free_throws(touch, game_id, offense, row)

    shots = links.shots
    if shots is not None and not shots.empty:
        made = shots["made"].astype(bool) & shots["assisted"].astype(bool)
        for row in shots.loc[made].itertuples(index=False):
            if pd.isna(row.passer_id):
                continue
            passer = int(row.passer_id)
            if passer == int(row.shooter_id):
                raise ValueError(f"{row.game_id} credits an assist to the shooter")
            touch(row.game_id, row.offense_team_id, passer).ast += 1

    records = [
        {
            "game_id": game_id,
            "team_id": team_id,
            "player_id": player_id,
            "fga": counts.fga,
            "fgm": counts.fgm,
            "two_pm": counts.two_pm,
            "three_pm": counts.three_pm,
            "fta": counts.fta,
            "ftm": counts.ftm,
            "pts": counts.pts,
            "ast": counts.ast,
        }
        for (game_id, team_id, player_id), counts in lines.items()
    ]
    frame = pd.DataFrame.from_records(records, columns=list(_BOX_COLUMNS))
    if frame.empty:
        return frame
    frame = frame.sort_values(
        ["game_id", "team_id", "player_id"], kind="mergesort"
    ).reset_index(drop=True)
    if (
        (frame["fgm"] != frame["two_pm"] + frame["three_pm"]).any()
        or (frame["pts"] != 2 * frame["two_pm"] + 3 * frame["three_pm"] + frame["ftm"]).any()
        or (frame["fgm"] > frame["fga"]).any()
        or (frame["ftm"] > frame["fta"]).any()
    ):
        raise RuntimeError("replayed box score does not add up")
    _reject_split_roster(frame)
    return frame


def _add_shots(touch, game_id, offense, row) -> None:
    players = tuple(row.shot_player_ids)
    zones = tuple(row.shot_zones)
    made = tuple(row.shot_made)
    if not (len(players) == len(zones) == len(made)):
        raise ValueError(f"{game_id} shot lists disagree")
    for player, zone, hit in zip(players, zones, made, strict=True):
        try:
            points = _ZONE_POINTS[zone]
        except KeyError as exc:
            raise ValueError(f"{game_id} has an unknown shot zone {zone}") from exc
        counts = touch(game_id, offense, player)
        counts.fga += 1
        if hit:
            counts.fgm += 1
            if points == 2:
                counts.two_pm += 1
            else:
                counts.three_pm += 1
            counts.pts += points


def _add_free_throws(touch, game_id, offense, row) -> None:
    players = tuple(row.ft_player_ids)
    attempts = tuple(row.ft_fta)
    makes = tuple(row.ft_ftm)
    if not (len(players) == len(attempts) == len(makes)):
        raise ValueError(f"{game_id} free-throw lists disagree")
    for player, taken, hit in zip(players, attempts, makes, strict=True):
        if player is None or pd.isna(player):
            raise ValueError(f"{game_id} free throws have no shooter")
        taken = int(taken)
        hit = int(hit)
        if taken < 0 or hit < 0 or hit > taken:
            raise ValueError(f"{game_id} free throws are not a count of makes")
        counts = touch(game_id, offense, player)
        counts.fta += taken
        counts.ftm += hit
        counts.pts += hit


def _drop_mismatches(
    boxes: pd.DataFrame, logs: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(logs, pd.DataFrame):
        raise ValueError("logs must be a DataFrame")
    stats = list(_EXACT_STATS)
    if "pts" in logs.columns:
        stats.append("pts")
    required = ["game_id", "fga", *stats]
    missing = [column for column in required if column not in logs.columns]
    if missing:
        raise ValueError(f"logs need {missing} to check the replay")

    official = logs.copy()
    official["game_id"] = official["game_id"].map(_game_id)
    for stat in ("fga", *stats):
        official[stat] = pd.to_numeric(official[stat], errors="coerce")
    if official[["fga", *stats]].isna().any().any():
        raise ValueError("logs have a missing total")
    official = official.groupby("game_id", sort=False)[["fga", *stats]].sum()

    if boxes.empty:
        flagged = [
            _flag(game_id, "", None, None, "missing_box") for game_id in official.index
        ]
        return boxes.copy(), _flags(flagged)

    replayed = boxes.copy()
    replayed["game_id"] = replayed["game_id"].map(_game_id)
    totals = replayed.groupby("game_id", sort=False)[["fga", *stats]].sum()
    flags = []
    kept = []
    for game_id, row in totals.iterrows():
        if game_id not in official.index:
            flags.append(_flag(game_id, "", None, None, "missing_box"))
            continue
        box = official.loc[game_id]
        failed = False
        for stat in ("fga", *stats):
            pbp_value = int(round(float(row[stat])))
            box_value = int(round(float(box[stat])))
            if _misses(stat, pbp_value, box_value):
                failed = True
                flags.append(_flag(game_id, stat, pbp_value, box_value, "mismatch"))
        if not failed:
            kept.append(game_id)

    keys = boxes["game_id"].map(_game_id)
    return boxes.loc[keys.isin(kept)].reset_index(drop=True), _flags(flags)


def _misses(stat: str, pbp_value: int, box_value: int) -> bool:
    if stat == "fga":
        gap = box_value - pbp_value
        return gap < 0 or gap > HEAVE_ALLOWANCE
    return pbp_value != box_value


def _joint_frame(boxes: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(boxes, pd.DataFrame):
        raise ValueError("box scores must be a DataFrame")
    missing = [column for column in _JOINT_COLUMNS if column not in boxes.columns]
    if missing:
        raise ValueError(f"box scores need {missing}")
    if boxes.empty:
        raise ValueError("box scores have no player games")

    frame = boxes.loc[:, list(_JOINT_COLUMNS)].copy()
    if frame[["game_id", "team_id", "player_id"]].isna().any().any():
        raise ValueError("a box score row is missing its game, team, or player")
    for stat in ("fga", "fta", "ast", "pts"):
        frame[stat] = _whole(frame[stat], stat)
    keys = ["game_id", "team_id", "player_id"]
    if frame.duplicated(keys).any():
        raise ValueError("a player is listed twice in one team-game")
    _reject_split_roster(frame)
    return frame


def _reject_split_roster(frame: pd.DataFrame) -> None:
    teams = frame.groupby(["game_id", "player_id"], sort=False)["team_id"].nunique()
    if bool((teams > 1).any()):
        raise ValueError("a player appears on both teams in one game")


def _pair_correlation(
    frame: pd.DataFrame, column: str, min_games: int
) -> tuple[float, int]:
    found = []
    for _team, team in frame.groupby("team_id", sort=False):
        wide = team.pivot(index="game_id", columns="player_id", values=column)
        for left, right in combinations(list(wide.columns), 2):
            both = wide[[left, right]].dropna()
            if len(both) < min_games:
                continue
            rho = _pearson(
                both[left].to_numpy(dtype=float), both[right].to_numpy(dtype=float)
            )
            if rho is not None:
                found.append(rho)
    return _mean(found)


def _player_correlation(
    frame: pd.DataFrame, left: str, right: str, min_games: int
) -> tuple[float, int]:
    found = []
    for _player, part in frame.groupby("player_id", sort=False):
        if len(part) < min_games:
            continue
        rho = _pearson(
            part[left].to_numpy(dtype=float), part[right].to_numpy(dtype=float)
        )
        if rho is not None:
            found.append(rho)
    return _mean(found)


def _team_shooting(frame: pd.DataFrame) -> tuple[float, float, int]:
    grouped = frame.groupby(["game_id", "team_id"], sort=False)[["pts", "fga", "fta"]].sum()
    points = grouped["pts"].to_numpy(dtype=float)
    denom = 2.0 * (
        grouped["fga"].to_numpy(dtype=float)
        + _TS_FTA_WEIGHT * grouped["fta"].to_numpy(dtype=float)
    )
    usable = denom > 0.0
    rates = points[usable] / denom[usable]
    n = int(rates.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(rates[0]), float("nan"), 1
    return float(rates.mean()), float(np.var(rates, ddof=1)), n


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2 or right.size != left.size:
        return None
    if float(np.std(left, ddof=1)) == 0.0 or float(np.std(right, ddof=1)) == 0.0:
        return None
    rho = float(np.corrcoef(left, right)[0, 1])
    if not np.isfinite(rho):
        return None
    return rho


def _mean(values: list[float]) -> tuple[float, int]:
    if not values:
        return float("nan"), 0
    return float(np.mean(values)), len(values)


def _whole(values, name: str) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if np.any(~np.isfinite(arr)) or np.any(arr < 0) or np.any(np.abs(arr - np.rint(arr)) > 1e-8):
        raise ValueError(f"{name} must be nonnegative whole numbers")
    return np.rint(arr).astype(np.int64)


def _team_id(value, game_id) -> int:
    if value is None or pd.isna(value):
        raise ValueError(f"{game_id} has a possession without a team")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{game_id} has a possession without a team") from exc


def _game_id(value) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError("game_id is missing")
    try:
        if pd.isna(value):
            raise ValueError("game_id is missing")
    except TypeError:
        pass
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
    else:
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
    if text.isdigit():
        return text.zfill(10)
    if not text:
        raise ValueError("game_id is missing")
    return text


def _flags(rows: list[dict] | None = None) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(_FLAG_COLUMNS))
    return pd.DataFrame(rows, columns=list(_FLAG_COLUMNS))


def _flag(game_id, stat, pbp, official, reason: str) -> dict:
    return {
        "game_id": game_id,
        "stat": stat,
        "pbp": pbp,
        "official": official,
        "reason": reason,
    }
