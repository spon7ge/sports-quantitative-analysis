"""In-game substitutions from built play-by-play stints.

Stage 1 keeps each team's drawn minutes as the target, puts exactly five
players on the floor, and changes that five at stoppages. Realized minutes
are the time those fives actually play.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from game_simulation_engine.data.loaders_helpers import built_season_file

SKIP_GAMES = frozenset(
    {
        "0022000485",
        "0022600302",
        "0022600330",
        "0022600432",
        "0022600445",
    }
)
ROTATION_SEASONS = (
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
)
HOME_IDS = [f"home_{i}_id" for i in range(1, 6)]
AWAY_IDS = [f"away_{i}_id" for i in range(1, 6)]
N_BUCKETS = 24
REGULATION_SECONDS = 48 * 60
PROFILE_GAMES = 15
CONTINUITY = 3.0
PROFILE_WEIGHT = 0.80
MIN_STINT_SECONDS = 90.0
MAX_SUBS = 3


def _game_id(values):
    return pd.Series(values).astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)


def usable_game_ids(player_game):
    """Games whose built lineups can be trusted for rotations."""
    frame = player_game.copy()
    frame["gameId"] = _game_id(frame["gameId"] if "gameId" in frame.columns else frame["game_id"])
    keep = pd.Series(True, index=frame.index)
    if "has_pbp" in frame.columns:
        keep &= frame["has_pbp"].fillna(False).astype(bool)
    if "lineup_suspect" in frame.columns:
        keep &= ~frame["lineup_suspect"].fillna(False).astype(bool)
    # One suspect player-row makes the whole game unusable. Keeping the
    # other rows would still leave that game in the id set.
    game_ok = keep.groupby(frame["gameId"]).all()
    ids = set(game_ok.loc[game_ok].index)
    return {game_id for game_id in ids if game_id not in SKIP_GAMES}


def reconcile_draw(drawn, total=240.0):
    """Force a minute draw to `total` without putting a zero-minute player on.

    MinutesDistribution already scales to 240. A custom sample_minutes hook
    may not. Players at 0 stay at 0; everyone else is scaled by the same
    factor. Five on the floor for 48 minutes then spends exactly `total`.
    """
    minutes = np.asarray(drawn, dtype=float).copy()
    if minutes.ndim != 1 or minutes.size < 5:
        raise ValueError("a minute draw needs at least five players")
    if not np.isfinite(minutes).all() or (minutes < 0).any():
        raise ValueError("drawn minutes must be finite and nonnegative")
    playing = minutes > 0
    if playing.sum() < 5:
        raise ValueError("substitutions need five players with minutes")
    current = float(minutes.sum())
    if np.isclose(current, total):
        return minutes, "already_240"
    if current <= 0:
        raise ValueError("drawn minutes sum to 0")
    minutes[playing] *= total / current
    return minutes, "rescaled"


def load_rotation_stints(seasons=ROTATION_SEASONS):
    """Built stints from 2020-21 onward, with dates, minus unusable games."""
    frames = []
    for season in seasons:
        stint_path = built_season_file(season, "stints.parquet")
        player_path = built_season_file(season, "player_game.parquet")
        if not stint_path.is_file() or not player_path.is_file():
            continue
        stints = pd.read_parquet(stint_path)
        players = pd.read_parquet(player_path)
        stints["gameId"] = _game_id(stints["gameId"])
        keep = usable_game_ids(players)
        stints = stints.loc[stints["gameId"].isin(keep)].copy()
        if stints.empty:
            continue
        dates = players.copy()
        dates["gameId"] = _game_id(dates["gameId"] if "gameId" in dates.columns else dates["game_id"])
        date_map = (
            dates.drop_duplicates("gameId").set_index("gameId")["game_date"]
            if "game_date" in dates.columns
            else None
        )
        if date_map is None:
            logs_path = built_season_file(season, "gamelogs.parquet")
            logs = pd.read_parquet(logs_path, columns=["game_id", "game_date"])
            logs["game_id"] = _game_id(logs["game_id"])
            date_map = logs.drop_duplicates("game_id").set_index("game_id")["game_date"]
        stints["game_date"] = pd.to_datetime(stints["gameId"].map(date_map))
        frames.append(stints)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _team_side_rows(stints, team_id=None, player_ids=None):
    """One row per stint for the requested team, with that team's five."""
    if stints is None or stints.empty:
        return pd.DataFrame()
    frame = stints.copy()
    frame["gameId"] = _game_id(frame["gameId"])
    if "game_date" in frame.columns:
        frame["game_date"] = pd.to_datetime(frame["game_date"])
    home = frame["home_team_id"] if "home_team_id" in frame.columns else None
    away = frame["away_team_id"] if "away_team_id" in frame.columns else None
    rows = []
    player_ids = None if player_ids is None else {int(pid) for pid in player_ids}
    for side, cols, team_col in (
        ("home", HOME_IDS, "home_team_id"),
        ("away", AWAY_IDS, "away_team_id"),
    ):
        if any(column not in frame.columns for column in cols):
            continue
        part = frame.copy()
        if team_id is not None and team_col in part.columns:
            part = part.loc[pd.to_numeric(part[team_col], errors="coerce").eq(int(team_id))]
        elif player_ids is not None:
            overlap = part[cols].apply(
                lambda row: len(player_ids.intersection(int(v) for v in row.tolist())) >= 3,
                axis=1,
            )
            part = part.loc[overlap]
        if part.empty:
            continue
        part = part.assign(
            side=side,
            five=part[cols].apply(lambda row: tuple(int(v) for v in row.tolist()), axis=1),
        )
        rows.append(part)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def team_on_floor_profile(stints, team_id=None, before=None, player_ids=None, n_games=PROFILE_GAMES):
    """Share of time each player is on the floor in each two-minute bucket.

    Only games before `before` are used. The last `n_games` of those games
    set the rotation pattern.
    """
    rows = _team_side_rows(stints, team_id=team_id, player_ids=player_ids)
    if rows.empty:
        return {"n_games": 0, "players": {}, "openers": []}
    if before is not None and "game_date" in rows.columns:
        rows = rows.loc[rows["game_date"] < pd.Timestamp(before)]
    if rows.empty:
        return {"n_games": 0, "players": {}, "openers": []}
    games = (
        rows.drop_duplicates("gameId")
        .sort_values(["game_date", "gameId"] if "game_date" in rows.columns else ["gameId"])
        ["gameId"]
        .tolist()
    )
    recent = set(games[-n_games:])
    rows = rows.loc[rows["gameId"].isin(recent)]
    bucket_seconds = REGULATION_SECONDS / N_BUCKETS
    on = {}
    seen = {}
    openers = []
    for game_id, game in rows.groupby("gameId", sort=False):
        ordered = game.sort_values(["start", "period"] if "period" in game.columns else ["start"])
        first = ordered.iloc[0]["five"]
        openers.append(first)
        for stint in ordered.itertuples(index=False):
            start = float(stint.start)
            seconds = float(stint.seconds)
            # Rotation patterns are regulation only. Overtime starts at 2880,
            # which sits past the last two-minute bucket and would otherwise
            # leave the clock stuck.
            if start >= REGULATION_SECONDS or seconds <= 0:
                continue
            end = min(start + seconds, float(REGULATION_SECONDS))
            five = stint.five
            t = start
            while t < end - 1e-9:
                bucket = min(N_BUCKETS - 1, int(t // bucket_seconds))
                stop = min(end, (bucket + 1) * bucket_seconds)
                if stop <= t:
                    break
                dur = stop - t
                seen[bucket] = seen.get(bucket, 0.0) + dur
                for player_id in five:
                    slot = on.setdefault(int(player_id), np.zeros(N_BUCKETS))
                    slot[bucket] += dur
                t = stop
    players = {}
    for player_id, seconds in on.items():
        denom = np.array([seen.get(bucket, 0.0) for bucket in range(N_BUCKETS)])
        rate = np.divide(seconds, denom, out=np.zeros(N_BUCKETS), where=denom > 0)
        players[player_id] = rate
    opener_counts = {}
    for five in openers:
        for player_id in five:
            opener_counts[int(player_id)] = opener_counts.get(int(player_id), 0) + 1
    ranked = sorted(opener_counts, key=lambda pid: (-opener_counts[pid], pid))
    return {"n_games": len(recent), "players": players, "openers": ranked}


def opening_five(player_ids, starters, minutes, profile=None):
    """Five who start: listed starters first, then the recent openers, then minutes."""
    ids = list(player_ids)
    minutes = np.asarray(minutes, dtype=float)
    starters = np.asarray(starters, dtype=bool)
    eligible = [i for i, value in enumerate(minutes) if value > 0]
    if len(eligible) < 5:
        raise ValueError("substitutions need five players with minutes")
    ranked = []
    for i in eligible:
        opener_rank = 99
        if profile and profile.get("openers"):
            try:
                opener_rank = profile["openers"].index(int(ids[i]))
            except ValueError:
                opener_rank = 99
        ranked.append((not bool(starters[i]), opener_rank, -minutes[i], i))
    ranked.sort()
    return [item[-1] for item in ranked[:5]]


def bucket_index(elapsed_seconds):
    elapsed = min(max(float(elapsed_seconds), 0.0), REGULATION_SECONDS - 1e-6)
    return min(N_BUCKETS - 1, int(elapsed // (REGULATION_SECONDS / N_BUCKETS)))


class FloorState:
    """One team's five, realized minutes, and stoppage substitutions."""

    def __init__(self, player_ids, starters, target, profile=None):
        self.ids = list(player_ids)
        self.starters = np.asarray(starters, dtype=bool)
        self.target = np.asarray(target, dtype=float)
        self.profile = profile or {"n_games": 0, "players": {}, "openers": []}
        self.realized = np.zeros(len(self.ids), dtype=float)
        self.pair_minutes = {}
        self.on_floor = opening_five(self.ids, self.starters, self.target, self.profile)
        self.stint_seconds = 0.0
        self.ok = True

    def five_ids(self):
        return [self.ids[i] for i in self.on_floor]

    def credit(self, seconds):
        if seconds <= 0:
            return
        minutes = float(seconds) / 60.0
        self.stint_seconds += float(seconds)
        for index in self.on_floor:
            self.realized[index] += minutes
        floor_ids = [int(self.ids[index]) for index in self.on_floor]
        for left in range(len(floor_ids)):
            for right in range(left + 1, len(floor_ids)):
                key = tuple(sorted((floor_ids[left], floor_ids[right])))
                self.pair_minutes[key] = self.pair_minutes.get(key, 0.0) + minutes
        if len(self.on_floor) != 5 or len(set(self.on_floor)) != 5:
            self.ok = False

    def maybe_substitute(self, elapsed, remaining_seconds, force=False):
        """Change the five at a stoppage so remaining time tracks the draw.

        The current five stay on for a minimum stint. After that, players
        still owed minutes and players who usually play at this clock come
        in, but at most three seats change so teammate pairs are not
        rewritten after every possession.
        """
        if remaining_seconds <= 0 and not force:
            return False
        played = float(self.realized.sum())
        # Tip-off already has the opening five. A forced check before any
        # floor time would replace listed starters with the raw minute rank.
        if force and played <= 1e-9:
            return False
        if not force and self.stint_seconds < MIN_STINT_SECONDS:
            return False
        owed = self.target - self.realized
        bucket = bucket_index(elapsed)
        on_floor = list(self.on_floor)
        scores = []
        for index, player_id in enumerate(self.ids):
            if self.target[index] <= 0:
                scores.append(-1e9)
                continue
            profile = self.profile.get("players", {}).get(int(player_id))
            pattern = 0.2 if profile is None else float(profile[bucket])
            scores.append(float(owed[index]) + PROFILE_WEIGHT * pattern)
        playing = [i for i in range(len(self.ids)) if self.target[i] > 0]
        if len(playing) < 5:
            self.ok = False
            return False
        bench = [i for i in playing if i not in on_floor]
        # Sit the on-floor players who are least owed, and bring in the bench
        # players who are most owed. Changing a wave together keeps high-minute
        # teammates on the floor at the same time.
        sit_order = sorted(on_floor, key=lambda i: (scores[i], i))
        enter_order = sorted(bench, key=lambda i: (-scores[i], i))
        limit = 5 if force else MAX_SUBS
        swaps = 0
        for out_i, in_i in zip(sit_order, enter_order):
            if swaps >= limit:
                break
            gap = scores[in_i] - scores[out_i]
            need = 0.0 if force else CONTINUITY
            if gap <= need:
                break
            swaps += 1
        if swaps == 0:
            return False
        leaving = set(sit_order[:swaps])
        entering = enter_order[:swaps]
        chosen = [i for i in on_floor if i not in leaving] + entering
        if len(chosen) != 5 or len(set(chosen)) != 5:
            self.ok = False
            return False
        self.on_floor = chosen
        self.stint_seconds = 0.0
        return True

    def close_to_target(self, total_seconds):
        """Nudge realized minutes so the team total matches five on the floor."""
        expected = 5.0 * float(total_seconds) / 60.0
        gap = expected - float(self.realized.sum())
        if abs(gap) <= 1e-9:
            return
        # Rounding leftover goes to the players still furthest from the draw.
        order = np.argsort(-(self.target - self.realized))
        step = 1.0 if gap > 0 else -1.0
        leftover = abs(gap)
        for index in order:
            if leftover <= 1e-9:
                break
            if self.target[index] <= 0:
                continue
            take = min(leftover, 0.25)
            self.realized[index] += step * take
            leftover -= take
