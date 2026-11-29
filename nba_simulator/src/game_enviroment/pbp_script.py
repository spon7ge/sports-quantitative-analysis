"""Pace and overtime targets counted from the play-by-play.

The player logs store a box estimate, FGA + 0.44·FTA − OREB + TOV. That
estimate is not a trip down the floor. Possession rows are. A lead changes
the length of a trip, and the leader's trips are not the trailer's, so the
draw keeps those lengths apart. Overtime is the chance the regulation margin
reaches zero. The chance is counted from the margin with six and two minutes
left and from the final score. The penalty is on this feed too: the box
score has no clock. A quarter allows four team fouls, and the trip after
the fourth is in the bonus because the next foul is the fifth. Technical
fouls do not count. The last two minutes, where the second team foul draws
free throws, are left on the same four-foul count.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from game_enviroment.games import season_of
from possession_table import REQUIRED_COLUMNS, _game_id, possession_table

BOX_FTA_WEIGHT = 0.44
PACE_EDGES = (0.0, 1.0, 4.0, 8.0, 13.0, 21.0, 1.0e9)
# A thin bucket borrows duration from the tied trips in that half.
# The penalty borrows its trip length and its points from trips that were
# not in the bonus. The foul rate borrows one foul every five trips, which
# is about five team fouls in a quarter of twenty-five trips.
PACE_PRIOR = 200.0
FOUL_PRIOR_TRIPS = 200.0
FOUL_PRIOR_RATE = 0.20
# Four team fouls are allowed in a quarter. The fifth is a bonus foul, so a
# trip is in the penalty once four have already been committed. The last two
# minutes are not given their own limit of one team foul.
BONUS_THRESHOLD = 4
OT_PRIOR = 40.0
OT_MIN_GAMES = 20
PACE_MIN_TIED = 20
# Same screen build_game_table uses. A parsed game outside it is not a pace.
POSS_PACE_MIN = 70.0
POSS_PACE_MAX = 130.0
# Six minutes left is halfway through the second half. Two minutes left is
# ten of those twelve minutes.
LATE_CLOCKS = (("margin_6", 360.0), ("margin_2", 120.0))
_CLOCK = re.compile(r"PT(?:(\d+(?:\.\d+)?)M)?(\d+(?:\.\d+)?)S$", re.IGNORECASE)
_COUNT_COLUMNS = ("game_id", "team_id", "poss")
_EXPOSURE_COLUMNS = ("game_id", "half", "offense_margin", "seconds")
_PATH_COLUMNS = (
    "game_id",
    "margin_6",
    "margin_2",
    "reg_margin",
    "final_margin",
    "went_ot",
)


def box_possession_estimate(fga, fta, oreb, tov):
    """Box estimate the play-by-play count replaces."""

    return (
        np.asarray(fga, dtype=float)
        + BOX_FTA_WEIGHT * np.asarray(fta, dtype=float)
        - np.asarray(oreb, dtype=float)
        + np.asarray(tov, dtype=float)
    )


def margin_bucket(margin, edges):
    """Absolute-margin bucket. Zero is tied; larger indexes are bigger leads."""

    bounds = np.asarray(edges, dtype=float)
    index = np.searchsorted(
        bounds, np.abs(np.asarray(margin, dtype=float)), side="right"
    ) - 1
    return np.clip(index, 0, len(bounds) - 2)


def late_checkpoints(h1_margin, regulation_margin):
    """Margin at 6:00 and 2:00, on a straight line through the second half.

    Six minutes left is 18 minutes into the 24-minute half. Two minutes
    left is 22 minutes in. Those clocks are not fractions of the fourth.
    """

    opening = np.asarray(h1_margin, dtype=float)
    change = np.asarray(regulation_margin, dtype=float) - opening
    return opening + (18.0 / 24.0) * change, opening + (22.0 / 24.0) * change


def team_foul_rows(pbp):
    """Team fouls that count toward the penalty.

    Offensive fouls and technicals do not. The period clock is required.
    A box score can total the fouls and still not say whether the fourth
    one arrived with nine minutes left or with one.
    """

    frame = _require_pbp(pbp, extra=("teamId", "actionType", "subType", "clock"))
    action = frame["actionType"].astype(str).str.strip().str.lower()
    sub = frame["subType"].astype(str).str.strip().str.lower()
    ignored = (
        sub.str.contains("offensive", regex=False)
        | sub.eq("charge")
        | sub.str.contains("technical", regex=False)
    )
    kept = frame.loc[action.eq("foul") & ~ignored, ["period", "clock", "teamId"]].copy()
    if kept.empty:
        return pd.DataFrame(columns=["period", "seconds_remaining", "team_id"])
    kept["period"] = pd.to_numeric(kept["period"], errors="coerce")
    kept["team_id"] = pd.to_numeric(kept["teamId"], errors="coerce")
    kept["seconds_remaining"] = kept["clock"].map(_clock_seconds)
    kept = kept.dropna(subset=["period", "team_id", "seconds_remaining"])
    return kept[["period", "seconds_remaining", "team_id"]].reset_index(drop=True)


def penalty_flags(trips, fouls, threshold=BONUS_THRESHOLD):
    """Whether the defense is already in the penalty when the trip starts.

    ``during`` is the number of team fouls the defense commits on that trip.
    Four are allowed in the period. The trip after the fourth starts in the
    penalty, because the next foul is the fifth. A new period starts the
    count over. Returns integer arrays aligned with ``trips``.
    """

    needed = ("period", "seconds_remaining", "defense_team_id")
    missing = [name for name in needed if name not in trips.columns]
    if missing:
        raise ValueError(f"trips are missing {missing}")
    if threshold <= 0:
        raise ValueError("penalty threshold must be positive")
    count = len(trips)
    in_bonus = np.zeros(count, dtype=int)
    during = np.zeros(count, dtype=int)
    if count == 0 or fouls is None or len(fouls) == 0:
        return in_bonus, during
    foul_needed = ("period", "seconds_remaining", "team_id")
    foul_missing = [name for name in foul_needed if name not in fouls.columns]
    if foul_missing:
        raise ValueError(f"team fouls are missing {foul_missing}")

    period = pd.to_numeric(trips["period"], errors="coerce").to_numpy(float)
    clock = pd.to_numeric(trips["seconds_remaining"], errors="coerce").to_numpy(float)
    defense = pd.to_numeric(trips["defense_team_id"], errors="coerce").to_numpy(float)
    foul_period = pd.to_numeric(fouls["period"], errors="coerce").to_numpy(float)
    foul_clock = pd.to_numeric(fouls["seconds_remaining"], errors="coerce").to_numpy(float)
    foul_team = pd.to_numeric(fouls["team_id"], errors="coerce").to_numpy(float)
    if not np.isfinite(np.r_[period, clock, defense, foul_period, foul_clock, foul_team]).all():
        raise ValueError("penalty clocks and teams must be finite")

    end = np.zeros(count, dtype=float)
    for index in range(count - 1):
        if period[index] == period[index + 1]:
            end[index] = clock[index + 1]
    same = (foul_period[None, :] == period[:, None]) & (foul_team[None, :] == defense[:, None])
    before = same & (foul_clock[None, :] > clock[:, None])
    inside = (
        same
        & (foul_clock[None, :] <= clock[:, None])
        & (foul_clock[None, :] > end[:, None])
    )
    in_bonus = (before.sum(axis=1) >= threshold).astype(int)
    during = inside.sum(axis=1).astype(int)
    return in_bonus, during


def script_tables(pbp, starters=None):
    """Possession counts, trip lengths, and late margins for one feed."""

    frame = _require_pbp(pbp)
    counts, exposure, failed = [], [], []
    grouped = list(frame.groupby("gameId", sort=False))
    for index, (game_id, game) in enumerate(grouped, start=1):
        if index % 500 == 0:
            print(f"  possessions {index:,}/{len(grouped):,}")
        label = _game_id(game_id)
        try:
            table = possession_table(game, starters)
            if table.empty:
                failed.append({"game_id": label, "error": "no possessions"})
                continue
            # penalty_flags raises after a successful parse when a trip
            # clock is non-finite and the game has a team foul. The foul
            # feed raises when subType, clock, teamId, or actionType is
            # missing. Commit the game only after both succeed, so a count
            # is not kept without its trip lengths.
            counted = _count_game(table)
            exposed = _exposure_game(table, game)
        except (ValueError, KeyError, TypeError) as exc:
            failed.append({"game_id": label, "error": str(exc)})
            continue
        counts.append(counted)
        exposure.append(exposed)

    if not counts:
        raise ValueError("No games produced possession counts")
    if failed:
        print(f"  WARNING: skipped {len(failed)} play-by-play games with no possession count")

    return {
        "counts": pd.concat(counts, ignore_index=True),
        "exposure": pd.concat(exposure, ignore_index=True),
        "paths": late_margin_paths(frame),
        "failed": failed,
    }


def apply_possession_counts(games, counts):
    """Replace team possessions where the play-by-play count is a real pace.

    A game with one team missing, or a per-48 rate outside the usual screen,
    keeps the logged box estimate.
    """

    required = {
        "game_id", "home_id", "away_id", "home_poss", "away_poss", "nominal_min",
    }
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games are missing {sorted(missing)}")
    if (pd.to_numeric(games["nominal_min"], errors="coerce") <= 0).any():
        raise ValueError("nominal_min must be positive")
    counted = _checked_counts(counts)

    out = games.copy()
    out["_gid"] = out["game_id"].map(_game_id)
    for side in ("home_id", "away_id"):
        out[side] = pd.to_numeric(out[side], errors="coerce")
    if out[["home_id", "away_id"]].isna().any().any():
        raise ValueError("home_id and away_id must be numeric")
    for side in ("home_id", "away_id"):
        out[side] = out[side].astype("int64")
    home = counted.rename(columns={"team_id": "home_id", "poss": "_home_poss"})
    away = counted.rename(columns={"team_id": "away_id", "poss": "_away_poss"})
    out = out.merge(
        home,
        left_on=["_gid", "home_id"],
        right_on=["game_id", "home_id"],
        how="left",
        suffixes=("", "_home"),
    )
    out = out.merge(
        away,
        left_on=["_gid", "away_id"],
        right_on=["game_id", "away_id"],
        how="left",
        suffixes=("", "_away"),
    )
    out = out.drop(columns=[c for c in out.columns if c.startswith("game_id_")])

    both = out["_home_poss"].gt(0) & out["_away_poss"].gt(0)
    pace = (out["_home_poss"] + out["_away_poss"]) / 2.0
    pace = pace * 48.0 / pd.to_numeric(out["nominal_min"], errors="coerce")
    keep = both & pace.between(POSS_PACE_MIN, POSS_PACE_MAX)
    out["poss_source"] = np.where(keep, "pbp", "box")
    out.loc[keep, "home_poss"] = out.loc[keep, "_home_poss"]
    out.loc[keep, "away_poss"] = out.loc[keep, "_away_poss"]
    out.loc[keep, "poss"] = (
        out.loc[keep, "home_poss"] + out.loc[keep, "away_poss"]
    ) / 2.0
    if "poss48" in out.columns or keep.any():
        nominal = pd.to_numeric(out["nominal_min"], errors="coerce")
        out.loc[keep, "poss48"] = out.loc[keep, "poss"] * 48.0 / nominal.loc[keep]

    print(
        f"  pace target: {int(keep.sum()):,} games from play-by-play, "
        f"{int((~keep).sum()):,} kept the box estimate"
    )
    return out.drop(columns=["_gid", "_home_poss", "_away_poss"]).reset_index(drop=True)


def fit_pace_state(exposure, game_ids=None):
    """Multipliers by half and absolute margin, plus who holds the ball.

    The tied first-half rate and the tied second-half rate average to 1, so a
    tied game keeps the pregame pace. A lead bucket is slower when the
    leader's extra seconds outweigh the trailer's shorter trips.
    """

    frame = _filter_games(_exposure_frame(exposure), game_ids)
    edges = list(PACE_EDGES)
    buckets = margin_bucket(frame["offense_margin"], edges)
    n_buckets = len(edges) - 1
    seconds = np.zeros((2, n_buckets))
    counts = np.zeros((2, n_buckets))
    lead_n = np.zeros((2, n_buckets))
    trail_n = np.zeros((2, n_buckets))
    lead_sum = np.zeros((2, n_buckets))
    trail_sum = np.zeros((2, n_buckets))

    for half in (1, 2):
        part = frame["half"].eq(half).to_numpy()
        duration = frame.loc[part, "seconds"].to_numpy(float)
        bucket = np.asarray(buckets)[part]
        sign = np.sign(frame.loc[part, "offense_margin"].to_numpy(float))
        row = half - 1
        for index in range(n_buckets):
            chosen = bucket == index
            counts[row, index] = int(chosen.sum())
            if chosen.any():
                seconds[row, index] = float(duration[chosen].mean())
        for index in range(1, n_buckets):
            lead = (bucket == index) & (sign > 0)
            trail = (bucket == index) & (sign < 0)
            lead_n[row, index] = int(lead.sum())
            trail_n[row, index] = int(trail.sum())
            if lead.any():
                lead_sum[row, index] = float(duration[lead].sum())
            if trail.any():
                trail_sum[row, index] = float(duration[trail].sum())

    for half in (1, 2):
        tied_n = counts[half - 1, 0]
        tied = seconds[half - 1, 0]
        if tied_n < PACE_MIN_TIED or not np.isfinite(tied) or tied <= 0:
            raise ValueError(
                f"Need at least {PACE_MIN_TIED} tied possessions in half {half}"
            )
        for index in range(n_buckets):
            observed = counts[half - 1, index]
            mean = seconds[half - 1, index] if observed else tied
            seconds[half - 1, index] = (
                observed * mean + PACE_PRIOR * tied
            ) / (observed + PACE_PRIOR)

    rate = 60.0 / seconds
    neutral = 0.5 * (rate[0, 0] + rate[1, 0])
    if not np.isfinite(neutral) or neutral <= 0:
        raise ValueError("Tied pace is not a positive rate")
    lead_seconds = []
    trail_seconds = []
    for half in (1, 2):
        tied = seconds[half - 1, 0]
        lead_row = []
        trail_row = []
        for index in range(n_buckets):
            observed_lead = lead_n[half - 1, index]
            observed_trail = trail_n[half - 1, index]
            lead_row.append(
                None if observed_lead == 0
                else float(
                    (lead_sum[half - 1, index] + PACE_PRIOR * tied)
                    / (observed_lead + PACE_PRIOR)
                )
            )
            trail_row.append(
                None if observed_trail == 0
                else float(
                    (trail_sum[half - 1, index] + PACE_PRIOR * tied)
                    / (observed_trail + PACE_PRIOR)
                )
            )
        lead_seconds.append(lead_row)
        trail_seconds.append(trail_row)

    return {
        "edges": edges,
        "multiplier": (rate / neutral).tolist(),
        "seconds": seconds.tolist(),
        "counts": counts.tolist(),
        "lead_seconds": lead_seconds,
        "trail_seconds": trail_seconds,
        "neutral": float(neutral),
        "prior": PACE_PRIOR,
    }


def fit_bonus_state(exposure, game_ids=None):
    """How a penalty trip differs from a live trip, and how often fouls arrive.

    Length and points shrink toward the trips that were not in the bonus.
    The foul rate is team fouls per defensive trip, shrunk toward one foul
    every five trips.
    """

    frame = _filter_games(_bonus_frame(exposure), game_ids)
    if frame.empty:
        raise ValueError("No possession exposure to fit the penalty")
    live = frame["in_bonus"].eq(0)
    bonus = frame["in_bonus"].eq(1)
    if int(live.sum()) < PACE_MIN_TIED:
        raise ValueError(
            f"Need at least {PACE_MIN_TIED} trips outside the penalty"
        )
    live_seconds = float(frame.loc[live, "seconds"].mean())
    live_ppp = float(frame.loc[live, "points"].mean())
    if not np.isfinite(live_seconds) or live_seconds <= 0:
        raise ValueError("live trip length must be positive")
    bonus_n = int(bonus.sum())
    if bonus_n:
        bonus_seconds = float(frame.loc[bonus, "seconds"].mean())
        bonus_ppp = float(frame.loc[bonus, "points"].mean())
    else:
        bonus_seconds = live_seconds
        bonus_ppp = live_ppp
    bonus_seconds = (
        bonus_n * bonus_seconds + PACE_PRIOR * live_seconds
    ) / (bonus_n + PACE_PRIOR)
    bonus_ppp = (bonus_n * bonus_ppp + PACE_PRIOR * live_ppp) / (bonus_n + PACE_PRIOR)
    if live_ppp <= 1e-8:
        scoring_ratio = 1.0
    else:
        scoring_ratio = float(bonus_ppp / live_ppp)
    foul_total = float(frame["team_fouls"].sum())
    trips = float(len(frame))
    return {
        "length_ratio": float(bonus_seconds / live_seconds),
        "scoring_ratio": scoring_ratio,
        "foul_rate": float(
            (foul_total + FOUL_PRIOR_TRIPS * FOUL_PRIOR_RATE)
            / (trips + FOUL_PRIOR_TRIPS)
        ),
        "live_seconds": live_seconds,
        "bonus_seconds": float(bonus_seconds),
        "live_ppp": live_ppp,
        "bonus_ppp": float(bonus_ppp),
        "live_n": int(live.sum()),
        "bonus_n": bonus_n,
        "threshold": BONUS_THRESHOLD,
        "prior": PACE_PRIOR,
    }


def fit_ot_path(paths, game_ids=None, prior=OT_PRIOR):
    """P(OT) by the late-margin cell and by the final-score bucket."""

    frame = _filter_games(_path_frame(paths), game_ids)
    if len(frame) < OT_MIN_GAMES:
        raise ValueError(
            f"Need at least {OT_MIN_GAMES} games with late margins to calibrate overtime"
        )
    if prior < 0:
        raise ValueError("overtime prior must be nonnegative")

    edges = list(PACE_EDGES)
    outcome = frame["went_ot"].to_numpy(float)
    overall = float(outcome.mean())
    late_6 = margin_bucket(frame["margin_6"], edges)
    late_2 = margin_bucket(frame["margin_2"], edges)
    final_bucket = margin_bucket(frame["final_margin"], edges)
    n_buckets = len(edges) - 1
    trajectory = np.empty((n_buckets, n_buckets))
    trajectory_n = np.zeros((n_buckets, n_buckets))
    final = np.empty(n_buckets)
    final_n = np.zeros(n_buckets)

    for left in range(n_buckets):
        for right in range(n_buckets):
            chosen = (late_6 == left) & (late_2 == right)
            trajectory_n[left, right] = int(chosen.sum())
            trajectory[left, right] = _shrunk(outcome[chosen], overall, prior)
        chosen = final_bucket == left
        final_n[left] = int(chosen.sum())
        final[left] = _shrunk(outcome[chosen], overall, prior)

    return {
        "edges": edges,
        "overall": overall,
        "trajectory": trajectory.tolist(),
        "trajectory_n": trajectory_n.tolist(),
        "final": final.tolist(),
        "final_n": final_n.tolist(),
        "blend": 0.5,
        "prior": float(prior),
    }


def choose_ot_blend(model, paths, game_ids):
    """Weight on the late path. The rest is the final-score table."""

    frame = _filter_games(_path_frame(paths), game_ids)
    if len(frame) < OT_MIN_GAMES:
        raise ValueError(
            f"Need at least {OT_MIN_GAMES} validation games to weight overtime"
        )
    outcome = frame["went_ot"].to_numpy(float)
    path = ot_path_probability(
        {**model, "blend": 1.0},
        frame["margin_6"],
        frame["margin_2"],
        frame["final_margin"],
    )
    final = ot_path_probability(
        {**model, "blend": 0.0},
        frame["margin_6"],
        frame["margin_2"],
        frame["final_margin"],
    )
    best_weight, best = 0.0, np.inf
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        brier = float(np.mean((weight * path + (1.0 - weight) * final - outcome) ** 2))
        if brier < best:
            best, best_weight = brier, weight
    return float(best_weight)


def ot_path_probability(model, margin_6, margin_2, final_margin):
    """Blend the late-margin cell with the final-score bucket."""

    weight = float(model["blend"])
    if not 0.0 <= weight <= 1.0:
        raise ValueError("overtime blend must be between 0 and 1")
    edges = model["edges"]
    trajectory = np.asarray(model["trajectory"], dtype=float)
    final = np.asarray(model["final"], dtype=float)
    return (
        weight * trajectory[margin_bucket(margin_6, edges), margin_bucket(margin_2, edges)]
        + (1.0 - weight) * final[margin_bucket(final_margin, edges)]
    )


def late_margin_paths(pbp):
    """Home margin at 6:00 and 2:00 of the fourth, plus the final score."""

    frame = _require_pbp(pbp, extra=("clock",))
    frame = frame.copy()
    frame["game_id"] = frame["gameId"].map(_game_id)
    frame["action"] = pd.to_numeric(frame["actionNumber"], errors="coerce")
    frame["period"] = pd.to_numeric(frame["period"], errors="coerce")
    frame["home"] = pd.to_numeric(frame["scoreHome"], errors="coerce")
    frame["away"] = pd.to_numeric(frame["scoreAway"], errors="coerce")
    rows = []
    usable = frame.dropna(subset=["game_id", "period"])
    for game_id, game in usable.groupby("game_id", sort=False):
        ordered = game.sort_values("action")
        record = {
            "game_id": game_id,
            "margin_6": np.nan,
            "margin_2": np.nan,
            "reg_margin": np.nan,
            "final_margin": np.nan,
            "went_ot": 0,
        }
        margin = 0.0
        scored = False
        for row in ordered.itertuples(index=False):
            period = int(row.period)
            clock = _clock_seconds(row.clock)
            if period == 4 and clock is not None:
                for name, mark in LATE_CLOCKS:
                    if clock <= mark and np.isnan(record[name]):
                        record[name] = margin
            if np.isfinite(row.home) and np.isfinite(row.away):
                margin = float(row.home) - float(row.away)
                scored = True
            if scored and period <= 4:
                record["reg_margin"] = margin
            if scored:
                record["final_margin"] = margin
            if period >= 5:
                record["went_ot"] = 1
        rows.append(record)

    if not rows:
        return pd.DataFrame(columns=list(_PATH_COLUMNS))
    return pd.DataFrame(rows, columns=list(_PATH_COLUMNS))


def rotation_season_files(day, n: int = 3) -> tuple[str, ...]:
    """Play-by-play files for the n seasons ending in the slate's season.

    11 Nov 2026 is the 2026-27 season, so the rotation window is
    ``s25_pbp.parquet``, ``s26_pbp.parquet``, and ``s27_pbp.parquet``.
    """

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    start = int(season_of(day)[:4])
    return tuple(
        f"s{(year + 1) % 100:02d}_pbp.parquet"
        for year in range(start - (n - 1), start + 1)
    )


def read_rotation_games(folder, day, game_ids, n: int = 3) -> pd.DataFrame:
    """Read play-by-play rows for these games from the slate's season files.

    Every season file in the window has to be present. Games that are not
    in those files are absent from the result.
    """

    from game_rotations.pbp import _game_id as _rotation_game_id

    if isinstance(game_ids, (str, bytes)):
        raise ValueError("game_ids must be a collection of ids")
    wanted = [_rotation_game_id(game_id) for game_id in game_ids]
    root = Path(folder)
    names = rotation_season_files(day, n)
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"rotation play-by-play missing {missing} under {root}"
        )

    import pyarrow.parquet as pq

    if not wanted:
        schema = pq.read_schema(root / names[0])
        return pd.DataFrame(columns=list(schema.names))
    frames = []
    seen: set[str] = set()
    for name in names:
        schema_names = set(pq.read_schema(root / name).names)
        if "gameId" in schema_names:
            column = "gameId"
        elif "game_id" in schema_names:
            column = "game_id"
        else:
            raise ValueError(f"{name} has no game id column")
        table = pq.read_table(root / name, filters=[(column, "in", wanted)])
        if table.num_rows == 0:
            continue
        frame = table.to_pandas()
        present = set(frame[column].map(_rotation_game_id))
        overlap = seen & present
        if overlap:
            listed = ", ".join(sorted(overlap)[:5])
            raise ValueError(f"game appears in more than one season file: {listed}")
        seen |= present
        frames.append(frame)
    if not frames:
        schema = pq.read_schema(root / names[0])
        return pd.DataFrame(columns=list(schema.names))
    return pd.concat(frames, ignore_index=True)


def load_rotation_pbp(folder, day, n: int = 3) -> pd.DataFrame:
    """Read the rotation window. Every season file has to be present."""

    root = Path(folder)
    names = rotation_season_files(day, n)
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"rotation play-by-play missing {missing} under {root}"
        )
    frames = []
    for name in names:
        frames.append(pd.read_parquet(root / name))
        print(f"  rotation play-by-play {name}: {len(frames[-1]):,} rows")
    return pd.concat(frames, ignore_index=True)


def load_play_by_play(folder):
    """Read every season file and count it. Missing folders return None."""

    if not folder:
        return None
    root = Path(folder)
    if not root.exists():
        return None
    paths = sorted(root.glob("s*_pbp.parquet"))
    if not paths:
        return None

    import pyarrow.parquet as pq

    frames = []
    for path in paths:
        present = set(pq.read_schema(path).names)
        missing = [name for name in REQUIRED_COLUMNS if name not in present]
        if missing:
            raise ValueError(f"{path} is missing {missing}")
        columns = list(REQUIRED_COLUMNS)
        if "playerNameI" in present:
            columns.append("playerNameI")
        frames.append(pd.read_parquet(path, columns=columns))
        print(f"  play-by-play {path.name}: {len(frames[-1]):,} rows")
    print("Counting possessions")
    return script_tables(pd.concat(frames, ignore_index=True))


def _shrunk(outcome, overall, prior):
    total = float(np.asarray(outcome).sum()) if len(outcome) else 0.0
    return (total + prior * overall) / (len(outcome) + prior)


def _checked_counts(counts):
    missing = [name for name in _COUNT_COLUMNS if name not in counts.columns]
    if missing:
        raise ValueError(f"possession counts are missing {missing}")
    counted = counts.loc[:, list(_COUNT_COLUMNS)].copy()
    counted["game_id"] = counted["game_id"].map(_game_id)
    counted["team_id"] = pd.to_numeric(counted["team_id"], errors="coerce")
    counted["poss"] = pd.to_numeric(counted["poss"], errors="coerce")
    if counted[["team_id", "poss"]].isna().any().any():
        raise ValueError("possession counts must be numeric")
    counted["team_id"] = counted["team_id"].astype("int64")
    if counted.duplicated(["game_id", "team_id"]).any():
        raise ValueError("possession counts repeat a team in a game")
    return counted


def _exposure_frame(exposure):
    missing = [name for name in _EXPOSURE_COLUMNS if name not in exposure.columns]
    if missing:
        raise ValueError(f"possession exposure is missing {missing}")
    frame = exposure.loc[:, list(_EXPOSURE_COLUMNS)].copy()
    frame["game_id"] = frame["game_id"].map(_game_id)
    frame["half"] = pd.to_numeric(frame["half"], errors="coerce")
    frame["offense_margin"] = pd.to_numeric(frame["offense_margin"], errors="coerce")
    frame["seconds"] = pd.to_numeric(frame["seconds"], errors="coerce")
    frame = frame.dropna()
    frame = frame[frame["seconds"].gt(0) & frame["seconds"].le(12 * 60)]
    frame = frame[frame["half"].isin([1, 2])]
    if frame.empty:
        raise ValueError("No possession exposure to fit pace by state")
    return frame.reset_index(drop=True)


def _path_frame(paths):
    needed = ("game_id", "margin_6", "margin_2", "final_margin", "went_ot")
    missing = [name for name in needed if name not in paths.columns]
    if missing:
        raise ValueError(f"overtime paths are missing {missing}")
    frame = paths.loc[:, list(needed)].copy()
    frame["game_id"] = frame["game_id"].map(_game_id)
    for name in needed[1:]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame = frame.dropna()
    if frame.empty:
        raise ValueError("No late-margin paths")
    return frame.reset_index(drop=True)


def _filter_games(frame, game_ids):
    if game_ids is None:
        return frame
    chosen = {_game_id(game_id) for game_id in game_ids}
    return frame.loc[frame["game_id"].isin(chosen)].reset_index(drop=True)


def _count_game(table):
    counted = (
        table.groupby("offense_team_id", sort=False)
        .size()
        .rename("poss")
        .reset_index()
        .rename(columns={"offense_team_id": "team_id"})
    )
    counted.insert(0, "game_id", table["game_id"].iloc[0])
    return counted


def _exposure_game(table, pbp=None):
    ordered = table.sort_values("possession_id")
    same_period = ordered["period"].shift(-1).eq(ordered["period"])
    seconds = np.where(
        same_period.to_numpy(),
        ordered["seconds_remaining"].to_numpy(float)
        - ordered["seconds_remaining"].shift(-1).to_numpy(float),
        ordered["seconds_remaining"].to_numpy(float),
    )
    period = ordered["period"].to_numpy()
    keep = (period <= 4) & np.isfinite(seconds) & (seconds > 0) & (seconds <= 12 * 60)
    points = _possession_points(ordered)
    in_bonus = np.zeros(len(ordered), dtype=int)
    team_fouls = np.zeros(len(ordered), dtype=int)
    if pbp is not None:
        regulation = period <= 4
        trips = pd.DataFrame(
            {
                "period": period[regulation],
                "seconds_remaining": ordered["seconds_remaining"].to_numpy(float)[regulation],
                "defense_team_id": ordered["defense_team_id"].to_numpy()[regulation],
            }
        )
        flagged, counted = penalty_flags(trips, team_foul_rows(pbp))
        in_bonus[np.flatnonzero(regulation)] = flagged
        team_fouls[np.flatnonzero(regulation)] = counted
    return pd.DataFrame(
        {
            "game_id": ordered["game_id"].to_numpy()[keep],
            "half": np.where(period[keep] <= 2, 1, 2),
            "offense_margin": ordered["margin"].to_numpy()[keep],
            "seconds": seconds[keep],
            "in_bonus": in_bonus[keep],
            "points": points[keep],
            "team_fouls": team_fouls[keep],
        }
    )


def _possession_points(table):
    """Points on the trip. The box score cannot place them on the clock."""

    needed = (
        "rim_fgm",
        "mid_fgm",
        "corner3_fgm",
        "atb3_fgm",
        "ftm_shooting",
        "ftm_and1",
        "ftm_bonus",
    )
    missing = [name for name in needed if name not in table.columns]
    if missing:
        raise ValueError(f"possessions are missing {missing}")
    twos = table["rim_fgm"].to_numpy(float) + table["mid_fgm"].to_numpy(float)
    threes = table["corner3_fgm"].to_numpy(float) + table["atb3_fgm"].to_numpy(float)
    frees = (
        table["ftm_shooting"].to_numpy(float)
        + table["ftm_and1"].to_numpy(float)
        + table["ftm_bonus"].to_numpy(float)
    )
    return 2.0 * twos + 3.0 * threes + frees


def _bonus_frame(exposure):
    needed = ("game_id", "seconds", "in_bonus", "points", "team_fouls")
    missing = [name for name in needed if name not in exposure.columns]
    if missing:
        raise ValueError(f"possession exposure is missing {missing}")
    frame = exposure.loc[:, list(needed)].copy()
    frame["game_id"] = frame["game_id"].map(_game_id)
    for name in needed[1:]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame = frame.dropna()
    frame = frame[frame["seconds"].gt(0) & frame["seconds"].le(12 * 60)]
    frame = frame[frame["in_bonus"].isin([0, 1])]
    if (frame["team_fouls"] < 0).any():
        raise ValueError("team fouls cannot be negative")
    if frame.empty:
        raise ValueError("No possession exposure to fit the penalty")
    return frame.reset_index(drop=True)


def _require_pbp(pbp, extra=()):
    if not isinstance(pbp, pd.DataFrame) or pbp.empty:
        raise ValueError("play-by-play must be a non-empty DataFrame")
    needed = ["gameId", "actionNumber", "period", "scoreHome", "scoreAway", *extra]
    missing = [name for name in needed if name not in pbp.columns]
    if missing:
        raise ValueError(f"play-by-play needs {missing}")
    return pbp


def _clock_seconds(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    match = _CLOCK.search(str(value).strip())
    if match is None:
        return None
    return float(match.group(1) or 0.0) * 60.0 + float(match.group(2))
