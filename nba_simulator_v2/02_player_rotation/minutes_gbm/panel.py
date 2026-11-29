"""Join box features, availability (#3), and blowout (#2) features into one player-game panel."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from minutes_gbm.availability import availability_features, build_candidates
from minutes_gbm.blowout import (
    blowout_features,
    garbage_exposure,
    garbage_intervals,
    minutes_lost,
)
from minutes_gbm.config import (
    BOX_SEASONS,
    FIRST_TRAIN_SEASON,
    PAIR_PRIOR_SECONDS,
    PBP_SEASONS,
    artifacts_dir,
)
from minutes_gbm.features import (
    add_expected_garbage_loss,
    base_features,
    games_on_or_before,
    load_box,
)
from minutes_gbm.lineups import (
    PairGame,
    PairState,
    add_usage_shares,
    pair_seconds,
    usage_on_off,
)
from minutes_gbm.pbp import load_events, load_segments, score_margins, usage_events

log = logging.getLogger(__name__)
KEYS = ["team_id", "game_id", "player_id"]


def game_pbp_tables(segments: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], PairGame], pd.DataFrame]:
    """Garbage time per team-game and player-game, competitive pair seconds, and usage on/off counts."""
    margins = {game_id: part for game_id, part in score_margins(events).groupby("game_id", sort=False)}
    usage = {key: part for key, part in usage_events(events).groupby(["game_id", "team_id"], sort=False)}
    team_rows, player_frames, usage_frames = [], [], []
    pair_games: dict[tuple[str, int], PairGame] = {}
    for (game_id, team_id), part in segments.groupby(["game_id", "team_id"], sort=False):
        path = margins.get(game_id)
        if path is None:
            continue
        intervals = garbage_intervals(path)
        exposure, garbage_s, game_s = garbage_exposure(part, intervals)
        exposure["minutes_lost"] = minutes_lost(exposure["on_s"], exposure["garbage_on_s"], game_s, garbage_s)
        player_frames.append(exposure.assign(game_id=game_id, team_id=int(team_id)))
        team_rows.append({"game_id": game_id, "team_id": int(team_id), "season": part["season"].iloc[0], "garbage_s": garbage_s, "game_s": game_s})
        pair_games[(game_id, int(team_id))] = pair_seconds(part, exclude=intervals)
        team_usage = usage.get((game_id, int(team_id)))
        if team_usage is not None:
            usage_frames.append(usage_on_off(team_usage, part).assign(team_id=int(team_id), season=part["season"].iloc[0]))
    usage_table = pd.concat(usage_frames, ignore_index=True)
    return pd.DataFrame(team_rows), pd.concat(player_frames, ignore_index=True), pair_games, usage_table


def redistribution_table(segments: pd.DataFrame, pair_games: dict[tuple[str, int], PairGame], usage: pd.DataFrame) -> pd.DataFrame:
    """Season-level minute absorb shares and usage on/off shares for every teammate pair."""
    team_seasons = segments[["game_id", "team_id", "season"]].drop_duplicates()
    rows = []
    for (team_id, season), part in team_seasons.groupby(["team_id", "season"], sort=False):
        state = PairState(prior_seconds=PAIR_PRIOR_SECONDS)
        for game_id in part["game_id"]:
            game = pair_games.get((game_id, int(team_id)))
            if game is not None:
                state.update(game)
        for player in state.index:
            for teammate in state.index:
                share = state.absorb_share(player, teammate)
                if np.isfinite(share):
                    rows.append({"team_id": int(team_id), "season": season, "player_id": player, "teammate_id": teammate, "absorb_share": share})
    absorb = pd.DataFrame(rows)
    counts = ["team_events_with", "events_with", "team_events_without", "events_without"]
    summed = usage.groupby(["team_id", "season", "player_id", "teammate_id"], as_index=False)[counts].sum()
    shares = add_usage_shares(summed)
    shares["usage_share_delta"] = shares["share_without"] - shares["share_with"]
    return absorb.merge(shares, on=["team_id", "season", "player_id", "teammate_id"], how="outer")


def build_panel(extra_box: pd.DataFrame | None = None, write_tables: bool = True, box: pd.DataFrame | None = None, through=None) -> pd.DataFrame:
    """`extra_box` holds unplayed rows (minutes NaN) for a live slate. They get features and never update history.

    `through` keeps played rows on or before that date. Pass it when the slate
    is already in the box and must not enter the fit.
    """
    box = load_box(BOX_SEASONS) if box is None else box
    if through is not None:
        box = games_on_or_before(box, through)
    if extra_box is not None:
        box = pd.concat([box, extra_box], ignore_index=True).sort_values(["game_date", "game_id", "team_id", "player_id"], kind="mergesort").reset_index(drop=True)
    log.info("box rows=%d", len(box))
    base = base_features(box)
    segments = load_segments()
    events = load_events(PBP_SEASONS)
    log.info("segments=%d events=%d", len(segments), len(events))
    team_garbage, player_garbage, pair_games, usage = game_pbp_tables(segments, events)
    log.info("team-games with PBP=%d, with garbage time=%.3f", len(team_garbage), float(team_garbage["garbage_s"].gt(0).mean()))

    candidates = build_candidates(box)
    availability = availability_features(candidates, pair_games)

    schedule = base.groupby(["team_id", "game_id"], as_index=False).agg(game_date=("game_date", "min"), abs_spread=("abs_spread", "first"))
    team_games = schedule.merge(team_garbage[["team_id", "game_id", "garbage_s", "game_s"]], on=["team_id", "game_id"], how="left")
    player_games = base[KEYS].merge(player_garbage[[*KEYS, "on_s", "garbage_on_s"]], on=KEYS, how="left")
    team_blow, player_blow = blowout_features(team_games, player_games)

    panel = base.merge(availability.drop(columns=["game_date"]), on=KEYS, how="left")
    panel = panel.merge(team_blow.drop(columns=["game_date"]), on=["team_id", "game_id"], how="left")
    panel = panel.merge(player_blow, on=KEYS, how="left")
    realized = player_garbage[[*KEYS, "garbage_on_s", "minutes_lost"]].rename(columns={"garbage_on_s": "outcome_garbage_on_s", "minutes_lost": "outcome_minutes_lost"})
    panel = panel.merge(realized, on=KEYS, how="left")
    panel = panel.merge(team_garbage[["team_id", "game_id", "garbage_s"]].rename(columns={"garbage_s": "outcome_garbage_s"}), on=["team_id", "game_id"], how="left")
    panel = add_expected_garbage_loss(panel)
    if len(panel) != len(base):
        raise RuntimeError(f"feature joins changed the row count: {len(base)} -> {len(panel)}")
    panel = panel[panel["season"] >= FIRST_TRAIN_SEASON].reset_index(drop=True)

    if write_tables:
        out = artifacts_dir()
        out.mkdir(parents=True, exist_ok=True)
        team_garbage.to_parquet(out / "blowout_team_games.parquet", index=False)
        player_garbage.to_parquet(out / "garbage_player_games.parquet", index=False)
        redistribution_table(segments, pair_games, usage).to_parquet(out / "redistribution_pairs.parquet", index=False)
        panel.to_parquet(out / "panel.parquet", index=False)
    return panel
