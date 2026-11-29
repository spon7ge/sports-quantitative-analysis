"""Per-game reconstruction quality and the include/exclude decision.

``gold``      every check passes; safe for Layer 1 fits.
``review``    the score reconciles but possessions look unusual; usable for
              score paths, held out of pace fits until inspected.
``excluded``  the game cannot be trusted: no box score, regulation missing,
              the clock runs backward, or the rebuilt final score disagrees
              with the official box.
"""

from __future__ import annotations

import pandas as pd
from pbp_history.constants import (
    MAX_IMPLICIT_CHANGES,
    MAX_POSSESSION_GAP,
    REGULATION_PERIODS,
)


def build_quality(
    games: pd.DataFrame,
    events: pd.DataFrame,
    state: pd.DataFrame,
    possessions: pd.DataFrame,
    scripts: pd.DataFrame,
) -> pd.DataFrame:
    per_event = events.assign(
        clock_back=events.groupby(["game_id", "period"])["period_remaining_s"]
        .diff()
        .gt(0),
        number_back=events.groupby("game_id")["action_number"].diff().lt(0),
        unattributed=events["side"].isna()
        & events["event_type"].isin(
            ["made_shot", "missed_shot", "turnover", "free_throw", "rebound"]
        ),
        unknown_type=events["event_type"].eq("unknown"),
    )
    event_stats = per_event.groupby("game_id").agg(
        n_events=("event_seq", "size"),
        periods_seen=("period", lambda p: tuple(sorted(set(p)))),
        clock_backward=("clock_back", "sum"),
        action_number_inversions=("number_back", "sum"),
        unattributed_events=("unattributed", "sum"),
        side_conflicts=("side_conflict", "sum"),
        unknown_events=("unknown_type", "sum"),
    )
    state_stats = state.groupby("game_id").agg(
        feed_score_mismatch_rows=("feed_score_mismatch", "sum"),
        neutral_points=("neutral_points", "sum"),
    )
    feed_final = events.groupby("game_id")[
        ["score_home_feed", "score_away_feed"]
    ].last()
    poss_stats = possessions.groupby("game_id").agg(
        possession_points=("points", "sum"),
        implicit_changes=("end_reason", lambda r: int(r.eq("implicit").sum())),
        relabeled_trips=("relabeled", "sum"),
    )

    frame = (
        games.merge(
            scripts[
                [
                    "game_id",
                    "n_periods",
                    "home_poss",
                    "away_poss",
                    "score_home_final",
                    "score_away_final",
                ]
            ],
            on="game_id",
            how="left",
        )
        .merge(event_stats, on="game_id", how="left")
        .merge(state_stats, on="game_id", how="left")
        .merge(feed_final, on="game_id", how="left")
        .merge(poss_stats, on="game_id", how="left")
    )
    frame[["possession_points", "implicit_changes", "relabeled_trips"]] = (
        frame[["possession_points", "implicit_changes", "relabeled_trips"]]
        .fillna(0)
        .astype(int)
    )
    frame["final_score_match"] = frame["score_home_final"].eq(
        frame["home_pts_box"]
    ) & frame["score_away_final"].eq(frame["away_pts_box"])
    frame["feed_final_match"] = frame["score_home_feed"].astype(float).eq(
        frame["home_pts_box"]
    ) & frame["score_away_feed"].astype(float).eq(frame["away_pts_box"])
    frame["possession_gap"] = (frame["home_poss"] - frame["away_poss"]).abs()
    frame["home_poss_vs_box"] = frame["home_poss"] - frame["home_poss_box"]
    frame["away_poss_vs_box"] = frame["away_poss"] - frame["away_poss_box"]
    frame["possession_points_reconcile"] = (
        frame["possession_points"] + frame["neutral_points"]
        == frame["score_home_final"] + frame["score_away_final"]
    )
    frame["regulation_complete"] = frame["periods_seen"].map(
        lambda seen: isinstance(seen, tuple)
        and set(range(1, REGULATION_PERIODS + 1)) <= set(seen)
        and list(seen) == list(range(1, max(seen) + 1))
    )
    reasons = frame.apply(_reasons, axis=1)
    frame["exclusion_reasons"] = reasons.map(lambda pair: ";".join(pair[0]))
    frame["review_reasons"] = reasons.map(lambda pair: ";".join(pair[1]))
    frame["quality_tier"] = [
        "excluded" if hard else "review" if soft else "gold" for hard, soft in reasons
    ]
    frame = frame.drop(columns=["periods_seen", "score_home_feed", "score_away_feed"])
    return frame


def _reasons(row) -> tuple[list[str], list[str]]:
    hard, soft = [], []
    if not row["has_box"]:
        hard.append("missing_box_score")
    if (
        row["home_tricode"] is None
        or pd.isna(row["home_team_id"])
        or pd.isna(row["away_team_id"])
    ):
        hard.append("home_away_unresolved")
    if not row["regulation_complete"]:
        hard.append("incomplete_regulation")
    if row["clock_backward"] > 0:
        hard.append("clock_backward")
    if row["has_box"] and not row["final_score_match"]:
        hard.append("final_score_mismatch")
    if not row["possession_points_reconcile"]:
        hard.append("possession_points_unreconciled")
    if row["possession_gap"] > MAX_POSSESSION_GAP:
        soft.append("possession_gap")
    if row["implicit_changes"] > MAX_IMPLICIT_CHANGES:
        soft.append("implicit_changes")
    if row["unattributed_events"] > 0:
        soft.append("unattributed_events")
    if row["box_home_agrees"] is False:
        soft.append("box_home_disagrees")
    return hard, soft
