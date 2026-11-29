"""Historical Layer 3 study. Windows below were fixed before any score was read.

Train uses games before 2025-10-01. Validation is 2025-10-01 through 2026-01-31.
The test window opens 2026-02-01 and is not used to choose a shrinkage strength,
a half-life, or a margin specification. The saved Layer 1 model is fit through
2026-11-09, and it rejects every earlier date, so this script does not draw
historical Layer 1 paths and does not paste the final margin in their place.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END = "2025-10-01"
VALID_END = "2026-02-01"
TEST_END = "2026-11-16"
SHRINKAGE = (2.0, 4.0, 8.0, 12.0, 20.0)
HALF_LIVES = (90.0, 180.0, 365.0)
DEFAULT_STRENGTH = 8.0
DEFAULT_HALF_LIFE = 180.0
# First reconstructed test team-games, in calendar order. Not chosen by error.
SIM_TEAM_GAMES = 40
N_SIMS = 8
SEED = 15

_SEASONS = (
    ("s22_pbp.parquet", "2021-22"),
    ("s23_pbp.parquet", "2022-23"),
    ("s24_pbp.parquet", "2023-24"),
    ("s25_pbp.parquet", "2024-25"),
    ("s26_pbp.parquet", "2025-26"),
    ("s27_pbp.parquet", "2026-27"),
)


def main() -> None:
    src = Path(__file__).resolve().parents[1]
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    root = Path(__file__).resolve().parents[3]
    out = root / "outputs" / "layer3_validation"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    participation = _participation(root)
    participation.to_parquet(out / "participation.parquet", index=False)
    stages = _import_two_stage()(participation)
    stages.to_parquet(out / "two_stage_minutes.parquet", index=False)
    participation_summary = _participation_summary(participation, stages)
    print("participation rows", len(participation), flush=True)

    audits = []
    segments = []
    margin_checks = []
    for filename, season in _SEASONS:
        print("reconstruct", season, flush=True)
        audit, pieces, checks = _reconstruct_season(root, filename)
        audits.append(audit)
        segments.append(pieces)
        margin_checks.append(checks)
        print(
            season,
            "team-games",
            len(audit),
            "reconstructed",
            int(audit["reconstructed"].sum()) if len(audit) else 0,
            "margin mismatches",
            int(checks),
            flush=True,
        )
    team_games = pd.concat(audits, ignore_index=True)
    history = pd.concat(segments, ignore_index=True)
    team_games.to_parquet(out / "reconstruction_team_games.parquet", index=False)
    by_group = (
        team_games.groupby(["season", "team_id"], dropna=False)
        .agg(
            team_games=("game_id", "size"),
            reconstructed=("reconstructed", "sum"),
            excluded=("excluded", "sum"),
            minute_mae=("minute_mae", "mean"),
            clock_error=("clock_error", "sum"),
            invalid_lineup=("invalid_lineup", "sum"),
            missing_substitution=("missing_substitution", "sum"),
            starter_discrepancy=("starter_discrepancy", "sum"),
        )
        .reset_index()
    )
    by_group.to_parquet(out / "reconstruction_by_team.parquet", index=False)
    reasons = _reason_counts(team_games)
    reasons.to_parquet(out / "exclusion_reasons.parquet", index=False)

    usable = history.loc[history["validated"].astype(bool)].copy()
    print("validated segments", len(usable), flush=True)
    margin = _import_margin()(
        usable.sort_values(["game_id", "team_id", "period", "start_min"]),
        train_end=TRAIN_END,
        valid_end=VALID_END,
        test_end=TEST_END,
    )
    margin.to_parquet(out / "margin_specifications.parquet", index=False)
    print(margin.to_string(index=False), flush=True)

    shrinkage, half_lives = _shrinkage(usable, participation)
    shrinkage.to_parquet(out / "shrinkage_validation.parquet", index=False)
    half_lives.to_parquet(out / "half_life_validation.parquet", index=False)
    print(shrinkage.to_string(index=False), flush=True)
    print(half_lives.to_string(index=False), flush=True)

    appearance = _walk_forward_appearance(
        participation,
        start=VALID_END,
        end=TEST_END,
        strength=DEFAULT_STRENGTH,
        half_life=DEFAULT_HALF_LIFE,
    )
    simulation = _conditional_simulation(usable, participation, shrinkage)
    report = _report(
        participation_summary,
        team_games,
        reasons,
        int(sum(margin_checks)),
        margin,
        shrinkage,
        half_lives,
        appearance,
        simulation,
        elapsed=time.perf_counter() - started,
    )
    (out / "REPORT.md").write_text(report)
    (out / "summary.json").write_text(json.dumps(_jsonable(appearance | simulation), indent=2) + "\n")
    print(report)


def _participation(root: Path) -> pd.DataFrame:
    from game_rotations.participation_status import participation_from_sources

    frames = []
    for path in sorted((root / "data" / "silver" / "nba").glob("*/regular_season/player_gamelogs.parquet")):
        frames.append(
            pd.read_parquet(
                path,
                columns=[
                    "game_id",
                    "game_date",
                    "team_id",
                    "player_id",
                    "minutes",
                    "start_position",
                    "comment",
                    "matchup",
                ],
            )
        )
    logs = pd.concat(frames, ignore_index=True)
    box_path = root / "data" / "bronze" / "cache" / "nba_start_positions_checkpoint.parquet"
    box = pd.read_parquet(
        box_path,
        columns=["game_id", "team_id", "player_id", "minutes", "position", "comment"],
    )
    return participation_from_sources(logs, box)


def _reconstruct_season(root: Path, filename: str):
    from game_rotations.pbp import reconstruct_rotation_segments
    from game_rotations.validation_report import audit_reconstruction

    season_name = {
        "s22_pbp.parquet": "2021-22",
        "s23_pbp.parquet": "2022-23",
        "s24_pbp.parquet": "2023-24",
        "s25_pbp.parquet": "2024-25",
        "s26_pbp.parquet": "2025-26",
        "s27_pbp.parquet": "2026-27",
    }[filename]
    pbp = pd.read_parquet(root / "data" / "PlayByPlay" / "raw" / filename)
    logs = pd.read_parquet(
        root / "data" / "silver" / "nba" / season_name / "regular_season" / "player_gamelogs.parquet",
        columns=["game_id", "game_date", "team_id", "player_id", "minutes", "start_position", "matchup", "pts"],
    )
    logs = logs.copy()
    logs["is_starter"] = logs["start_position"].fillna("").astype(str).str.strip().ne("").astype(int)
    result = reconstruct_rotation_segments(pbp, logs)
    team_games, _by_group = audit_reconstruction(result)
    mismatches = _margin_mismatches(pbp, logs, result.segments)
    pieces = result.segments.copy()
    return team_games, pieces, mismatches


def _margin_mismatches(pbp: pd.DataFrame, logs: pd.DataFrame, segments: pd.DataFrame) -> int:
    """Count segments whose stored margin is not the score at that clock.

    The action margin is the home score difference in same-clock action-number
    order, signed for the team, on the substitution that starts the segment.
    The final margin is not read.
    """

    from game_rotations.validation_report import live_margin_mismatches

    if segments.empty:
        return 0
    actions = _clock_actions(pbp, logs)
    if actions.empty:
        return int(len(segments))
    relevant = segments.loc[
        segments["game_id"].astype(str).isin(set(actions["game_id"].astype(str)))
        & segments["validated"].astype(bool)
    ]
    if relevant.empty:
        return 0
    found = live_margin_mismatches(
        relevant.assign(game_id=relevant["game_id"].astype(str), team_id=relevant["team_id"].astype(str)),
        actions,
    )
    return int(len(found))


def _attach_same_clock_score(work: pd.DataFrame) -> pd.DataFrame:
    """Write each row's running score in the same order reconstruction uses."""

    from game_rotations.pbp import _same_clock_running_score

    pieces = []
    for _, group in work.groupby("game_id", sort=False):
        group = group.reset_index(drop=True)
        home_score, away_score, _final = _same_clock_running_score(group)
        pieces.append(group.assign(score_home=home_score, score_away=away_score))
    if not pieces:
        return work
    return pd.concat(pieces, ignore_index=True)


def _clock_actions(pbp: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    work = pbp.copy()
    work["game_id"] = work["gameId"].map(_text_id)
    work["period"] = pd.to_numeric(work["period"], errors="coerce")
    work["action_number"] = pd.to_numeric(work["actionNumber"], errors="coerce")
    work["team_id"] = work["teamId"].map(_optional_id)
    work["action_type"] = work["actionType"].fillna("").astype(str).str.lower()
    work["clock_seconds"] = work["clock"].map(_clock_seconds)
    work["score_home"] = pd.to_numeric(work["scoreHome"], errors="coerce")
    work["score_away"] = pd.to_numeric(work["scoreAway"], errors="coerce")
    if "actionId" in work.columns:
        work["action_id"] = pd.to_numeric(work["actionId"], errors="coerce")
    else:
        work["action_id"] = work["action_number"]
    work = work.dropna(subset=["period", "action_number", "clock_seconds"])
    work = _attach_same_clock_score(work)
    work["home_margin"] = work["score_home"] - work["score_away"]
    length = np.where(work["period"] <= 4, 12.0, 5.0)
    work["elapsed_min"] = length - work["clock_seconds"] / 60.0
    home = _home_ids(logs)
    rows = []
    keep = work.loc[work["action_type"].isin(["substitution", "period"])].copy()
    for game, group in keep.groupby("game_id", sort=False):
        home_team = home.get(game)
        if home_team is None or not np.isfinite(group["home_margin"]).any():
            continue
        teams = [team for team in pd.unique(group["team_id"]) if team]
        if home_team not in teams and len(teams) >= 1:
            teams = list(dict.fromkeys([home_team, *teams]))
        for team in teams:
            if not team:
                continue
            sign = 1.0 if team == home_team else -1.0
            for period, period_rows in group.groupby("period", sort=False):
                # Clock order, then action number. A period-start marker can carry
                # a higher action number than a later substitution, so action
                # number alone would stamp that substitution on the tip.
                ordered = period_rows.sort_values(
                    ["clock_seconds", "action_number", "action_id"],
                    ascending=[False, True, True],
                    kind="stable",
                )
                opening = ordered.iloc[0]
                if not np.isfinite(opening.home_margin):
                    continue
                rows.append(
                    {
                        "game_id": game,
                        "team_id": team,
                        "period": int(period),
                        "elapsed_min": 0.0,
                        "margin": sign * float(opening.home_margin),
                    }
                )
                subs = ordered.loc[
                    (ordered["action_type"] == "substitution") & (ordered["team_id"] == team)
                ]
                for record in subs.itertuples(index=False):
                    if not np.isfinite(record.home_margin):
                        continue
                    rows.append(
                        {
                            "game_id": game,
                            "team_id": team,
                            "period": int(period),
                            "elapsed_min": float(record.elapsed_min),
                            "margin": sign * float(record.home_margin),
                        }
                    )
    if not rows:
        return pd.DataFrame(columns=["game_id", "team_id", "period", "elapsed_min", "margin"])
    return pd.DataFrame(rows).dropna(subset=["margin"])


def _shrinkage(segments: pd.DataFrame, participation: pd.DataFrame):
    from game_rotations.lineup_shrink import select_shrinkage_strength
    from game_rotations.validation_report import shrinkage_on_validation

    grid = shrinkage_on_validation(
        segments,
        validation_start=TRAIN_END,
        validation_end=VALID_END,
        test_start=VALID_END,
        strengths=SHRINKAGE,
        participation=participation,
        half_life_days=DEFAULT_HALF_LIFE,
    )
    chosen = select_shrinkage_strength(grid)
    grid["selected_on_validation"] = grid["prior_strength"].eq(chosen)
    lives = []
    for half_life in HALF_LIVES:
        scored = shrinkage_on_validation(
            segments,
            validation_start=TRAIN_END,
            validation_end=VALID_END,
            test_start=VALID_END,
            strengths=(DEFAULT_STRENGTH,),
            participation=participation,
            half_life_days=half_life,
        )
        lives.append({"half_life_days": half_life, **scored.iloc[0].to_dict()})
    return grid, pd.DataFrame(lives)


def _walk_forward_appearance(table, *, start, end, strength, half_life) -> dict:
    """Pregame appearance and minutes using only earlier eligible rows.

    Strength 8 and a 180-day half-life are the current code defaults. They
    are not chosen on this window.
    """

    eligible = table.loc[table["status"].isin(["played", "dnp"])].copy()
    eligible["game_date"] = pd.to_datetime(eligible["game_date"])
    eligible = eligible.sort_values(["game_date", "game_id", "player_id"])
    history: dict[tuple[str, str], list[tuple[pd.Timestamp, float, float]]] = {}
    league_days: list[tuple[pd.Timestamp, float, float]] = []
    errors = []
    briers = []
    scored = 0
    complete = 0
    opening = pd.Timestamp(start)
    closing = pd.Timestamp(end)
    for stamp, day in eligible.groupby("game_date", sort=True):
        league_rate = _weighted_rate(league_days, stamp, half_life, default=0.85)
        if opening <= stamp < closing:
            for record in day.itertuples(index=False):
                past = history.get((record.team_id, record.player_id), [])
                probability = _player_probability(past, stamp, half_life, league_rate, strength)
                conditional = _conditional_minutes(past, stamp, half_life)
                actual_play = 1.0 if record.status == "played" else 0.0
                actual_minutes = 0.0 if record.status != "played" else float(record.minutes)
                predicted = 0.0 if not np.isfinite(conditional) else probability * conditional
                errors.append(abs(predicted - actual_minutes))
                briers.append((probability - actual_play) ** 2)
                scored += 1
                complete += int(bool(record.pool_complete))
        day_hits = 0.0
        for record in day.itertuples(index=False):
            played = 1.0 if record.status == "played" else 0.0
            minutes = 0.0 if record.status != "played" else float(record.minutes)
            history.setdefault((record.team_id, record.player_id), []).append((stamp, played, minutes))
            day_hits += played
        league_days.append((stamp, day_hits, float(len(day))))
    if not errors:
        return {"n": 0, "minute_mae": None, "participation_brier": None, "complete_pool_rows": 0}
    return {
        "n": scored,
        "minute_mae": float(np.mean(errors)),
        "participation_brier": float(np.mean(briers)),
        "complete_pool_rows": complete,
        "strength": strength,
        "half_life_days": half_life,
        "window": f"{start} to {end}",
    }


def _conditional_simulation(segments, participation, shrinkage) -> dict:
    from game_rotations.lineup import fit_lineup_model, simulate_lineup_rotations
    from game_rotations.validation_report import score_minute_laws

    strength = float(shrinkage.loc[shrinkage["selected_on_validation"], "prior_strength"].iloc[0])
    model = fit_lineup_model(
        segments,
        as_of=VALID_END,
        prior_strength=strength,
        participation=participation,
        half_life_days=DEFAULT_HALF_LIFE,
    )
    test = segments.loc[
        (pd.to_datetime(segments["game_date"]) >= pd.Timestamp(VALID_END))
        & (pd.to_datetime(segments["game_date"]) < pd.Timestamp(TEST_END))
        & segments["validated"].astype(bool)
    ]
    keys = (
        test[["game_id", "game_date", "team_id"]]
        .drop_duplicates()
        .sort_values(["game_date", "game_id", "team_id"])
        .head(SIM_TEAM_GAMES)
    )
    rng = np.random.default_rng(SEED)
    actuals = []
    draws = []
    skipped = []
    for record in keys.itertuples(index=False):
        group = test.loc[(test["game_id"] == record.game_id) & (test["team_id"] == record.team_id)]
        try:
            roster, actual = _roster_and_actual(group, participation)
            path = _minute_path(group)
            draw = simulate_lineup_rotations(
                model,
                roster,
                path,
                rng,
                n=N_SIMS,
                dt=1.0,
                team_id=record.team_id,
            )
        except (TypeError, ValueError) as exc:
            skipped.append({"game_id": str(record.game_id), "team_id": str(record.team_id), "reason": str(exc)})
            continue
        actuals.append(actual)
        draws.append(draw.minutes)
    if not actuals:
        return {
            "simulated_team_games": 0,
            "skipped": skipped,
            "layer1_status": _layer1_status(),
        }
    width = max(len(row) for row in actuals)
    observed = np.full((len(actuals), width), np.nan)
    simulated = np.full((len(actuals), N_SIMS, width), np.nan)
    # Laws are scored within each team-game's own roster, then averaged.
    # Padding players with zeros would invent bench players.
    summaries = []
    for index, (actual, draw) in enumerate(zip(actuals, draws, strict=True)):
        summaries.append(score_minute_laws(actual.reshape(1, -1), draw.reshape(1, N_SIMS, -1), list(range(len(actual))))[0])
        observed[index, : len(actual)] = actual
        simulated[index, :, : len(actual)] = draw
    return {
        "simulated_team_games": len(actuals),
        "requested_team_games": int(len(keys)),
        "skipped": skipped,
        "n_sims": N_SIMS,
        "prior_strength": strength,
        "mae": float(np.nanmean([item["mae"] for item in summaries])),
        "bias": float(np.nanmean([item["bias"] for item in summaries])),
        "crps": float(np.nanmean([item["crps"] for item in summaries])),
        "brier_appear": float(np.nanmean([item["brier_appear"] for item in summaries])),
        "brier_at_least_20": float(np.nanmean([item["brier_at_least_20"] for item in summaries])),
        "brier_at_least_30": float(np.nanmean([item["brier_at_least_30"] for item in summaries])),
        "layer1_status": _layer1_status(),
    }


def _roster_and_actual(group: pd.DataFrame, participation: pd.DataFrame):
    played = sorted({player for five in group["players"] for player in five})
    game = str(group["game_id"].iloc[0])
    team = str(group["team_id"].iloc[0])
    listed = participation.loc[
        (participation["game_id"] == game) & (participation["team_id"] == team)
    ]
    starters = set(listed.loc[listed["started"].astype(bool), "player_id"].astype(str))
    starters &= set(played)
    if len(starters) != 5:
        raise ValueError("historical starters do not identify five players who appeared")
    order = list(starters) + [player for player in played if player not in starters]
    minutes = {str(row.player_id): float(row.minutes) for row in listed.itertuples(index=False) if row.status == "played"}
    actual = np.array([minutes.get(player, 0.0) for player in order], dtype=float)
    roster = pd.DataFrame(
        {
            "player_id": order,
            "team_id": team,
            "is_starter": [1 if player in starters else 0 for player in order],
        }
    )
    return roster, actual


def _minute_path(group: pd.DataFrame) -> np.ndarray:
    length = int(group["game_minutes"].iloc[0])
    marks = np.full(length + 1, np.nan)
    ordered = group.sort_values(["period", "start_min"])
    for row in ordered.itertuples(index=False):
        offset = (int(row.period) - 1) * 12 if int(row.period) <= 4 else 48 + (int(row.period) - 5) * 5
        start = int(np.rint(offset + float(row.start_min)))
        end = int(np.rint(offset + float(row.end_min)))
        marks[start : end + 1] = float(row.margin)
    if not np.isfinite(marks).all():
        raise ValueError("historical margin path does not cover the clock")
    return marks


def _layer1_status() -> str:
    return (
        "The saved Layer 1 model is version 3 with team last-dates of "
        "2026-11-07 through 2026-11-09. simulate_game rejects a date on or "
        "before that cutoff, which is every game in the test window. "
        "Historical Layer 1 paths were not drawn. The final margin was not "
        "used as a substitute."
    )


def _report(
    participation,
    team_games,
    reasons,
    margin_mismatches,
    margin,
    shrinkage,
    half_lives,
    appearance,
    simulation,
    *,
    elapsed,
) -> str:
    from game_rotations.validation_report import production_recommendation

    advice = production_recommendation({})
    selected_margin = margin.loc[margin["selected"]].iloc[0]
    selected_strength = shrinkage.loc[shrinkage["selected_on_validation"]].iloc[0]
    reconstructed = int(team_games["reconstructed"].sum())
    excluded = int(team_games["excluded"].sum())
    lines = [
        "# Layer 3 statistical validation",
        "",
        f"Elapsed minutes: {elapsed / 60:.1f}.",
        "",
        "Windows, fixed before the scores below were computed:",
        "",
        f"- Train: game date before {TRAIN_END}.",
        f"- Validation: {TRAIN_END} inclusive through the day before {VALID_END}.",
        f"- Test: {VALID_END} inclusive through the day before {TEST_END}.",
        "",
        "LLMQuant market data was not available. Every figure comes from the local play-by-play, the silver player game logs, and the 2026-27 box-score checkpoint.",
        "",
        "## 1. Historical reconstruction quality",
        "",
        f"Team-games processed: {len(team_games)}. Reconstructed: {reconstructed}. Excluded: {excluded}.",
        f"Mean official-minute absolute error on a team-game, including excluded games when an error was computed: {team_games['minute_mae'].mean():.3f} minutes.",
        f"Clock-bucket issues: {int(team_games['clock_error'].sum())}. Invalid-lineup issues: {int(team_games['invalid_lineup'].sum())}. Missing-substitution issues: {int(team_games['missing_substitution'].sum())}. Starting-lineup issues: {int(team_games['starter_discrepancy'].sum())}.",
        f"Validated segments whose stored margin disagreed with the running score at that substitution clock: {margin_mismatches}.",
        "",
        "Exclusion reasons, counted once per team-game that carried the reason:",
        "",
        _markdown_table(reasons.head(15)),
        "",
        "The leading failures are unresolved player names and period-start lineups the feed does not identify. Those team-games stay in the audit and out of the fits.",
        "",
        "## 2. Participation model",
        "",
        _markdown_table(pd.DataFrame(participation["by_status"])),
        "",
        participation["narrative"],
        "",
        f"Walk-forward two-stage model on the test window, strength {DEFAULT_STRENGTH:g} and half-life {DEFAULT_HALF_LIFE:g} days, both precommitted code defaults: n={appearance['n']}, minute MAE={appearance['minute_mae']}, participation Brier={appearance['participation_brier']}, rows from a complete game-day pool={appearance['complete_pool_rows']}.",
        "",
        "## 3. Minutes and shrinkage",
        "",
        "The strength grid was scored only on the validation window, at a 180-day half-life.",
        "",
        _markdown_table(shrinkage),
        "",
        f"Validation selects prior strength {selected_strength['prior_strength']:g}.",
        "",
        "Half-lives were scored on that same validation window at the precommitted strength 8. The test window was not used.",
        "",
        _markdown_table(half_lives),
        "",
        "An established player keeps the base strength. A new joiner or a rookie uses twice that strength, and an injury return uses 1.5 times it. Those multipliers are the code defaults. They were not re-fit on the test window. The decay is exponential with the half-life above, so a game from the previous season does not enter at full weight.",
        "",
        "## 4. Margin specification",
        "",
        "Bins, a continuous margin, a margin-by-time interaction, and the production spline were fit on the train window. The validation log loss chose the specification. Test log loss is reported and was not used.",
        "",
        _markdown_table(margin),
        "",
        f"Validation selects `{selected_margin['specification']}`.",
        "",
        "## 5. Distribution calibration",
        "",
        _simulation_paragraph(simulation),
        "",
        "## 6. Correlation",
        "",
        "Player-minute covariance was not estimated on this run. The conditional sample stores each team-game's own roster, and those rosters are not a shared player axis. A covariance that pads missing teammates with zeros would invent bench players.",
        "",
        "## 7. Layer 1 versus Layer 3",
        "",
        simulation["layer1_status"],
        "",
        "The conditional numbers in section 5 are Layer 3 given the reconstructed score path. They are not a full-game backtest. No Layer 1 gap is reported, because that path was not simulated.",
        "",
        "## 8. Layer 4 and Layer 5",
        "",
        "No event-level points, rebounds, assists, threes, steals, blocks, turnovers, or PRA backtest was run. A per-minute rate times a minute error is not that backtest, and it is not used here.",
        "",
        "## 9. Baseline",
        "",
        "The existing rotation model was not re-scored on the same test team-games. There is no MAE or CRPS comparison against it.",
        "",
        "## 10. Production recommendation",
        "",
        advice["recommendation"],
        "",
        "Remaining limits: historical silver logs contain the players who appeared and blank comments, so healthy DNPs and inactive players are missing rather than labeled, except on the 187-game 2026-27 box checkpoint. Name collisions in the play-by-play remove team-games from training. The conditional minute sample is the first "
        f"{SIM_TEAM_GAMES} reconstructed test team-games, {N_SIMS} draws each, not the full test window.",
        "",
    ]
    return "\n".join(lines)


def _simulation_paragraph(simulation: dict) -> str:
    if not simulation.get("simulated_team_games"):
        skipped = len(simulation.get("skipped", []))
        return (
            f"No conditional rotation draw was scored. Skipped team-games: {skipped}. "
            "Distributional calibration is therefore not established."
        )
    return (
        f"Conditional on the reconstructed margin path, {simulation['simulated_team_games']} of "
        f"{simulation['requested_team_games']} requested test team-games produced {simulation['n_sims']} draws. "
        f"Mean minute MAE {simulation['mae']:.3f}, bias {simulation['bias']:.3f}, CRPS {simulation['crps']:.3f}, "
        f"appearance Brier {simulation['brier_appear']:.3f}, at-least-20 Brier {simulation['brier_at_least_20']:.3f}, "
        f"at-least-30 Brier {simulation['brier_at_least_30']:.3f}. "
        f"Skipped team-games: {len(simulation['skipped'])}. "
        "These are Layer 3 errors given the historical score, on a precommitted prefix of the test window."
    )


def _participation_summary(table: pd.DataFrame, stages: pd.DataFrame) -> dict:
    counts = table.groupby(["season" if "season" in table else "status"], dropna=False).size()
    by_status = (
        table.assign(season=table["game_date"].map(_season_from_date))
        .groupby(["season", "status"], dropna=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    complete_games = int(table.loc[table["pool_complete"].astype(bool), "game_id"].nunique())
    games = int(table["game_id"].nunique())
    eligible = stages["eligible_games"].sum() if len(stages) else 0
    zeros = int(table["status"].eq("dnp").sum())
    narrative = (
        f"The participation table has {len(table)} rows and {games} games. "
        f"Games whose box sheet lists players who did not enter: {complete_games}. "
        f"Healthy-DNP rows: {zeros}. Missing-record rows: {int(table['status'].eq('missing_record').sum())}. "
        f"Inactive rows: {int(table['status'].eq('inactive').sum())}. Unknown zero-minute rows: {int(table['status'].eq('unknown').sum())}. "
        "A player absent from the silver log is not coded as a DNP. "
        f"The two-stage table has {len(stages)} player-teams and {int(eligible)} eligible player-games. "
        "On games without a box sheet the eligible set is the players who appeared, so the zero-minute mass is not identified."
    )
    return {"by_status": by_status.to_dict("records"), "narrative": narrative, "counts": counts.to_dict()}


def _reason_counts(team_games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for reasons in team_games["exclusion_reasons"].fillna(""):
        for reason in str(reasons).split("; "):
            if reason:
                rows.append(reason)
    if not rows:
        return pd.DataFrame(columns=["reason", "team_games"])
    return pd.Series(rows).value_counts().rename_axis("reason").reset_index(name="team_games")


def _player_probability(past, stamp, half_life, league, strength) -> float:
    hits, trials = _weighted_pair(past, stamp, half_life, index=1)
    return float((hits + strength * league) / (trials + strength))


def _conditional_minutes(past, stamp, half_life) -> float:
    weighted = []
    for date, played, minutes in past:
        if played <= 0:
            continue
        weighted.append((_age_weight(date, stamp, half_life), minutes))
    if not weighted:
        return float("nan")
    weights = np.array([item[0] for item in weighted])
    values = np.array([item[1] for item in weighted])
    return float(np.average(values, weights=weights))


def _weighted_rate(rows, stamp, half_life, default: float) -> float:
    """``rows`` are ``(date, hits, trials)`` daily league totals."""

    hits = 0.0
    trials = 0.0
    for date, day_hits, day_trials in rows:
        weight = _age_weight(date, stamp, half_life)
        hits += weight * float(day_hits)
        trials += weight * float(day_trials)
    if trials <= 0:
        return default
    return float(hits / trials)


def _weighted_pair(rows, stamp, half_life, index: int) -> tuple[float, float]:
    hits = 0.0
    trials = 0.0
    for item in rows:
        weight = _age_weight(item[0], stamp, half_life)
        hits += weight * float(item[index])
        trials += weight
    return hits, trials


def _age_weight(date, stamp, half_life: float) -> float:
    age = (pd.Timestamp(stamp) - pd.Timestamp(date)).days
    if age < 0:
        return 0.0
    return float(0.5 ** (age / half_life))


def _home_ids(logs: pd.DataFrame) -> dict[str, str]:
    found = {}
    work = logs.copy()
    work["game_id"] = work["game_id"].map(_text_id)
    work["team_id"] = work["team_id"].map(_text_id)
    home = work.loc[work["matchup"].astype(str).str.contains(" vs", regex=False)]
    for game, group in home.groupby("game_id", sort=False):
        teams = list(pd.unique(group["team_id"]))
        if len(teams) == 1:
            found[game] = teams[0]
    return found


def _season_from_date(value) -> str:
    stamp = pd.Timestamp(value)
    start = int(stamp.year if stamp.month >= 10 else stamp.year - 1)
    return f"{start}-{str(start + 1)[-2:]}"


def _clock_seconds(value) -> float:
    text = str(value).strip()
    if text.startswith("PT"):
        minutes = 0.0
        seconds = 0.0
        body = text[2:]
        if "M" in body:
            minute_text, body = body.split("M", 1)
            minutes = float(minute_text or 0)
        if body.endswith("S"):
            seconds = float(body[:-1] or 0)
        return 60.0 * minutes + seconds
    if ":" in text:
        minute_text, second_text = text.split(":", 1)
        return 60.0 * float(minute_text) + float(second_text)
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _text_id(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit():
        return text.zfill(10)
    return text


def _optional_id(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)) or pd.isna(value):
        return ""
    return _text_id(value)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_none_"
    shown = frame.copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    header = "| " + " | ".join(map(str, shown.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in shown.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in shown.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def _import_two_stage():
    from game_rotations.participation_status import two_stage_minutes

    return two_stage_minutes


def _import_margin():
    from game_rotations.validation_report import select_margin_specification

    return select_margin_specification


def _jsonable(payload: dict) -> dict:
    clean = {}
    for key, value in payload.items():
        if isinstance(value, (np.floating, float)):
            clean[key] = None if not np.isfinite(value) else float(value)
        elif isinstance(value, (np.integer, int)):
            clean[key] = int(value)
        elif isinstance(value, list):
            clean[key] = value
        elif isinstance(value, dict):
            clean[key] = _jsonable(value)
        else:
            clean[key] = value if value is None or isinstance(value, (str, bool)) else str(value)
    return clean


if __name__ == "__main__":
    main()
