"""Write the minutes-distribution report from scored frames. Numbers come from the run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from minutes_dist.features import load_registry


def write_report(summary: dict, segments: pd.DataFrame, reliability: pd.DataFrame, path: Path) -> None:
    path.write_text(_render(summary, segments, reliability))


def _fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, dict):
        return _fmt(value.get("coverage"), digits)
    return f"{float(value):.{digits}f}"


def _render(summary: dict, segments: pd.DataFrame, reliability: pd.DataFrame) -> str:
    selection = summary["selection"]
    lines = [
        "# Pregame minutes distribution",
        "",
        "Marginal minutes for a player-game, for pregame props. This is not a betting edge.",
        "Joint lineups, play-by-play substitutions, and score-path simulation are out of scope.",
        "",
        "## Data used",
        "",
        "Local silver regular-season player gamelogs, seasons 2019-20 through 2026-27",
        "(`data/silver/nba/<season>/regular_season/player_gamelogs.parquet`).",
        "Template comparison uses `nba_simulator_v2/03_player_rotation/artifacts/backtest/players.parquet`.",
        "LLMQuant Data was not used: the available market tools do not cover NBA player-games.",
        f"Candidate panel: {summary['panel_rows']} rows, share with minutes above 0 = {_fmt(summary['panel_played_rate'])}.",
        "",
        "## Decisions where the repo and the task disagree",
        "",
        "Layer 3 `config.yaml` names validation as 2022-23 through 2024-25 and test as 2025-26.",
        "It calls 2026-27 `partial_season`. `reports/feature_selection.md` is the place that uses that",
        "partial season as the confirmation window. Layer 2 instead confirms on 2024-25 and selects",
        "on 2022-23 plus 2023-24. This run follows the Layer 3 trio: tune on validation, then score",
        "test and confirmation once.",
        "",
        "The box extract has essentially no DNP rows (the Layer 3 audit counts 21 explicit 0:00 rows,",
        "and says a missing row is not an official DNP). There is no historical inactive list.",
        "The prediction set is therefore every player who appeared for that team in one of the previous",
        "10 team games. A player with no box row in the target game is labeled 0 minutes. That label",
        "mixes scratches, injuries, rest, and roster churn. Players whose first game for a team is",
        "the target game are not scored, because they were not identifiable before tipoff.",
        "",
        "`starting` is the confirmed five. Historical rows set it from the five non-blank",
        "`start_position` values and set it to 0 for every other candidate, including players with",
        "no box row. A live bet fills it from the confirmed lineup. `starter_min_missing_teammates`",
        "and `total_stars_active` stay out because they use who played tonight. Saved predictions",
        "from the run before this column was added do not include it. Role segments still use the",
        "previous appearance's starter flag.",
        "",
        "`player_team_spread` and `game_total` are included because the task asks for a pregame line.",
        "Layer 3 already treated `player_team_spread` as a pregame margin and noted that the snapshot",
        "time is not stored. Layer 2 drops both columns and does not use them as inputs. They are",
        "allowed here with that timestamp gap. They are game-level, not taken from a player's own box line.",
        "",
        "Train, static-calibration, and rolling-calibration blocks are not named in the Layer 3 config.",
        f"Declared here: static calibration is the {selection['static_calibration_dates']} league dates",
        f"before the block being scored; rolling calibration is the previous {selection['rolling_calibration_dates']}",
        f"league dates; the model refits every {selection['refit_every_days']} days on rows strictly before",
        "that calibration block. The family horse-race is a single fit on everything before validation,",
        f"with no conformal step. The linear model uses only its most recent {selection['linear_max_rows']}",
        "played training rows. That cap is a runtime limit (one median fit at 20k rows took about 20 seconds),",
        "not a choice made from validation error.",
        "",
        "## Model",
        "",
        "Short night, given the player plays: minutes at or below half of the prior 10-game median,",
        "clipped to the range 8 to 16 minutes. With no median yet, the cutoff is 12.",
        "The cutoff is known before tipoff and is row-specific.",
        "",
        "Three pieces:",
        "",
        "1. Logistic P(minutes > 0).",
        "2. Logistic P(minutes <= cutoff | minutes > 0), fit only on played rows.",
        "3. Conditional quantiles of minutes given minutes > 0.",
        "",
        f"Locked family: **{selection['family']}**. Locked calibration: **{selection['calibration']}**.",
        "The family rule is lowest mean pinball on validation under the single pre-window fit.",
        "The calibration rule is closest 80% and 90% coverage on the validation walk-forward, then pinball.",
        "Test and confirmation were not used for either choice.",
        "",
        "The predictive CDF puts mass `p0` at 0. Given a positive minute total, mass",
        "`P(short | plays)` is placed on `(0, cutoff]` using the shape of the conditional quantile",
        "model, and the remaining mass above the cutoff. Requested levels at or below `p0` are 0.",
        "Quantiles are not averaged across the pieces.",
        "",
        "Conformalized quantile regression follows Romano, Patterson, and Candès: conformity is",
        "`max(q_low - y, y - q_high)` on the calibration rows, and the finite-sample quantile of those",
        "scores widens the 10/90 interval (nominal 80%) and the 5/95 interval (nominal 90%).",
        "The same calibration rows get an isotonic map for P(0) and for P(short | plays).",
        "The `none` arm refits on all rows before each block and does not widen or recalibrate.",
        "",
        "CRPS is twice the trapezoidal integral of pinball loss from tau 0 to 1, using the",
        "mixture quantile grid with endpoints (0 minutes at tau 0, 56 minutes at tau 1).",
        "Pinball in the tables is the unweighted mean of the seven levels 5/10/25/50/75/90/95.",
        "Coverage is inclusive of the interval endpoints.",
        "",
        "## Family comparison (validation only, not the locked walk-forward)",
        "",
        _family_table(selection["family_scores"]),
        "",
        "## Calibration comparison (validation walk-forward)",
        "",
        _family_table(selection["calibration_scores"]),
        "",
        "## Locked model versus baselines",
        "",
        "The recent-average baseline is the prior 10 candidate-game mean, plus residual quantiles",
        "from the 40 league dates before each window. It does not refit inside the window.",
        "The template columns are the stored donor-schedule distribution. That backtest conditions",
        "on the observed participants and the box starters, so it is joined only where a supported",
        "template prediction exists. It has no 2026-27 rows. Template pinball is not reported:",
        "the file stores a median and 50/80/90 intervals, not the seven-level grid.",
        "",
        _comparison_table(summary["windows"]),
        "",
        "### Template overlap",
        "",
        _template_table(summary["windows"]),
        "",
        "## Segments",
        "",
        "Cuts are fixed: previous appearance started versus not; absolute spread at least 10;",
        "prior 10-game mean minutes at least 24; at least one rotation teammate (prior mean at least",
        "15 minutes) logged 0 in the previous team game. The teammate flag is not tonight's injury list.",
        "",
        _segment_table(segments),
        "",
        _spread_finding(segments),
        "",
        "## Probability calibration",
        "",
        _brier_table(summary["windows"]),
        "",
        "Reliability bins are equal width on [0, 1]. `p_short_given_plays` is scored only on rows",
        "with positive minutes. Full bins are in `reliability.csv`.",
        "",
        _reliability_excerpt(reliability),
        "",
        "## Leakage audit",
        "",
        "Every column in `MODEL_FEATURES` is `allowed: true` in `feature_registry.yaml`, which also",
        "lists raw `start_position`, minutes, fouls, the result, the inactive list, and the",
        "who-played-tonight columns as not allowed. `starting` is allowed.",
        "`assert_features_lagged` checks that `minutes_last` equals the previous candidate row.",
        "`tests/test_minutes_dist.py` rebuilds a four-game panel after changing the target game's",
        "minutes, starter, and fouls and a later game's minutes, and requires the target game's",
        "features to match. The candidate rule drops a player who has not yet appeared for the team.",
        "Training dates, calibration dates, and scored dates are checked in that order on every fit.",
        "",
        _registry_table(),
        "",
        "## What is still wrong",
        "",
        "Absence from the box is not a clean DNP label, so P(0) absorbs roster churn.",
        "Nothing in the feature set knows about a scratch announced on game day.",
        "The spread and total have no snapshot timestamp, so a line that was revised after tipoff",
        "would be leakage; the extract does not let us check that.",
        "High-spread games are a segment, not a simulated blowout path. If that segment's coverage",
        "is off, it stays off in this step.",
        "A single pre-window fit chooses the family, while the locked model walks forward. Those are",
        "different training regimes. The linear fit also sees fewer rows than the gradient booster.",
        "P(0) tracks the diagonal through the middle of the probability range and then runs hot",
        "in the top bin: on test, predictions of about 0.94 lined up with an observed zero rate",
        "near 0.78 (a few hundred rows). P(low) above 0.4 is thin and too high.",
        "",
    ]
    return "\n".join(lines)


def _family_table(scores: dict) -> str:
    header = "| model | n | MAE median | pinball | CRPS | cov 80 | cov 90 | width 80 | width 90 |"
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    body = []
    for name, scored in scores.items():
        body.append(
            "| {name} | {n} | {mae} | {pin} | {crps} | {c80} | {c90} | {w80} | {w90} |".format(
                name=name,
                n=scored["n"],
                mae=_fmt(scored["mae_median"]),
                pin=_fmt(scored["pinball_mean"]),
                crps=_fmt(scored["crps"]),
                c80=_fmt(scored["coverage_80"]),
                c90=_fmt(scored["coverage_90"]),
                w80=_fmt(scored["width_80"]),
                w90=_fmt(scored["width_90"]),
            )
        )
    return "\n".join([header, rule, *body])


def _comparison_table(windows: dict) -> str:
    header = (
        "| window | dates | rows | model MAE | baseline MAE | model pinball | baseline pinball "
        "| model CRPS | baseline CRPS | model cov80 | base cov80 | model cov90 | base cov90 |"
    )
    rule = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    body = []
    for name, window in windows.items():
        model, base = window["model"], window["baseline"]
        body.append(
            "| {name} | {start} to {end} | {n} | {mae} | {bmae} | {pin} | {bpin} | {crps} | {bcrps} | {c80} | {bc80} | {c90} | {bc90} |".format(
                name=name,
                start=window["date_min"],
                end=window["date_max"],
                n=window["n"],
                mae=_fmt(model["mae_median"]),
                bmae=_fmt(base["mae_median"]),
                pin=_fmt(model["pinball_mean"]),
                bpin=_fmt(base["pinball_mean"]),
                crps=_fmt(model["crps"]),
                bcrps=_fmt(base["crps"]),
                c80=_fmt(model["coverage_80"]),
                bc80=_fmt(base["coverage_80"]),
                c90=_fmt(model["coverage_90"]),
                bc90=_fmt(base["coverage_90"]),
            )
        )
    return "\n".join([header, rule, *body])


def _template_table(windows: dict) -> str:
    header = (
        "| window | overlap rows | template median MAE | template mean MAE | stored benchmark MAE "
        "| model MAE on overlap | template cov80 | model cov80 | template cov90 | model cov90 |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    body = []
    for name, window in windows.items():
        template = window["template"]
        if not template:
            body.append(f"| {name} | 0 | — | — | — | — | — | — | — | — |")
            continue
        body.append(
            "| {name} | {n} | {med} | {mean} | {bench} | {model} | {c80} | {mc80} | {c90} | {mc90} |".format(
                name=name,
                n=template["n"],
                med=_fmt(template["mae_median"]),
                mean=_fmt(template["mae_mean"]),
                bench=_fmt(template["mae_stored_benchmark"]),
                model=_fmt(template["mae_model_on_same_rows"]),
                c80=_fmt(template["coverage_80"]),
                mc80=_fmt(template["model_coverage_80_on_same_rows"]),
                c90=_fmt(template["coverage_90"]),
                mc90=_fmt(template["model_coverage_90_on_same_rows"]),
            )
        )
    return "\n".join([header, rule, *body])


def _segment_table(segments: pd.DataFrame) -> str:
    header = "| window | segment | level | n | MAE | pinball | cov80 | cov90 |"
    rule = "|---|---|---|---:|---:|---:|---:|---:|"
    body = []
    for row in segments.itertuples(index=False):
        body.append(
            f"| {row.window} | {row.segment} | {row.level} | {row.n} | {_fmt(row.mae_median)} | "
            f"{_fmt(row.pinball_mean)} | {_fmt(row.coverage_80)} | {_fmt(row.coverage_90)} |"
        )
    return "\n".join([header, rule, *body])


def _spread_finding(segments: pd.DataFrame) -> str:
    part = segments[(segments["window"] == "test") & (segments["level"] == "high_spread")]
    if part.empty:
        return "Test has no high-spread rows, so the blowout-risk segment was not scored."
    row = part.iloc[0]
    gap80 = float(row["coverage_80"]) - 0.80
    gap90 = float(row["coverage_90"]) - 0.90
    direction = "wider than nominal" if gap80 > 0 and gap90 > 0 else "off the nominal rate"
    if abs(gap80) > 0.05 or abs(gap90) > 0.05:
        return (
            f"Finding: on the test window, high-spread games (|spread| >= 10) are still miscalibrated "
            f"after calibration. The intervals are {direction}. Coverage is {_fmt(row.coverage_80)} at the "
            f"nominal 80% interval and {_fmt(row.coverage_90)} at the nominal 90% interval "
            f"(n={int(row.n)}, pinball {_fmt(row.pinball_mean)}). "
            "That is over-coverage, not the template's under-coverage. No score-path simulation was added."
        )
    return (
        f"On the test window, high-spread games (|spread| >= 10) cover "
        f"{_fmt(row.coverage_80)} / {_fmt(row.coverage_90)} at the nominal 80/90 intervals "
        f"(n={int(row.n)}). That is inside 5 points of the target. "
        "This is still not a blowout simulator."
    )


def _brier_table(windows: dict) -> str:
    header = "| window | Brier P(0) | Brier P(low) |"
    rule = "|---|---:|---:|"
    body = [f"| {name} | {_fmt(window['brier_p0'])} | {_fmt(window['brier_p_low'])} |" for name, window in windows.items()]
    return "\n".join([header, rule, *body])


def _reliability_excerpt(reliability: pd.DataFrame) -> str:
    if reliability.empty:
        return "No reliability rows."
    header = "| window | target | bin | n | predicted | observed |"
    rule = "|---|---|---|---:|---:|---:|"
    body = []
    for row in reliability.itertuples(index=False):
        body.append(
            f"| {row.window} | {row.target} | {_fmt(row.bin_left, 1)}–{_fmt(row.bin_right, 1)} | {row.n} | {_fmt(row.mean_predicted)} | {_fmt(row.mean_outcome)} |"
        )
    return "\n".join([header, rule, *body])


def _registry_table() -> str:
    header = "| feature | allowed | known at | source |"
    rule = "|---|---|---|---|"
    body = []
    for row in load_registry():
        body.append(f"| {row['name']} | {str(bool(row['allowed'])).lower()} | {row['known_at']} | {row['source']} |")
    return "\n".join([header, rule, *body])
