# Pregame minutes distribution

Marginal minutes for a player-game, for pregame props. This is not a betting edge.
Joint lineups, play-by-play substitutions, and score-path simulation are out of scope.

## Data used

Local silver regular-season player gamelogs, seasons 2019-20 through 2026-27
(`data/silver/nba/<season>/regular_season/player_gamelogs.parquet`).
Template comparison uses `nba_simulator_v2/03_player_rotation/artifacts/backtest/players.parquet`.
LLMQuant Data was not used: the available market tools do not cover NBA player-games.
Candidate panel: 266774 rows, share with minutes above 0 = 0.661.

## Decisions where the repo and the task disagree

Layer 3 `config.yaml` names validation as 2022-23 through 2024-25 and test as 2025-26.
It calls 2026-27 `partial_season`. `reports/feature_selection.md` is the place that uses that
partial season as the confirmation window. Layer 2 instead confirms on 2024-25 and selects
on 2022-23 plus 2023-24. This run follows the Layer 3 trio: tune on validation, then score
test and confirmation once.

The box extract has essentially no DNP rows (the Layer 3 audit counts 21 explicit 0:00 rows,
and says a missing row is not an official DNP). There is no historical inactive list.
The prediction set is therefore every player who appeared for that team in one of the previous
10 team games. A player with no box row in the target game is labeled 0 minutes. That label
mixes scratches, injuries, rest, and roster churn. Players whose first game for a team is
the target game are not scored, because they were not identifiable before tipoff.

The current-game starter flag is not used. Announced lineups are not in the historical extract.
Rotowire snapshots start on 2026-10-25 and are not model inputs. Late scratches and starter
changes are an unmodeled risk. Role segments use the previous appearance's starter flag.

`player_team_spread` and `game_total` are included because the task asks for a pregame line.
Layer 3 already treated `player_team_spread` as a pregame margin and noted that the snapshot
time is not stored. Layer 2 drops both columns and does not use them as inputs. They are
allowed here with that timestamp gap. They are game-level, not taken from a player's own box line.

Train, static-calibration, and rolling-calibration blocks are not named in the Layer 3 config.
Declared here: static calibration is the 40 league dates
before the block being scored; rolling calibration is the previous 30
league dates; the model refits every 14 days on rows strictly before
that calibration block. The family horse-race is a single fit on everything before validation,
with no conformal step. The linear model uses only its most recent 8000
played training rows. That cap is a runtime limit (one median fit at 20k rows took about 20 seconds),
not a choice made from validation error.

## Model

Short night, given the player plays: minutes at or below half of the prior 10-game median,
clipped to the range 8 to 16 minutes. With no median yet, the cutoff is 12.
The cutoff is known before tipoff and is row-specific.

Three pieces:

1. Logistic P(minutes > 0).
2. Logistic P(minutes <= cutoff | minutes > 0), fit only on played rows.
3. Conditional quantiles of minutes given minutes > 0.

Locked family: **lightgbm**. Locked calibration: **rolling**.
The family rule is lowest mean pinball on validation under the single pre-window fit.
The calibration rule is closest 80% and 90% coverage on the validation walk-forward, then pinball.
Test and confirmation were not used for either choice.

The predictive CDF puts mass `p0` at 0. Given a positive minute total, mass
`P(short | plays)` is placed on `(0, cutoff]` using the shape of the conditional quantile
model, and the remaining mass above the cutoff. Requested levels at or below `p0` are 0.
Quantiles are not averaged across the pieces.

Conformalized quantile regression follows Romano, Patterson, and Candès: conformity is
`max(q_low - y, y - q_high)` on the calibration rows, and the finite-sample quantile of those
scores widens the 10/90 interval (nominal 80%) and the 5/95 interval (nominal 90%).
The same calibration rows get an isotonic map for P(0) and for P(short | plays).
The `none` arm refits on all rows before each block and does not widen or recalibrate.

CRPS is twice the trapezoidal integral of pinball loss from tau 0 to 1, using the
mixture quantile grid with endpoints (0 minutes at tau 0, 56 minutes at tau 1).
Pinball in the tables is the unweighted mean of the seven levels 5/10/25/50/75/90/95.
Coverage is inclusive of the interval endpoints.

## Family comparison (validation only, not the locked walk-forward)

| model | n | MAE median | pinball | CRPS | cov 80 | cov 90 | width 80 | width 90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lightgbm | 116854 | 5.847 | 1.734 | 4.094 | 0.850 | 0.928 | 18.590 | 25.105 |
| linear | 116854 | 5.931 | 1.754 | 4.146 | 0.866 | 0.937 | 19.367 | 26.053 |

## Calibration comparison (validation walk-forward)

| model | n | MAE median | pinball | CRPS | cov 80 | cov 90 | width 80 | width 90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 116854 | 5.848 | 1.731 | 4.089 | 0.854 | 0.931 | 18.750 | 25.386 |
| static | 116854 | 5.861 | 1.733 | 4.102 | 0.859 | 0.940 | 19.257 | 27.823 |
| rolling | 116854 | 5.874 | 1.733 | 4.101 | 0.848 | 0.935 | 18.283 | 26.540 |

## Locked model versus baselines

The recent-average baseline is the prior 10 candidate-game mean, plus residual quantiles
from the 40 league dates before each window. It does not refit inside the window.
The template columns are the stored donor-schedule distribution. That backtest conditions
on the observed participants and the box starters, so it is joined only where a supported
template prediction exists. It has no 2026-27 rows. Template pinball is not reported:
the file stores a median and 50/80/90 intervals, not the seven-level grid.

| window | dates | rows | model MAE | baseline MAE | model pinball | baseline pinball | model CRPS | baseline CRPS | model cov80 | base cov80 | model cov90 | base cov90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 2022-10-18 to 2025-04-13 | 116854 | 5.874 | 7.333 | 1.733 | 2.177 | 4.101 | 5.166 | 0.848 | 0.811 | 0.935 | 0.910 |
| test | 2025-10-21 to 2026-04-12 | 39338 | 6.029 | 7.513 | 1.759 | 2.191 | 4.179 | 5.237 | 0.863 | 0.828 | 0.942 | 0.925 |
| confirmation | 2026-10-20 to 2026-11-14 | 7359 | 6.277 | 8.099 | 1.789 | 2.287 | 4.293 | 5.553 | 0.886 | 0.780 | 0.949 | 0.904 |

### Template overlap

| window | overlap rows | template median MAE | template mean MAE | stored benchmark MAE | model MAE on overlap | template cov80 | model cov80 | template cov90 | model cov90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 71513 | 5.113 | 4.959 | 5.176 | 6.480 | 0.489 | 0.811 | 0.523 | 0.914 |
| test | 23935 | 5.146 | 4.975 | 5.086 | 6.449 | 0.496 | 0.831 | 0.533 | 0.926 |
| confirmation | 0 | — | — | — | — | — | — | — | — |

## Segments

Cuts are fixed: previous appearance started versus not; absolute spread at least 10;
prior 10-game mean minutes at least 24; at least one rotation teammate (prior mean at least
15 minutes) logged 0 in the previous team game. The teammate flag is not tonight's injury list.

| window | segment | level | n | MAE | pinball | cov80 | cov90 |
|---|---|---|---:|---:|---:|---:|---:|
| validation | segment_role | prev_starter | 46031 | 7.366 | 2.177 | 0.807 | 0.923 |
| validation | segment_role | prev_bench | 70823 | 4.904 | 1.444 | 0.875 | 0.943 |
| validation | segment_spread | low_spread | 91563 | 5.768 | 1.703 | 0.853 | 0.936 |
| validation | segment_spread | high_spread | 23328 | 6.341 | 1.864 | 0.827 | 0.929 |
| validation | segment_spread | spread_unknown | 1963 | 5.276 | 1.569 | 0.882 | 0.950 |
| validation | segment_minutes | low_minutes | 85779 | 5.576 | 1.620 | 0.871 | 0.942 |
| validation | segment_minutes | high_minutes | 30782 | 6.694 | 2.047 | 0.782 | 0.916 |
| validation | segment_minutes | minutes_unknown | 293 | 6.913 | 1.794 | 0.939 | 0.980 |
| validation | segment_teammates | teammates_none | 40903 | 5.017 | 1.554 | 0.848 | 0.936 |
| validation | segment_teammates | teammates_out | 75951 | 6.335 | 1.829 | 0.848 | 0.935 |
| test | segment_role | prev_bench | 23362 | 5.330 | 1.538 | 0.876 | 0.942 |
| test | segment_role | prev_starter | 15976 | 7.051 | 2.082 | 0.845 | 0.941 |
| test | segment_spread | low_spread | 27890 | 5.929 | 1.733 | 0.863 | 0.942 |
| test | segment_spread | high_spread | 10409 | 6.382 | 1.851 | 0.858 | 0.938 |
| test | segment_spread | spread_unknown | 1039 | 5.162 | 1.528 | 0.920 | 0.976 |
| test | segment_minutes | low_minutes | 29491 | 5.890 | 1.686 | 0.881 | 0.945 |
| test | segment_minutes | high_minutes | 9743 | 6.432 | 1.977 | 0.809 | 0.932 |
| test | segment_minutes | minutes_unknown | 104 | 7.720 | 2.098 | 0.885 | 0.942 |
| test | segment_teammates | teammates_out | 25939 | 6.434 | 1.846 | 0.863 | 0.940 |
| test | segment_teammates | teammates_none | 13399 | 5.245 | 1.591 | 0.863 | 0.944 |
| confirmation | segment_role | prev_bench | 4557 | 5.038 | 1.444 | 0.905 | 0.954 |
| confirmation | segment_role | prev_starter | 2802 | 8.292 | 2.351 | 0.853 | 0.941 |
| confirmation | segment_spread | low_spread | 5551 | 6.290 | 1.781 | 0.885 | 0.951 |
| confirmation | segment_spread | high_spread | 1466 | 6.543 | 1.884 | 0.876 | 0.935 |
| confirmation | segment_spread | spread_unknown | 342 | 4.928 | 1.512 | 0.933 | 0.980 |
| confirmation | segment_minutes | low_minutes | 6160 | 6.153 | 1.737 | 0.895 | 0.950 |
| confirmation | segment_minutes | high_minutes | 1143 | 6.941 | 2.068 | 0.832 | 0.944 |
| confirmation | segment_minutes | minutes_unknown | 56 | 6.397 | 1.804 | 0.911 | 0.929 |
| confirmation | segment_teammates | teammates_out | 5227 | 6.649 | 1.881 | 0.887 | 0.947 |
| confirmation | segment_teammates | teammates_none | 2132 | 5.366 | 1.565 | 0.883 | 0.953 |

Finding: on the test window, high-spread games (|spread| >= 10) are still miscalibrated after calibration. The intervals are wider than nominal. Coverage is 0.858 at the nominal 80% interval and 0.938 at the nominal 90% interval (n=10409, pinball 1.851). That is over-coverage, not the template's under-coverage. No score-path simulation was added.

## Probability calibration

| window | Brier P(0) | Brier P(low) |
|---|---:|---:|
| validation | 0.142 | 0.072 |
| test | 0.145 | 0.070 |
| confirmation | 0.177 | 0.066 |

Reliability bins are equal width on [0, 1]. `p_short_given_plays` is scored only on rows
with positive minutes. Full bins are in `reliability.csv`.

| window | target | bin | n | predicted | observed |
|---|---|---|---:|---:|---:|
| validation | p0 | 0.0–0.1 | 44842 | 0.059 | 0.065 |
| validation | p0 | 0.1–0.2 | 12731 | 0.139 | 0.146 |
| validation | p0 | 0.2–0.3 | 5791 | 0.245 | 0.244 |
| validation | p0 | 0.3–0.4 | 4664 | 0.351 | 0.372 |
| validation | p0 | 0.4–0.5 | 7232 | 0.451 | 0.457 |
| validation | p0 | 0.5–0.6 | 8469 | 0.543 | 0.538 |
| validation | p0 | 0.6–0.7 | 11313 | 0.650 | 0.649 |
| validation | p0 | 0.7–0.8 | 12632 | 0.756 | 0.768 |
| validation | p0 | 0.8–0.9 | 8781 | 0.831 | 0.798 |
| validation | p0 | 0.9–1.0 | 399 | 0.967 | 0.722 |
| validation | p_low | 0.0–0.1 | 77271 | 0.030 | 0.033 |
| validation | p_low | 0.1–0.2 | 23299 | 0.144 | 0.149 |
| validation | p_low | 0.2–0.3 | 10940 | 0.244 | 0.236 |
| validation | p_low | 0.3–0.4 | 4290 | 0.339 | 0.289 |
| validation | p_low | 0.4–0.5 | 840 | 0.436 | 0.335 |
| validation | p_low | 0.5–0.6 | 170 | 0.538 | 0.324 |
| validation | p_low | 0.6–0.7 | 33 | 0.625 | 0.273 |
| validation | p_low | 0.7–0.8 | 11 | 0.728 | 0.455 |
| validation | p_short_given_plays | 0.0–0.1 | 54142 | 0.028 | 0.030 |
| validation | p_short_given_plays | 0.1–0.2 | 7166 | 0.138 | 0.138 |
| validation | p_short_given_plays | 0.2–0.3 | 3536 | 0.250 | 0.256 |
| validation | p_short_given_plays | 0.3–0.4 | 2653 | 0.348 | 0.350 |
| validation | p_short_given_plays | 0.4–0.5 | 1930 | 0.451 | 0.453 |
| validation | p_short_given_plays | 0.5–0.6 | 2225 | 0.558 | 0.568 |
| validation | p_short_given_plays | 0.6–0.7 | 1892 | 0.647 | 0.647 |
| validation | p_short_given_plays | 0.7–0.8 | 2332 | 0.744 | 0.719 |
| validation | p_short_given_plays | 0.8–0.9 | 654 | 0.833 | 0.780 |
| validation | p_short_given_plays | 0.9–1.0 | 227 | 0.960 | 0.797 |
| test | p0 | 0.0–0.1 | 12689 | 0.059 | 0.063 |
| test | p0 | 0.1–0.2 | 6592 | 0.136 | 0.138 |
| test | p0 | 0.2–0.3 | 2199 | 0.247 | 0.254 |
| test | p0 | 0.3–0.4 | 1664 | 0.344 | 0.354 |
| test | p0 | 0.4–0.5 | 3218 | 0.454 | 0.443 |
| test | p0 | 0.5–0.6 | 3890 | 0.552 | 0.549 |
| test | p0 | 0.6–0.7 | 2531 | 0.648 | 0.657 |
| test | p0 | 0.7–0.8 | 3982 | 0.764 | 0.791 |
| test | p0 | 0.8–0.9 | 2210 | 0.845 | 0.814 |
| test | p0 | 0.9–1.0 | 363 | 0.936 | 0.777 |
| test | p_low | 0.0–0.1 | 27593 | 0.032 | 0.032 |
| test | p_low | 0.1–0.2 | 6090 | 0.144 | 0.149 |
| test | p_low | 0.2–0.3 | 3686 | 0.248 | 0.259 |
| test | p_low | 0.3–0.4 | 1660 | 0.340 | 0.305 |
| test | p_low | 0.4–0.5 | 272 | 0.433 | 0.327 |
| test | p_low | 0.5–0.6 | 33 | 0.541 | 0.424 |
| test | p_low | 0.6–0.7 | 3 | 0.648 | 0.000 |
| test | p_low | 0.7–0.8 | 1 | 0.731 | 1.000 |
| test | p_short_given_plays | 0.0–0.1 | 18425 | 0.030 | 0.031 |
| test | p_short_given_plays | 0.1–0.2 | 2316 | 0.130 | 0.121 |
| test | p_short_given_plays | 0.2–0.3 | 1267 | 0.238 | 0.248 |
| test | p_short_given_plays | 0.3–0.4 | 865 | 0.348 | 0.357 |
| test | p_short_given_plays | 0.4–0.5 | 752 | 0.444 | 0.440 |
| test | p_short_given_plays | 0.5–0.6 | 811 | 0.566 | 0.577 |
| test | p_short_given_plays | 0.6–0.7 | 923 | 0.642 | 0.661 |
| test | p_short_given_plays | 0.7–0.8 | 521 | 0.742 | 0.714 |
| test | p_short_given_plays | 0.8–0.9 | 140 | 0.825 | 0.729 |
| test | p_short_given_plays | 0.9–1.0 | 8 | 0.994 | 0.625 |
| confirmation | p0 | 0.0–0.1 | 914 | 0.073 | 0.082 |
| confirmation | p0 | 0.1–0.2 | 1455 | 0.138 | 0.124 |
| confirmation | p0 | 0.2–0.3 | 598 | 0.247 | 0.304 |
| confirmation | p0 | 0.3–0.4 | 398 | 0.361 | 0.445 |
| confirmation | p0 | 0.4–0.5 | 662 | 0.450 | 0.520 |
| confirmation | p0 | 0.5–0.6 | 415 | 0.530 | 0.612 |
| confirmation | p0 | 0.6–0.7 | 985 | 0.647 | 0.626 |
| confirmation | p0 | 0.7–0.8 | 936 | 0.751 | 0.814 |
| confirmation | p0 | 0.8–0.9 | 837 | 0.829 | 0.749 |
| confirmation | p0 | 0.9–1.0 | 159 | 0.998 | 0.730 |
| confirmation | p_low | 0.0–0.1 | 5286 | 0.033 | 0.037 |
| confirmation | p_low | 0.1–0.2 | 1231 | 0.141 | 0.128 |
| confirmation | p_low | 0.2–0.3 | 547 | 0.240 | 0.236 |
| confirmation | p_low | 0.3–0.4 | 221 | 0.344 | 0.276 |
| confirmation | p_low | 0.4–0.5 | 58 | 0.429 | 0.397 |
| confirmation | p_low | 0.5–0.6 | 9 | 0.520 | 0.222 |
| confirmation | p_low | 0.6–0.7 | 7 | 0.636 | 0.429 |
| confirmation | p_short_given_plays | 0.0–0.1 | 2594 | 0.030 | 0.035 |
| confirmation | p_short_given_plays | 0.1–0.2 | 571 | 0.125 | 0.121 |
| confirmation | p_short_given_plays | 0.2–0.3 | 217 | 0.242 | 0.254 |
| confirmation | p_short_given_plays | 0.3–0.4 | 159 | 0.345 | 0.371 |
| confirmation | p_short_given_plays | 0.4–0.5 | 77 | 0.419 | 0.416 |
| confirmation | p_short_given_plays | 0.5–0.6 | 119 | 0.540 | 0.597 |
| confirmation | p_short_given_plays | 0.6–0.7 | 153 | 0.663 | 0.654 |
| confirmation | p_short_given_plays | 0.7–0.8 | 127 | 0.741 | 0.732 |
| confirmation | p_short_given_plays | 0.9–1.0 | 8 | 0.988 | 0.625 |

## Leakage audit

Every column in `MODEL_FEATURES` is `allowed: true` in `feature_registry.yaml`, which also
lists the current-game starter, minutes, fouls, result, and inactive list as not allowed.
`assert_features_lagged` checks that `minutes_last` equals the previous candidate row.
`tests/test_minutes_dist.py` rebuilds a four-game panel after changing the target game's
minutes, starter, and fouls and a later game's minutes, and requires the target game's
features to match. The candidate rule drops a player who has not yet appeared for the team.
Training dates, calibration dates, and scored dates are checked in that order on every fit.

| feature | allowed | known at | source |
|---|---|---|---|
| minutes_last | true | after the player's previous candidate game, before this tipoff | candidate-panel minutes, previous row for this player |
| minutes_last_played | true | after that appearance's game, before this tipoff | box score minutes of the player's previous appearance |
| roll_mean_5 | true | before this tipoff | mean of the previous 5 candidate-panel minute outcomes, zeros included |
| roll_mean_10 | true | before this tipoff | mean of the previous 10 candidate-panel minute outcomes, zeros included |
| roll_mean_20 | true | before this tipoff | mean of the previous 20 candidate-panel minute outcomes, zeros included |
| roll_median_10 | true | before this tipoff | median of the previous 10 candidate-panel minute outcomes |
| roll_std_10 | true | before this tipoff | standard deviation of the previous 10 candidate-panel minute outcomes |
| minutes_trend | true | before this tipoff | roll_mean_5 minus roll_mean_20 |
| prev_starter | true | after that appearance's game, before this tipoff | box start_position of the player's previous appearance |
| starter_rate_l10 | true | before this tipoff | share of the previous 10 appearances with a non-blank start_position |
| days_rest | true | schedule plus the previous game's date | days since this player's previous candidate game, capped at 7 |
| team_days_rest | true | schedule release | days since this team's previous game, capped at 7 |
| is_b2b | true | schedule release | team played yesterday (uncapped rest of 1 day or less) |
| is_home | true | schedule release | team matchup text contains "vs" |
| abs_spread | true | market line; the repo does not store a snapshot timestamp | absolute value of box player_team_spread |
| game_total | true | market total; the repo does not store a snapshot timestamp | box game_total |
| spread_missing | true | same as abs_spread | indicator that player_team_spread is missing |
| foul_rate_l10 | true | after the previous appearance, before this tipoff | personal fouls per minute over the previous 10 appearances |
| foul_rate_season | true | before this tipoff; blank until the player's second game of the season | personal fouls per minute over earlier appearances in the same season |
| vacated_minutes_last | true | after the previous team game, before this tipoff | sum of prior 10-game minute means for rotation teammates who logged 0 in the previous team game |
| teammates_out_last | true | after the previous team game, before this tipoff | count of those rotation teammates |
| played_rate_l10 | true | before this tipoff | share of the previous 10 candidate games with minutes above 0 |
| short_threshold | true | before this tipoff | half the prior 10-game median minutes, clipped to [8, 16], else 12 |
| start_position | false | not available as a historical pregame field; Rotowire snapshots start 2026-10-25 | target-game box start_position |
| minutes | false | after the game | target-game box minutes |
| pf | false | during or after the game | target-game personal fouls |
| plus_minus | false | after the game | target-game box plus_minus |
| wl | false | after the game | target-game win/loss |
| tonight_inactive_list | false | unavailable for historical games | not present in the repo |

## What is still wrong

Absence from the box is not a clean DNP label, so P(0) absorbs roster churn.
Nothing in the feature set knows about a scratch announced on game day.
The spread and total have no snapshot timestamp, so a line that was revised after tipoff
would be leakage; the extract does not let us check that.
High-spread games are a segment, not a simulated blowout path. If that segment's coverage
is off, it stays off in this step.
A single pre-window fit chooses the family, while the locked model walks forward. Those are
different training regimes. The linear fit also sees fewer rows than the gradient booster.
P(0) tracks the diagonal through the middle of the probability range and then runs hot
in the top bin: on test, predictions of about 0.94 lined up with an observed zero rate
near 0.78 (a few hundred rows). P(low) above 0.4 is thin and too high.
