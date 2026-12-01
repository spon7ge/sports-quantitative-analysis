# Player rotation, stage 2

Pregame minute targets and the in-game substitution rules a later stage will
apply on a simulated path. This stage does not place bets, does not retrain
LightGBM, and does not scale a drawn template for the final score.

`simulate_rotation` is unchanged. Its signature is the same, including
`available_player_ids` and `starting_five`. New callers that already have an
availability list use `src.availability_gate.rotation_call_from_availability`
or `simulate_gated_rotation`. Those helpers only build the call.

## Market means versus a sampled margin

Minute targets read the market line as a point estimate: the player's team
American `spread`, the `game_total`, and a `line_source` of `pinnacle`,
`rotowire`, or `proxy_line`. `minute_target_distribution` writes `spread`,
`abs_spread`, and `game_total` on a copy of the feature row from those means,
then calls the existing quantile predictor when a model object is passed in.

Do not feed a sampled margin or a sampled total into that model. A number on
the feature row before the call is not the market input. Historical gamelog
spread and total are Rotowire. Label those outputs `rotowire`. Do not label
them `pinnacle`.

## Oracle availability versus a report

`availability_source="oracle_availability"` means the available set is the
players who appear in the realized box score. Offline history uses that
definition because there is no inactive list. A box row is not a pregame
report.

`availability_source="report"` means the caller passed an explicit pregame
list. One result carries one label. The two sources are not mixed in one dict.

A live slate passes `active_roster` from `fetch_active_roster`. That call is
`PlayerIndex` with `active_nullable="1"` for the season. The available set is
that team's active players. Rotowire `Out` and `OFS` are removed. A questionable
player stays. Someone who played earlier this season and is no longer active
is not eligible, so his minutes are not in the 240. The same endpoint is the
current roster, not a past date, so a historical backtest leaves `active_roster`
unset and still uses box-score appearances.

`rotation_inputs` matches Rotowire names to the active roster, or to box-score
names when no roster is passed, with `name_key`.
The key drops accents and a trailing generational suffix: `Jr`, `Sr`,
`Junior`, `Senior`, and roman numerals `II` through `X`. "Derrick Jones" and
"Derrick Jones Jr." are one player. "Jrue Holiday" is unchanged, because the
suffix has to be the last word. If two different player ids on the team
collapse to the same key, the roster is rejected instead of picking one.

Out players, the roster minus the available set, get a minute target of 0 and
`P(DNP)=1`. They are removed from `available_player_ids` before template
selection. `simulate_rotation` already ignores anyone outside that list.

## Coach rotation

`coach_rotation` runs after the quantile draw and before the scale to 240.
The five announced starters stay. The next five players are the highest
remaining targets, with a tie broken by the smaller player id. Everyone else
is set to 0, so a positive median on the 11th man does not take a share of
the 240. A team with fewer than 10 available players is left as it is.

The size is `COACH_ROTATION_SIZE` (10). In the local box scores for 2024-25,
2025-26, and 2026-27, 5,492 team-games, the median count of players with 5 or
more minutes is 10 in every pregame-spread band. Nights under 5 minutes are
mostly players whose prior 10 games already averaged under 12 minutes, not
foul trouble and not starters. The 10 is declared from that count. It is not
fit to a prop result.

## Score-blind template

`simulate_rotation` draws a historical template. The draw does not see the
score. Blowout scaling is not baked into the template, and this stage does not
multiply minutes after the draw.

## In-game rules and precedence

`minutes_gbm.ingame_subs.players_to_pull` is a pure function. Stage 3 will
call it on the simulated path. When a rule matches, it overrides the template
for the pulled players. This stage does not run the possession loop.

Rules run in this order:

1. Blowout, leading team only. In period 4 or later, a lead of at least 20
   points, or a lead of at least 15 with 300 seconds or fewer left, pulls the
   starters who are on the court. `margin` is from this team's perspective.
   Positive means leading. Trailing starters stay. The bench is not pulled for
   the blowout.
2. Foul trouble. A player on the court with at least 5 personal fouls is
   pulled. In periods 1, 2, and 3, 4 personal fouls is enough. Four fouls in
   the fourth quarter do not pull unless the player also reaches 5.

The returned ids are sorted and unique. A player who matches both rules is
listed once.

The blowout thresholds are the declared garbage constants in
`minutes_gbm.config`: `GARBAGE_MARGIN=20`, `GARBAGE_LATE_MARGIN=15`,
`GARBAGE_LATE_SECONDS=300`. They were not refit. Foul-trouble counts are
declared the same way. `pregame_config.DEFAULT_SUB_CONFIG` holds those
defaults. The historical garbage-time label in `minutes_gbm.blowout` remains
fourth-quarter only; the pull rule uses period >= 4 so overtime is included.

## Open decision

Minute targets come from the market line (spread and total). Realized minutes
come from in-game rules, which Stage 3 will apply on the simulated path. This
stage does not scale the template after the fact for blowouts.

That sentence is `pregame_config.OPEN_DECISION_DEFAULT`.

## DNP and early exit

An out player has `p_dnp=1` and all quantiles at 0, and the quantile model is
not called.

For an available player, `p_dnp` is the caller's input when they pass one.
Otherwise it is 0 when q10 is positive. When q10 is 0, the caller can pass the
probability mass, or pass `p_dnp_floor` to use that floor. The config value
`P_DNP_FLOOR` is `None` and is not applied unless the caller passes it. There
is no fitted DNP model in this stage.

The q10 and q25 quantiles are the early-exit component of the LightGBM
distribution. No second adjustment is added. `minutes_dist` already models a
zero atom (`p0`) and a short night inside
`minutes_dist.distribution.mixture_quantiles`. This stage records `p0` as the
same number as `p_dnp` and does not refit or apply that mixture. The older
`minutes_dist/README.md` still describes that distribution.

## Checks

`minutes_gbm.calibration_checks.synthetic_same_distribution_check` draws
outcomes from the same piecewise-linear distribution the quantiles describe, then
computes PIT and 50 percent interval coverage. Near-nominal coverage checks the
calculator. It is not calibration on NBA box scores, and it is not a full-history
score of the minutes model.

`src.lineup_vs_box.lineup_box_gap` calls `src.reconstruct._reconcile` on the
frames it is given and reports each player's gap in seconds (reconstructed
minus official box) and the max absolute gap. The unit test uses an in-memory
fixture. It does not load a season of play-by-play or lineup tables.
