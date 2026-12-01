# Usage distribution — live game loop

Stage 3 steps chances, score, clock, and substitutions in one path. The
existing possession simulator (`src/simulate.py`) is unchanged and is not
called. Tests use a tiny built-in chance model so they do not need a fitted
usage bundle.

Other simulator layers are not imported. Their packages are also named `src`.
The in-game pull rule is copied here and matches
`02_player_rotation/minutes_gbm/ingame_subs.py`.

The PyMC / usage fit was not refit.

## What the live loop adds

For each draw, and for every chance in lockstep across draws:

- A handler is chosen from the five players on the court. Shares are equal
  and sum to 1.
- The chance is a shot, a turnover, or a free-throw trip.
- A personal foul is charged with declared probability `foul_per_chance`.
- The clock moves in centiseconds. A possession does not cross a period.
  Regulation is 4 × 720 seconds (2880 seconds, 288000 centiseconds).
- Before each possession, a score-blind rotation sets the five on the court.
  With no minute weights, starters are assigned a declared 32 minutes and the
  rest of the roster splits the other 80 player-minutes. Caller weights are
  scaled to the same 240. A player with weight 0 does not play. The announced
  five open the game and close it when those weights leave room. The middle
  goes to whoever has the most minutes left.
- After the chance, `players_to_pull` may sit a starter or a player in foul
  trouble. That override replaces the rotation for the pulled player. The
  replacement is the remaining player with the most assigned minutes. If
  nobody is left, the player stays so the lineup stays at five. Pulled
  players do not rotate straight back in.
- Realized `MIN` is seconds on the court / 60 along this path. The rotation
  changes who is on the court. It does not scale a finished box score.

If the caller does not pass `possession_seconds`, the schedule builder makes
one: possessions are split across the four periods and rescaled so each
period lasts exactly 720 seconds.

Tempo scales how many regulation possessions each team gets around a declared
mean of 100. Both teams share the draw's tempo. The simulator prints
`regulation_possessions_per_team_mean=100`. That mean is not fit.

## Declared foul defaults

These are defaults, not estimates. `fit_foul_per_chance` can average a
caller-supplied table. The unit test uses a synthetic table only. It is not
run on season files.

| Knob | Default | Role |
|---|---|---|
| `foul_per_chance` | 0.08 | Bernoulli foul on a chance, charged to a random defender |
| `shooting_foul_share` | 0.45 | Share of those fouls that become a 2-shot trip |
| `ft_make_prob` | 0.78 | Make probability on each of those free throws |
| `intentional_foul_margin` | 5 | Leading team is ahead by at most this many points |
| `intentional_foul_seconds` | 120 | Only at or under this many seconds left |
| `intentional_foul_period` | 4 | Period is at least this (includes overtime) |

A non-shooting foul still lets the chance resolve as a shot or a turnover.
A shooting foul replaces that chance with the free-throw trip. Intentional
fouls are the same two-shot trip: the trailing team fouls when the leading
team has the ball (offense margin from 1 through 5). A tie is not an
intentional foul.

Other tiny-model rates (`make_prob` 0.48, `turnover_prob` 0.14, three-point
share, block, steal, offensive rebound, assist) are declared the same way.

## Efficiency shock

The only implemented link is a logit shift on the offense that has the ball.
Home shock and away shock are the caller arrays times `home_shock_scale` and
`away_shock_scale`.

```
p_make' = sigmoid(logit(0.48) + shock)
p_tov'  = sigmoid(logit(turnover_prob) - shock)
```

A positive shock raises the make probability and lowers the turnover
probability. Score and margin are outputs. Margin is not a latent inside
the chance.

Priors printed when the simulator runs, and not fit:

- `margin_sd=12.5`
- `total_sd=18`

`calibrate_shock_scales` runs a short search (default 300 draws, 2 steps, not
10,000) on the tiny model so those scales move toward the configured standard
deviations. If the sim is too narrow, the returned scales are larger. The
function does not write them into a config file and does not overwrite the
dataclass default of 1.0. The tiny model is not an NBA calibration. Its shot
noise already has a floor near those priors, so a unit test that checks the
scale response uses targets above that floor.

`apply_mean_shift` fits one additive correction on the shock means from a
pilot. That correction is not a second latent. `simulate_targeted_game` runs
the scale search, a pilot (`pilot_draws`, default 200 in that function; the
config default for a production pilot is 1000), then the full run at
`caller_shock * scale + shift`. The returned dict records priors, scales,
the mean shift, the seed, the overtime flag, and the full-run mean and sd of
margin and total next to the targets.

`simulate_live_game` itself does not nudge the score toward `mean_margin_home`
or `mean_total`. Those arguments are recorded. The targeted wrapper is what
applies the shift.

## Overtime

Overtime is on by default (`include_overtime=True`, `max_overtimes=4`). A draw
that is tied after regulation plays a 5-minute period with the same chance
engine, the same pull rules, and the same foul totals. The period is played
out, then the tie is checked again. Player stat rows are the full game,
including overtime. Regulation points are on the frame attrs
(`regulation_home_pts`, `regulation_away_pts`), and
`ot_point_diff_count` is how many draws' final points differ from regulation.
Home starts each overtime.

## Minutes and the pull rule

Blowout, period >= 4, from this team's margin (positive means leading):

- lead of at least 20, or
- at most 300 seconds left and a lead of at least 15

pulls that team's starters who are on the court. Trailing starters stay.
Foul trouble pulls at 5 personal fouls, or at 4 in periods 1, 2, and 3.
The score-blind rotation runs first. In-game rules override it. This loop
does not scale minutes after the path.

## Public entry points

- `simulate_live_game(...)` — one game, caller-supplied tempos and shocks
- `simulate_targeted_game(...)` — calibrate scales, pilot, mean shift, full run
- `simulate_fixture_game(n_draws, seed)` — two 8-player rosters, no files.
  Does not calibrate. Prints priors and the realized mean and sd. `n_draws`
  may be small.
- `game_totals(player_frame, home_team_id)` — `draw_id`, `home_pts`, `away_pts`
- `write_draws(frame, path)` — parquet with the draw columns
- `calibrate_shock_scales`, `apply_mean_shift`, `players_to_pull`

Draw columns, one row per roster player per draw:

`game_id`, `draw_id`, `player_id`, `team_id`, `PTS`, `FGM`, `FGA`, `3PM`,
`3PA`, `FTM`, `FTA`, `REB`, `AST`, `TOV`, `STL`, `BLK`, `PF`, `MIN`

`PTS` matches `2 * (FGM - 3PM) + 3 * 3PM + FTM`. `REB` is offensive plus
defensive rebounds. Home `team_id` is 1 and away `team_id` is 2.
`MIN` is at least 0 and, with the defaults, at most `48 + 5 * max_overtimes`.

Population standard deviations (`ddof=0`) are what the prints and the
calibration search use.

## Open decisions kept as defaults

- Efficiency shock: logit shift on make probability, and the opposite logit
  shift on turnover probability.
- Overtime: direct simulation with the same engine, not a closed-form adjustment.
- Minutes: a declared 32-minute starter prior, or caller weights, set the
  score-blind rotation. Realized minutes still come from the clock.

## Tests

```bash
.venv/bin/python -m pytest nba_simulator_v2/03_usage_distribution/tests -q
```

Tests do not place a bet, do not use the network, and do not load a season
of play-by-play.
