# Layer 1 stage 1: possessions given a latent game state

This folder samples a regulation possession skeleton conditional on a tempo
the caller already drew. It does not place bets, does not call the network,
and does not refit the saved PyMC pace model.

`PaceModelConfig.use_market_total` stays `False`. `predict_game_pace` is
unchanged. Market columns for this stage live on `PossessionStateConfig`
(`use_market_lines=True` by default) and in `game_feature_frame`. They are
not wired into the fitted sampler.

## Open decision, and the default

Count | tempo, then durations | count and tempo, then rescale to fill the clock.

Tempo is an input. This layer does not sample the tempo shock.

## Unfitted priors

Printed on every call to `sample_possession_counts` (and therefore on
`sample_regulation`). Not estimated from data in this pass.

| Prior | Default | Role |
|---|---|---|
| `sigma_game` | 0.025 | Shared log-count shift is `tempo * sigma_game` for both teams |
| `sigma_eps` | 0.02 | Independent `N(0, sigma_eps)` noise on each team's log count |
| `duration_tempo_scale` | 0.025 | Raw durations use `exp(-tempo * duration_tempo_scale)` |
| `duration_sigma` | 0.02 | Independent log-duration noise before the clock is filled |

The 10-point divisor on `x_abs_spread` and `total_ref` (225) are scales, not
fitted coefficients. Possession counts are rounded, then clipped to 70–130
per team.

## Clock

Regulation is 4 periods × 720 seconds. Durations are stored as integer
centiseconds so the sums are exact: 72000 per team-period and 288000 per
team across regulation. A possession cannot cross a period boundary. The
last possession in a period is the clock-expiry possession and ends at 0.
A raw duration longer than the time remaining is cut to that remainder.
The next period starts at a full 72000 centiseconds.

Possessions that start with strictly less than `end_period_cutoff_s`
(default 36, the same cutoff as `DurationModelConfig`) are not extended
past the buzzer. Spare time on a short clock is added to possessions that
start outside that window.

Period counts are as even as possible. The earliest periods get the
remainder (`split_period_counts`).

## Line labels

Accepted `line_source` values: `pinnacle`, `rotowire`, `proxy_line`.

- A row that already has `devig_total`, `abs_spread`, and a known
  `line_source` is kept. `pinnacle` is only a passthrough.
- Otherwise `devig_total = game_total` and
  `abs_spread = abs(player_team_spread)`, or `home_spread`, or
  `team_spread` if the earlier column is missing. `line_source` is
  `rotowire`. Those Rotowire columns are never labeled `pinnacle`.
- Otherwise the proxy below is used and labeled `proxy_line`.

`game_feature_frame` then builds:

- `x_league = log(league_pace / 100)`, the same column as
  `pace_model._game_features`
- `x_total = log(devig_total / total_ref)` when `use_market_lines` is true
- `x_abs_spread = abs_spread / 10` when `use_market_lines` is true

Missing market fields raise when the flag is on and are omitted when it is
off. Set `use_market_lines=False` to leave the design at `x_league` only.
That flag does not change `PaceModelConfig.use_market_total`.

## Proxy line

Duplicated here so this package does not import the stage-0 de-vig.
Team-games with `game_date` strictly before the target date only. The
current game's points are not used. `k = 10`.

```text
team_net = sum(points_for - points_against) / (n + 10)
league_ppg = mean team points before the date, else 112.0
team_pf = (sum(points_for) + 10 * league_ppg) / (n + 10)
mean_margin_home = home_net - away_net
spread_home = -mean_margin_home
abs_spread = abs(spread_home)
devig_total = home_pf + away_pf
```

A team with no prior games has `n = 0`, `net = 0`, and `team_pf = league_ppg`.
Pass history as `team_games` (`team_id`, `game_date`, `points_for`,
`points_against`; `team_points` / `opponent_points` are accepted). If that
frame is omitted, earlier rows of `games` that carry `home_points` and
`away_points` are the history.

## API

```python
attach_market_lines(games, team_games=None, config=None) -> DataFrame
game_feature_frame(games, config=None) -> DataFrame

sample_possession_counts(mean_possessions, tempo, sigma_game, n_draws, seed) -> ndarray
draw_durations(count, tempo, period_seconds, seed) -> ndarray
reconcile_clock(durations_by_period, period_centiseconds=72000) -> ndarray
sample_regulation(mean_home, mean_away, tempo, seed, config, *, line_source=None) -> dict
```

`sample_possession_counts` returns integer counts shaped `(n_draws, 2)` in
home, away order. `draw_durations` returns positive seconds and does not
fill the clock. `reconcile_clock` returns int64 centiseconds.
`sample_regulation` returns one joint draw:

- `home_possessions`, `away_possessions`: regulation counts
- `durations_cs`: int64 centiseconds, home periods 1–4 then away periods 1–4
- `period`: period index 1–4, aligned with `durations_cs`
- `side`: `"home"` or `"away"`
- `line_source`: passthrough, or `None` if the caller did not set one

Checks, also importable from `l1env.reconcile_clock`:

- `check_possession_total_moments` — Monte Carlo mean and population sd
  (`ddof=0`) of home+away rounded counts versus the analytic lognormal.
  Default band: relative error under 0.01 on the mean and 0.05 on the sd,
  at 4000 draws. Rounding and Monte Carlo error sit inside that band. The
  analytic moment ignores the 70/130 clip, so the check rejects a design
  that hits either wall.
- `check_clock_filled` — each period sums to 72000 integer centiseconds.
- `check_no_period_crossing` — no possession runs past its period.
- `check_clock_expiry_cut` — a raw 1000s possession after two 100s
  possessions is cut to the 52000 centiseconds left, and the next period
  is a fresh 72000.
- `check_regulation_sample` — both teams in a `sample_regulation` draw.

## What this pass does not do

No production Bayesian refit, no PyMC / NUTS run, and no re-estimate of the
pace or duration models. The covariate path is exercised on synthetic
designs. `sigma_game` and `sigma_eps` stay at the unfitted defaults above.

## Tests

From the repo root:

```bash
.venv/bin/python -m pytest nba_simulator_v2/01_game_enviroment/tests -q
```

`tests/conftest.py` puts this layer on `sys.path` so `l1env` imports.
