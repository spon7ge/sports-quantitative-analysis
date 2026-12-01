# Stage 0 — game state

Turn one pregame market into a home margin and a game total, then draw the
uncalibrated latent shocks that later stages condition on. This folder does
not place bets, does not call a sportsbook, and does not scrape odds.

Run the tests from the repo root:

```bash
.venv/bin/python -m pytest nba_simulator_v2/00_game_state/tests -q
```

Run the sd check from this directory (the folder name is not a Python identifier):

```bash
cd nba_simulator_v2/00_game_state
../../.venv/bin/python -m refit_sds
```

`market_targets` and `refit_sds` both print the sds in use:

```text
margin_sd=12.5
total_sd=18
```

## Public API

With this directory on `PYTHONPATH` (pytest does that):

```python
from snapshots import market_targets
from latent import sample_latent
from proxy_line import build_proxy_line
from models import MarketTargets
```

- `market_targets(snapshots, decision_ts, config) -> MarketTargets`
- `sample_latent(targets, n, seed, tempo_scale=1.0, home_shock_scale=1.0, away_shock_scale=1.0) -> DataFrame`
- `build_proxy_line(team_games, game_id, game_date, home_team_id, away_team_id) -> MarketTargets`
- `MarketTargets` — frozen dataclass

`MarketTargets.line_source` is one of `pinnacle`, `rotowire`, `proxy_line`.
`market_targets` only returns `pinnacle`. `build_proxy_line` only returns
`proxy_line`. A Rotowire number is not a Pinnacle close and is not a proxy.
Layer 2 minutes were trained on silver columns `game_total` and
`player_team_spread`, which `src/pipeline/silver/rotowire.py` fills from
Rotowire closes. This stage does not read that table and will not relabel
those columns.

## Sign convention

American home spread: negative means the home team is favored.
`spread_home = -3.5` means the home team must win by more than 3.5 to cover.

`mean_margin_home` is `E[home_score - away_score]`.

## De-vig

American odds to decimal: odds below 0 become `1 + 100/abs(odds)`; odds above 0
become `1 + odds/100`. Raw implied probability is `1/decimal`. A missing side
raises `MissingPriceError`. No price is filled in.

Default method, `devig_method: proportional`:

```text
p_i = raw_i / (raw_home + raw_away)
```

`-110/-110` is exactly `0.5` and `0.5`. `-150/+130` uses raw `0.6` and `1/2.3`.

`devig_method: shin` is the two-outcome Shin model. With raw inverse odds
`q_i`, `Q = q_1 + q_2`, and `c_i = q_i^2 / Q`, the insider weight `z` solves

```text
sqrt(z^2 + 4(1-z) c_1) + sqrt(z^2 + 4(1-z) c_2) = 2
```

and `p_i = (sqrt(z^2 + 4(1-z) c_i) - z) / (2(1-z))`. The worked case
`-150/+100` is `0.55` and `0.45` (algebra is in `tests/test_devig.py`).

## Shift

`margin_sd` and `total_sd` are priors: **12.5** and **18**. They are not fit
from Rotowire or from invented history.

```text
mean_margin_home = -spread_home + margin_sd * Phi^{-1}(p_home_cover)
mean_total       = total_line   + total_sd  * Phi^{-1}(p_over)
```

When the de-vigged probability is 0.5, the inverse normal is 0, so
`mean_margin_home = -spread_home` and `mean_total = total_line`.
`margin_shifted` / `total_shifted` are true only when that probability is not 0.5.

## Two-way, no push

`two_way_no_push: true` is required. An integer spread can push at the book
(home -3 wins by exactly 3). This stage does not put probability on that push.
The two American prices are de-vigged into a pair that sums to 1. Turning the
flag off raises.

## Snapshot rule

`snapshot_rule: latest_at_or_before_decision`.

Eligible rows have `snapshot_ts <= decision_ts`. Pinnacle is selected when
any of its rows is eligible, even if a Rotowire row is later. When no Pinnacle
row is eligible, `fallback_book: rotowire` selects the latest `book == "rotowire"`
row and stores `line_source=rotowire`. That row is not relabeled `pinnacle`.
`fallback_book: none` turns the fallback off. Other books are ignored.
A snapshot after the decision time is never used. Two rows of the chosen book
at the same timestamp raise. The frame must contain one `game_id`. Naive
timestamps raise. Aware timestamps are compared after conversion to UTC.

A Rotowire row with all four American prices missing is treated as even money
(-110/-110 on the spread and the total). The line number is not shifted.
A row that quotes only one side still raises. Pinnacle rows still require
both prices on each market.

Snapshot columns: `game_id`, `snapshot_ts`, `book`, `spread_home`,
`spread_home_american`, `spread_away_american`, `total`, `over_american`,
`under_american`.

## Proxy line

Call `build_proxy_line` only when that game has neither a Rotowire line nor a
Pinnacle line. Team-games with `game_date` strictly before the target date are
the history. Columns: `game_id`, `game_date`, `team_id`, `points_for`,
`points_against`.

```text
net_i        = points_for - points_against
team_net     = sum(net_i) / (n + 10)                         # shrink toward 0
team_pf      = (sum(points_for) + 10 * league_ppg) / (n + 10)
league_ppg   = mean points_for over team-games before the date
```

No history at all: `league_ppg = 112`, both nets 0, both team points 112, and
the label is still `proxy_line`. A team with `n = 0` while other teams have
history uses the formula (net 0, points = `league_ppg`), not the 112 fallback.

```text
mean_margin_home = home_net - away_net
spread_home      = -mean_margin_home
total            = home_pf + away_pf
```

Prices are even, so `p_home_cover = p_over = 0.5` and both shifts are zero.
There is no market clock, so `decision_ts` and `snapshot_ts` are the game date
at 00:00 UTC.

## Latent draws

`sample_latent` returns `draw_id`, `tempo`, `home_shock`, `away_shock`.
Each column is an independent Normal with mean 0 and standard deviation equal
to the matching scale argument. The generator is
`np.random.Generator(np.random.PCG64(seed))`, drawing all of `tempo`, then all
of `home_shock`, then all of `away_shock`. The same seed and scales reproduce
the frame. The target's margin and total do not change the draws.

These scales are **not calibrated here**. Stage 3 does that. The defaults are 1.

## SD priors and `refit_sds`

The priors stay 12.5 and 18 until a real Stage 5 Pinnacle log clears the
write gate. The config path

`nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite`

is not created by this stage. A missing file prints `pinnacle_settled_games=0`
and exits 0.

Expected table `team_closing_lines`:

| column | meaning |
|---|---|
| game_id | game |
| line_source | `pinnacle`, `rotowire`, or `proxy_line` |
| mean_margin_home | closing `E[home_score - away_score]` |
| mean_total | closing `E[home_score + away_score]` |
| result_margin | settled home margin; null if unsettled |
| result_total | settled total points; null if unsettled |

The query filters with a bound parameter `line_source = ?` and keeps only
`pinnacle`. Settled means all four numeric fields are present.
`residual_moments` raises if any row is `rotowire` or `proxy_line`.

- `n < 300`: print the count, write nothing, exit 0.
- `n >= 300`: write `reports/pinnacle_sd_report.json` with the sample sd
  (divisor `n - 1`) of `result_margin - mean_margin_home` and
  `result_total - mean_total`, plus moment skew and excess kurtosis.
- `n >= 1000` and `--write`: replace `margin_sd` and `total_sd` in the config
  file that was read. Without `--write`, the config is left alone.
- `--write` with `300 <= n < 1000`: the report is written, the config is not,
  and the process exits 2.

A sqlite file that exists but has no `team_closing_lines` table raises. That
error is not turned into a clean exit.

## Open-decision defaults

- **De-vig method:** proportional.
- **Snapshot timing:** latest Pinnacle snapshot at or before the decision time.
- **Free historical closing lines:** not used to refit the sds. Rotowire closes
  exist for other layers. They are not a Pinnacle close, and this stage does
  not fit `margin_sd` or `total_sd` from them.
- **Push mass:** not modeled (`two_way_no_push: true`).
- **Shin:** closed form for exactly two outcomes, not a numeric root search.
- **Report gate / write gate:** 300 settled Pinnacle games to write a report,
  1000 to overwrite the config, and only with `--write`.
- **Residual sd:** sample standard deviation, divisor `n - 1`. Skew and excess
  kurtosis use population moments (divisor `n`).
- **Proxy clock:** game date at 00:00 UTC, because a proxy has no snapshot.
- **Latent draw order:** vectorized tempo, then home shock, then away shock.
- **One game per `market_targets` call.** A tied latest timestamp raises.
- **Book string:** exact `pinnacle`.
