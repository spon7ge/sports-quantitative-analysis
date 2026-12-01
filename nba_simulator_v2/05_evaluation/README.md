# Stage 5 evaluation log

Append-only record of prop evaluations and team closing lines, plus a weekly
report. This stage does not place a bet, does not call a sportsbook, and does
not send a stake anywhere. A paper flag is not a wager.

The production log path, the file Stage 0 already reads, is

`nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite`

`init_log(path)` can create that file. Importing this package does not create
it and does not seed it. Tests pass `tmp_path`.

## Storage

SQLite in WAL mode. One database, two tables. Every timestamp is stored as UTC
ISO-8601 text with a `+00:00` offset. Naive timestamps are rejected.

`prop_evaluations` is append-only. Deletes and rewrites of the decision
columns are rejected by triggers. `actual` / `actual_side` and `close_line` /
`close_american` start null and can be filled once.

| column | meaning |
|---|---|
| game_id, player_id, stat | the prop |
| line, side, price, book | side is `over` or `under`; price is American odds |
| snapshot_ts, decision_ts | aware timestamps, stored in UTC |
| model_version, seed | `model_version(repo_root, config_paths)` and the sim seed |
| sim_p_over, sim_p_push, mc_se, edge | simulation summary; every evaluation is logged, not only leans |
| stake_or_paper_flag | the text `paper`, or a stake that stays in the log |
| recorded_at | UTC time of the insert |
| actual, actual_side | null until `record_actual`; side is `over`, `under`, or `push` |
| close_line, close_american | null until `attach_close`; not written at insert |

`team_closing_lines` keeps every snapshot. `result_margin` and `result_total`
stay null until `record_result`. `line_source` is `pinnacle`, `rotowire`, or
`proxy_line`. Rotowire is not relabeled as Pinnacle.

Stage 0 `refit_sds.py` runs this query, with the book as a bound parameter:

```sql
SELECT game_id, line_source, mean_margin_home, mean_total, result_margin, result_total
FROM team_closing_lines
WHERE line_source = ?
```

Also stored on each snapshot: `snapshot_ts`, `book`, `spread_home`,
`total_line`, `decision_ts`.

## Open defaults

- Closing window: 5 minutes, inclusive, on `[tipoff - 5 minutes, tipoff]`.
  A snapshot after tipoff is never the close. Tied timestamps in the window raise.
- Paper is the default flag. `paper=True` forces `stake_or_paper_flag='paper'`
  even if the caller passed a number.
- Every prop evaluation is logged.
- ROI is not evidence below 1000 non-paper settled bets.
- `discrete_pmf_loglik` uses `eps=1e-4`.

`record_result(connection, game_id, result_margin, result_total)` fills the
latest Pinnacle row only. Pass `tipoff_ts` to fill the in-window Pinnacle close
instead, so a post-tipoff snapshot cannot take the result. A Rotowire or
`proxy_line` close is refused.

`model_version` is `{git commit}+{sha256}`. The digest is SHA-256 of the
config files concatenated in the order given. If git is missing or fails, the
commit half is the literal `nogit`. A missing config file raises.

## Weekly report

`weekly_report(connection, *, now)` and `python weekly_report.py` print the
trailing 7 days of evaluations by `decision_ts`. `now` must be timezone-aware.
A missing log file is not created by the printer.

The report leads with calibration, then CLV, then ROI. Each metric carries a
sample count.

- Reliability: bins of `sim_p_over` against the realized over rate
  (`actual > line`). Pushes are settled and are not overs. If nothing is
  settled, the table is empty and the report says
  `No settled props; the reliability table is empty.`
- CLV: non-paper rows that have a closing price. Mean line movement is
  `close_line - line` for overs and `line - close_line` for unders. Mean
  implied-probability movement uses the raw American implied probability
  (`1 / decimal`) of `close_american` minus the same quantity at the bet
  price. There is no de-vig, because the log stores one side. Paper rows are
  excluded.
- Flat-stake ROI uses a 1-unit stake, not the stored stake number. A 95%
  normal confidence interval (`1.96` times the sample standard error, divisor
  `n - 1` inside the standard deviation) is computed only when the number of
  non-paper settled bets is at least 1000. Below 1000 the report still shows
  the sample count and states that ROI is not evidence. It does not present a
  ROI point estimate.

## Offline labels

`label_run(line_source, availability_source)` requires `line_source` in
`{pinnacle, rotowire, proxy_line}` and `availability_source` in
`{oracle_availability, report}`. The returned dict carries both labels, one
value each. Do not mix `oracle_availability` with a live `report` in one label.

`discrete_pmf_loglik(draws_stat, actual, eps=1e-4)` builds a discrete PMF from
the integer draws. The probability of the observed integer is
`max(count / n, eps)`, then the PMF is renormalized so it sums to 1, and the
function returns the log of that probability. `eps` defaults to `1e-4`.

Offline PIT, CRPS, and baseline comparison are not run in this pass. This
stage does not run a walk-forward backtest and does not load box scores.

## Tests

```bash
.venv/bin/python -m pytest nba_simulator_v2/05_evaluation/tests -q
```

## Prop portfolio selector

`select_props.py` turns one slate of Stage 4 prop probabilities into at most
N picks from one book. It does not place a bet and it does not call a
sportsbook. Stakes are written to this log with `record_portfolio` before
the picks are returned. `record_evaluation` is unchanged and still inserts
the original columns. The new columns are nullable, so an older row stays
valid:

`cand_id`, `team_id`, `selected`, `reject_reason`, `p_win_model`, `p_win`,
`p_mkt_win`, `ev`, `ev_lcb`, `kill_switch_multiplier`, `config_hash`,
`stake_fraction`.

`edge` on a selector row is the per-unit EV when the side was scored, and 0
when it was not. `sim_p_over` stays P(over), including on under bets, so the
reliability table keeps its meaning. `stake_or_paper_flag` is still `paper`
when `--paper` is set or the stake is 0. `stake_fraction` holds the number
either way. A failed batch rolls back. The CSV is written only after that
commit.

Stage 4 is the in-memory `evaluate_props` frame. There is no saved Stage 4
table. Joint draws are a parquet with `game_id`, `draw_id`, `player_id`, and
the stat columns from Stage 4. `draws_path` is None until a slate is saved.
The selector reads only the games that still have a candidate after the book,
price-time, and availability filters.

The book string is `pinnacle`. Snapshots store decimal odds and American
odds. Scoring uses the decimal price. The log stores American odds, which
is what this table already requires. If a snapshot has only American odds,
they convert as `1 + 100/abs(odds)` below 0 and `1 + odds/100` above 0.

No bankroll amount is configured. `bankroll: None` means every stake is a
fraction of bankroll. `stake_increment: None` means no rounding. When an
increment is set, stakes round down to it so a cap is not crossed.

`select(scored, pnl, cfg)` is the only greedy step. It returns the competing
rows with `selected` and `reject_reason`. A later optimizer can replace that
function. Steps that filter, score, build P&L, size, stress, apply the kill
switch, and log stay put.

P&L on a draw is `price - 1` for a win, `-1` for a loss, and 0 for a push.
The comparison is the Stage 4 rule: over wins when `stat > line`, under wins
when `stat < line`, and a whole-number line pushes on equality. A half-point
line that a draw lands on raises. Correlation is Pearson within a game.
Across games it is 0. A zero-variance vector correlates as 0.

The shrinkage weight mixes the model win probability with the de-vigged
market probability times `(1 - p_push)`, because the de-vigged price excludes
pushes. `mc_se` is the Stage 4 binomial SE of the over rate, and the lower
confidence bound uses it for unders as well. `ev_lcb` must be strictly above
`min_ev_lcb`. Both sides of one prop may qualify. Greedy keeps at most one.

Count caps use `ceil(share * N)`, so N=2 allows one prop of a stat
(`ceil(0.8) = 1`) and two of a side (`ceil(1.4) = 2`). The selector returns
fewer than N rather than relaxing a cap.

The kill switch reads this log at the decision time. Drawdown is the current
drop from the peak of settled non-paper stakes, starting from `bankroll` or
from 1 when stakes are fractions. It is not the worst historical drop. CLV is
the weekly-report definition, close raw implied probability minus the bet's
raw implied probability, on the last `clv_window` non-paper rows that have a
close. Fewer than that many closes and the CLV rule stays off. Calibration
is the 10-bin reliability table of `sim_p_over` against `actual > line`,
paper rows included. The error is the count-weighted mean absolute gap
between each bin's average probability and its realized over rate. The rule
turns on at `calib_min_n` settled props.

Stress tests are reports. The model-is-right case resamples one `draw_id`
per game. The market-is-right case prices the book at
`p_mkt_win * (1 - p_push)`. The season path draws each bet independently
from that market probability for `n_days` days. It does not reuse the joint
draws. `P(pnl < 0)` is the losing-day rate. A push day is not a losing day.

An availability file is optional. With `availability_path: None`, nobody is
marked out, and the report says the out-list was not provided. A provided
file keeps the latest row per player at or before the decision. Status `out`
drops that player. Tied timestamps keep the later input row.

```bash
python nba_simulator_v2/05_evaluation/select_props.py \
  --date YYYY-MM-DD --decision-ts 2026-11-27T23:05:00+00:00 \
  --n 10 --config nba_simulator_v2/05_evaluation/select_props.yaml --paper
```

`--paper` sets the Stage 5 paper flag. Without it, a positive stake is
stored as a number and is still not sent anywhere.

## Full slate

`nba_simulator_v2/main.py` loads the newest Pinnacle props file and team file
at or before the decision time. A game is simulated when its tip is still
ahead, the team file has a full-game spread and total, and the newest
Rotowire file has that lineup. It runs game state, pace, rotation, and usage,
writes the draw parquet, and calls this selector. Pace and the minutes model
use the market line. Game state also draws latent shocks and does not pass
them to pace. Personal fouls are 0 because the fitted usage model does not
simulate them. Each usage path draws minutes from the quantile model and
retargets the rotation, so usage sees that path's lineup. The team still sums
to 240 player-minutes. The printed report starts with `card`, one line per
pick, using the roster name and team. An empty portfolio prints `card  empty`.
A price older than 15 minutes is `stale_price` and is not on the card.

```bash
.venv/bin/python -u nba_simulator_v2/main.py --n 10 --book novig --paper
```

`--book` chooses the prop prices. It is `pinnacle`, `fanduel`, `novig`, or
`prophetx`. The default is the config book, `pinnacle`. The spread and total
that drive pace and minutes stay on the Pinnacle team file. DraftKings is
scraped as overs only, so it is not a choice. `--decision-ts` defaults to the
current UTC time. `--n-sims` is the number of usage paths per game. The
default is 2000. The slate notebook uses 10000. The same command is the
workflow in the repository `README.md`.

### Defaults

These are the values in `DEFAULTS`. A run prints this set. Changing one
requires an edit to the config file.

```
book: pinnacle
bankroll: None
stake_increment: None
max_price_age_min: 15
w: 0.5
z: 2
min_ev_lcb: 0.02
max_abs_corr: 0.10
reject_positive_only: False
max_per_player: 1
max_per_game: 2
max_per_team: 2
max_stat_share: 0.4
max_side_share: 0.7
kelly_frac: 0.25
max_stake: 0.01
max_total_stake: 0.08
dd_halve: 0.15
dd_stop: 0.25
clv_window: 200
calib_max: 0.05
calib_min_n: 500
n_days: 150
dd_season_limit: 0.20
side_bias_delta: 0.03
n_model_samples: 20000
n_season_paths: 20000
seed: 0
n_picks: 10
log_path: nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite
props_dir: data/props/pinnacle/nba
draws_path: None
stage4_path: None
availability_path: None
output_dir: nba_simulator_v2/05_evaluation/reports
roster_path: nba_simulator_v2/02_player_rotation/artifacts/tables/player_games.parquet
line_source: pinnacle
draw_source: stage4
```

Open decisions, at those defaults: shrinkage `w` 0.5, LCB `z` 2, minimum
`ev_lcb` 0.02, absolute correlation 0.10, negatively correlated pairs
refused, caps of 1 player / 2 games / 2 teams / 40% per stat / 70% per side,
quarter Kelly with a 1% bet cap and an 8% day cap, kill switch halves at 15%
drawdown and stops at 25%, at negative CLV over 200 closes, or halves when
calibration error exceeds 0.05 on at least 500 props. Selection stays greedy.
