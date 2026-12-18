# Improvement roadmap

Principles:
- Keep the architecture. The layered pipeline of engine, pricing, discrepancy and portfolio is sound, and the pricing and optimizer layers are well tested.
- Fix what makes stakes wrong first, then what makes results unverifiable, then hygiene.
- No rewrites.

Complexity: **S** < half a day, **M** 1-3 days, **L** > 3 days.

## P0: before any further real-money sizing

### R-01: Gate sizing on market-anchored probabilities (F-01)
- **Change:**
  - In `market_discrepancy_engine`, compute `p_used = w·p_model + (1−w)·p_devig_market`, using Pinnacle where available, else the consensus. Fit `w` on the backtest; the logit in `summary.json` suggests it is close to 0 for props today.
  - Add `max_edge_pp` (for example 5 percentage points). Log candidates above it as review flags and never size them.
  - Turn off sportsbook prop sizing until R-02 shows positive ROI or CLV out of sample.
- **Acceptance:**
  - No candidate's `p_used` differs from the de-vigged market by more than `max_edge_pp`.
  - Over the 2026-10-23 to 2026-12-13 backtest, ROI on selected bets at closing prices is ≥ 0, with SE reported. If it is not, the book stays off.
  - Sized EVs printed in main.ipynb fall below about 10%.
- **Depends on:** nothing (the backtest output exists already). **Complexity:** S-M.

### R-02: Version the backtest harness and make it a gate (F-03)
- **Change:**
  - Move `backtest_pinnacle/scripts/{sim_bt4,analyze}.py` into the repo (for example `game_simulation_engine/backtest/`), replace the `/home/user/bt` paths with `src.paths`, and give it one CLI.
  - Output: win Brier and log loss against the de-vigged close, margin, total and OT SD, prop calibration bins, ROI and CLV by market.
  - Save a JSON baseline.
- **Acceptance:**
  - One command reproduces `results_dec16_engine/summary.json` within Monte Carlo error.
  - A pytest marker (`-m backtest`) fails when win Brier rises more than 0.005 or prop calibration error rises against the baseline.
- **Depends on:** R-03. **Complexity:** M.

### R-03: Commit the missing engine files (F-04)
- **Change:**
  - Add a `.gitignore` exception: `!game_simulation_engine/data/` and `!game_simulation_engine/data/*.py`. Remove the stale `!simulator/data/` lines.
  - Commit `data/loaders.py` and `loaders_helpers.py`.
  - Review and commit the three engine files that are ahead of git (`possessions.py`, `simulation.py`, `end_game.py`).
- **Acceptance:**
  - In a fresh clone, `python -c "import game_simulation_engine.usage.usage"` works.
  - The 11 engine test modules collect.
  - `git status` in the owner's working copy shows no engine drift.
- **Depends on:** nothing. **Complexity:** S. **Do this first.**

## P1: next

### R-04: Fix the team-result distribution (F-02, F-05, F-09; OT part of F-02)
- **Change, in order, re-measuring after each step:**
  1. Add home-court advantage of about +1.4 points as a home scoring-rate shift (fit from `home_court/`, per season).
  2. Tie the blowout minute shift to the simulated margin. Check it at the end of Q3 using the simulated score, and remove the independent pre-game draw (`simulation.py:173`).
  3. Add a game-level shared component so the two teams' scores are not independent.
  4. Re-check the overtime rate after the working-copy `p_last` change.
  - Until these land, exclude moneyline and spread markets from sizing.
- **Acceptance (on the R-02 harness, 352+ games):**
  - Simulated margin SD around the close spread is 13-15 (today about 17.5; realised 13.9).
  - OT rate is 4-8%.
  - Win Brier is ≤ the normal(close, 13.9) baseline + 0.005.
  - Total bias is within ±1 point.
- **Depends on:** R-02. **Complexity:** M-L.

### R-05: Make the suite trustworthy and run it automatically (F-12, F-14)
- **Change:**
  - Fix `requirements.txt` (drop the `mpmath` pin or move sympy; move ngboost to a documented `--no-deps` step) and declare sqlalchemy, pymc, pytensor, arviz, cryptography, joblib and pytest as optional extras in a `[project]` table. Generate a real lock.
  - Delete or archive `tests/game_simulator/`, `tests/line_movement/` and the other dead tests.
  - Fix the duplicate basenames, `keep_from=_WHEN`, and the `nba_props` filename test.
  - Decide whether `RATE_CAP` is 2.0 or 6.0, and fix the side that is wrong.
  - Add a GitHub Actions job: `pip install`, then `pytest -m "not backtest and not db"`, then `ruff check`.
- **Acceptance:**
  - A fresh clone with `pip install -e .[dev]` collects with 0 errors.
  - `pytest` gives 0 failures, apart from tests explicitly marked `db` that need psycopg2 and a database.
  - CI is green on main.
- **Depends on:** R-03. **Complexity:** M.

### R-06: Model questionable and doubtful players (F-06)
- **Change:** map Rotowire badges to `play_prob` (questionable and doubtful priors fitted on historical availability). `_draw_dressed` already supports it.
- **Acceptance:**
  - A unit test shows a doubtful player is absent in about the fitted share of simulations, and teammates' minutes rise in those simulations.
  - The backtest shows no worse prop calibration.
- **Complexity:** S-M.

### R-07: One pipeline produces the minutes model and its residuals (F-07, F-11)
- **Change:**
  - Add `scripts/run_minutes_model.py --save`, which writes the model, the residual pool and a JSON manifest (feature list, training date range, commit) together.
  - Load the model only if the manifest matches the code's feature list, and drop the `feature_columns` override in the notebooks.
  - Compute rank and availability features on the pre-game roster in both training and live use.
- **Acceptance:**
  - Loading a mismatched artifact raises an error.
  - A test asserts that the live and training feature frames have the same columns.
  - Minutes MAE in the backtest is ≤ today's 4.47.
- **Depends on:** R-03. **Complexity:** M.

### R-08: One risk check across books (F-08)
- **Change:** run `risk_management.measure_exposure` and `limit_breaches` on the combined sportsbook and DFS positions before staking, or optimise both books in one call over stacked returns.
- **Acceptance:** the notebook prints combined per-player and per-game exposure and refuses to output stakes that breach a combined cap.
- **Complexity:** S.

### R-09: Point-in-time loaders for replays (F-10, F-16, F-18)
- **Change:**
  - Give `load_rotowire`, `load_teams_active_roster` and `load_rotowire_starters` an `as_of` argument, and pass the odds cutoff to them.
  - Make `before` required in `SimulateGame.run`.
  - Drop quotes for games with unknown tip time, and enforce tip − lead in main.ipynb.
- **Acceptance:** a test shows that replaying a past slate with `as_of` = T never reads a file with `fetched_at > T`, and that calling `run()` without `before` raises an error.
- **Complexity:** M.

### R-10: Verify the DFS payouts (F-13)
- **Change:** confirm each PrizePicks and Underdog payout table against the live apps, record the date checked in the code, and recompute break-even per leg.
- **Acceptance:** the "NOT VERIFIED" banner is removed with a dated source, and the backtest's DFS ROI is reported with the verified tables.
- **Complexity:** S.

## P2: schedule

| ID | Item | Acceptance | Complexity |
|---|---|---|---|
| R-11 | Update the README, `limitations.md` and `docs/` to describe the current engine and how to run it (F-15) | Every path named in the docs exists (a test can check this) | S |
| R-12 | Hygiene: untrack the pytensor caches, `.superpowers/` and `.agents/`; add nbstripout; add `*.pem`/`.env.*` ignores (S-01). Optionally rewrite history with `git filter-repo` to drop the data blobs | Tracked file count falls by about 300. The pack is < 50 MB **if** the owner approves the irreversible history rewrite | S (M with rewrite) |
| R-13 | Mark partial snapshots; `_latest_snapshot` skips degraded files (F-17) | Test: a newer snapshot with game errors does not shadow an older complete one | S |
| R-14 | Validate `EndGamePolicy` seconds > 0 and finite (F-19); fix `_running_miss` before wiring play-by-play rebounds (F-21) | The 3 rebound tests pass; a bad policy CSV raises an error | S |
| R-15 | Vectorise minutes sampling and rate draws across simulations (F-20) | ≤ 3 ms per simulation on the A1 benchmark, with the same results under a fixed seed | M |
| R-16 | `sslmode=verify-full` (S-02) | Connection fails against a wrong CA | S |

## P3: when convenient

- Deduplicate the NBA and MLB scrapers behind a shared base class, when next editing one (F-23).
- Remove the duplicate `src/live` predictors and the dead `fractional_kelly`, or fix its push handling (F-23, F-26).
- Fix public-name typos with aliases.
- Add OT pace noise and margin-aware shot shift (F-24).
- Freeze constants before the evaluation season when scoring a season retrospectively (F-25).

## Dependency graph

```
R-03 ──> R-02 ──> R-04
  │        └────> (validates R-01, R-06, R-07)
  ├────> R-05
  └────> R-07
R-01 (start now, independent)   R-08, R-10, R-06 (independent)
R-09 independent; improves R-02's credibility
```

**Recommended order:** R-03, then R-01, then R-02, then R-05, R-08 and R-10 in parallel, then R-04, R-06 and R-07, then R-09, then P2.
