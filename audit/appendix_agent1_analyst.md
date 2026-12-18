# Agent 1: Repository Analyst report

Repository: `/home/user/sports-quantitative-analysis` (HEAD `8f78219`, 2026-12-14, 50 commits, 768 tracked files).
Method: read-only static reading (`sed -n`, `grep -n`, `git log`), the test suite, `ruff`/`mypy` in check-only mode, and one synthetic benchmark script kept outside the repo (`/tmp/audit/a1_scripts/`).

**Environment note (important for reproducing):** the lead's venv install failed. `/tmp/audit/pip.log` shows `ERROR: Cannot install mpmath==1.4.1 and sympy==1.14.0` (see A1-3), so `/tmp/auditvenv` contained only `ngboost` and had no pytest. I installed `requirements.txt` into `/tmp/auditvenv`, leaving out playwright, selenium, psycopg2, mpmath and ngboost (ngboost was already there), and added pytest, joblib and lightgbm (list: `/tmp/audit/a1_reqs.txt`, log: `/tmp/audit/a1_pip.log`). All test results below come from that venv.
**Repo hygiene disclosure:** my benchmark ran with `python -I`, which ignores `PYTHONDONTWRITEBYTECODE`. It created 8 `__pycache__` dirs under `game_simulation_engine/*/` (all timestamped 10:41:45). They are gitignored. I deleted exactly those 8 dirs, and `git status --porcelain --ignored` is now empty. No tracked file was modified.

Status labels: **CONFIRMED** (shown by code, by running something, or by git) · **POTENTIAL** (plausible risk, not proven) · **RECOMMENDATION**.

---

## 1. Architecture overview

This is a single-developer NBA quant research monorepo with no installable package. `pyproject.toml` has no `[project]` table, only ruff, mypy and pytest config. Code reaches other code through `sys.path` insertion (`src/paths.py:26-31 ensure_repo_on_path`, notebook cell 0, test conftests). There is no web server, API, CI, Docker, or scheduler service. Postgres is optional: `src/utils/db.py` uses SQLAlchemy plus psycopg2 with `SUPABASE_DB_URL` from env or `.env`.

Layers (data flows top to bottom):

1. **Ingestion**:
   - `src/scrapers/` holds per-book NBA and MLB scrapers (DraftKings, FanDuel, Novig, Pinnacle, PrizePicks, ProphetX, Underdog, Kalshi, Rotowire, SportsGameOdds). They write JSON or Parquet snapshots to `data/props/<book>/<league>/` (`snapshot_io.py`) and optionally upsert to Postgres `odds.*` tables (`src/odds/`).
   - `src/pipeline/bronze` fetches nba_api `PlayerGameLogs` and `TeamGameLogs` (`src/pipeline/bronze/fetch.py:12,127`).
   - `src/pipeline/silver` merges the fetches into `data/silver/nba/<season>/regular_season/player_gamelogs.parquet` (`src/paths.py:34-44`).
   - `src/pbp_cleaning.py` cleans the play-by-play feed, and `src/pbp_clean.py` builds events, stints, player_game, team_game and qa_report under `data/PlayByPlay/built/sXX/`.
2. **Features and models (research)**:
   - `src/features/{minutes,points,assists}` hold leakage-aware (shift(1)) feature builders.
   - `models/shared/` has walk-forward splits, quantile/NGBoost/conformal calibration, copulas, and the points PMF.
   - `src/models/` has the PyMC hierarchical and dynamic points models, odds utilities, and settlement.
   - Notebook-backed packages live in `notebooks/nba/{minutes,points}/src/{minutes_xgb,points_xgb}`.
3. **Game simulation engine** (`game_simulation_engine/`, the newest and most active area, 17 commits through 2026-12-14). It is a possession-by-possession Monte Carlo. Callers fit the component models once per slate and pass them to `SimulateGame`.
4. **Pricing, screening and sizing**:
   - `contract_pricing_engine` turns simulation draws into fair prices and joins scraped boards.
   - `market_discrepancy_engine` handles point-in-time quote selection, EV, cross-book differences and correlations.
   - `portfolio_optimization_engine` does mean-variance (fractional-Kelly style) sizing for sportsbooks and for DFS pick'em entries.
   - `risk_management` covers exposure, hedging, CLV and drawdown.
5. **Drivers**: `game_simulation_engine/main.ipynb` (one game) and `slate.ipynb` (whole slate), plus scripts under `scripts/` and `src/scrapers/run_*`.

Simulation call chain, traced from `game_simulation_engine/main.ipynb` cells 1-8 and `slate.ipynb` cells 2-5:

- **Minutes**: `load_playerlogs()` → `build_live_features(logs, tonight)` (`minutes/minute_features.py:133`) → saved `XGBRegressor` from `models/saved_models/xgb_minutes_model.joblib` → `Rotations(team, predictions, logs, stints, as_of=SLATE_DATE).project(news)` (`minutes/rotations.py:12-20`). That produces `proj_min`, which is checked to sum to 240.
- **Pace**: `Possessions(season).expected(home, away, before, minutes_a, minutes_b)` (`possessions/possessions.py:161-173`).
- **Rate models**: `Usage`, `Scoring`, `Assists` and `Rebounds` `.from_logs(season)`.
- **Simulation**: `SimulateGame(usage, scoring, assists, rebounds, MinutesDistribution.load(), pace_sd, seed).run(home_rot, away_rot, pace, n=10_000, before=SLATE_DATE)` (`simulations/simulation.py:100-211`). For each simulation:
  1. The blowout flag is drawn (`blowout.py`).
  2. Minutes come from `MinutesDistribution.sample` (residual pools, rescaled to 240, `minutes_distribution.py:104-150`).
  3. Scoring rates are redrawn with a Beta/Dirichlet draw plus a team shock and the opponent's zone defense (`scoring.py:433-499`).
  4. `_game` plays paced possessions, then the last 120 s under `EndGamePolicy` (`end_game/end_game.py`). On a tie it plays overtime with the OT five (`minutes/overtime.py`).
  5. Each `_possession` picks the user by usage, runs `simulate_play`, then assists and rebounds (`simulation.py:291-334`).
- **Downstream**: `TeamOutcome(players, games)` gives box scores, win/total/spread and Monte Carlo SE. `ContractPricingEngine(...).price_scraped_odds(...)` prices the boards. `MarketDiscrpancyEngine(pricing).analyze(...)` finds mispricings, and `PortfolioOptimizationEngine().optimize(mu, cov from shared draws, ...)` sizes the bets.

## 2. Module and dependency map

The internal import graph below was computed with `ast` over tracked `.py` files, excluding tests, `.superpowers` and `.agents`.

```
contract_pricing_engine       -> src.models, src.scrapers
market_discrepancy_engine     -> contract_pricing_engine, src.scrapers
portfolio_optimization_engine -> contract_pricing_engine, market_discrepancy_engine, src.scrapers
game_simulation_engine        -> market_discrepancy_engine (report_tables.py:6 only)
                                 + game_simulation_engine.data.* (NOT IN GIT, see A1-1)
models (shared)               -> src.models
scripts                       -> game_simulation_engine, line_movement, models, src.models, src.scrapers
src.scrapers                  -> src.models, src.odds (function-local imports), src.paths, src.pipeline
src.odds                      -> src.scrapers (mlb.paths, snapshot_io), src.utils
src.utils                     -> src.scrapers (mlb.paths)
src.pipeline                  -> src.paths, src.pbp_clean, src.pbp_cleaning, src.scrapers
src.features                  -> src.pipeline
src.live                      -> src.features, src.models, src.pipeline, src.scrapers
notebooks/nba/points          -> models, points_xgb, src.features, src.models, src.scrapers
```

Coupling observations:

- `src.scrapers` and `src.odds` form an import cycle. It is broken only by function-local imports, for example `src/scrapers/nba/nba_pinnacle.py:1236`, `nba_novig.py:1356`, `nba_draftking.py:1444`.
- Generic modules get the repo root through an MLB scraper helper: `src/utils/db.py:21` and `src/odds/quote_tracker.py:92` import `src.scrapers.mlb.paths.repo_root`.
- `game_simulation_engine/` and `contract_pricing_engine/` have no `__init__.py` files and work as namespace packages. Running mypy without `--explicit-package-bases` aborts with "Source file found twice under different module names" (`game_simulation_engine/scoring/scoring.py`).

Third-party imports compared with `requirements.txt` (detail in A1-4):

- **Imported but not declared:** sqlalchemy, pymc, pytensor, arviz, shap, cryptography, IPython/jupyter, pytest, joblib, requests and urllib3. The last three are only available transitively.
- **Declared but never imported directly:** sympy, mpmath, statsmodels, fsspec. lightgbm is neither declared nor imported, although `docs/superpowers/specs/2026-09-30-minutes-lightgbm-baseline-design.md` exists.

## 3. Entry points

- **Notebooks driving the engine:**
  - `game_simulation_engine/main.ipynb` (9 code cells, executed, outputs committed).
  - `game_simulation_engine/slate.ipynb` (7 code cells, never executed: every `execution_count` is `None` and there are no outputs).
- **CLI scripts with `__main__` (36 files):**
  - `scripts/{build_oos_table,compare_varying_slopes,fit_end_game_policy,run_minutes_model,write_nba_closing_lines}.py`
  - `src/pipeline/{bronze/fetch,bronze/play_by_play,clean,pbp,features/context_features}.py`, `src/pbp_clean.py`, `src/odds/backfill_player_props.py`
  - every `src/scrapers/{nba,mlb}/*` scraper, plus `src/scrapers/{run_all_odds,run_nba_slate,nba_props,tennis_props,rotowire_nba_odds,basketball_reference_*}.py` and `src/scrapers/nba/kalshi_scraper.py`.
- **Live prediction modules:** `src/live/00_predict_points.py`, `01_predict_points.py`, `predict_points.py` and `predict_points_bayes.py`. The two numbered files cannot be imported normally because their names start with a digit; tests load them through importlib.
- **README entry point does not exist:** the README names `nba_simulator_v2/main.py` (A1-30).

## 4. Existing strengths (evidence-backed)

1. **Strict "before" filtering throughout the simulation engine.** Every component model filters history with `game_date < Timestamp(before)`:
   - `usage.py:176`, `scoring.py:327,377`, `possessions.py:83,109`, `rebounds.py:246,278`, `assists.py:168`, `rotations.py:19-20`.
   - The notebooks pass `before=SLATE_DATE` (main.ipynb cell 4, slate.ipynb cell 4).
2. **Shifted features.** Rolling and expanding features are consistently `shift(1)`-ed:
   - `minute_features.py:45-92,129,140`
   - `src/pipeline/features/context_features.py:174-180,335-341,509-514`
   - `src/features/minutes/starters.py:61,65`, plus a `prior_expanding` helper used everywhere in `src/features`.
   - `src/features/points/closing.py:1-8` documents how a closing-slate row avoids same-day leakage.
3. **Walk-forward discipline in the minutes model.** It does monthly refits on research seasons only (`minutes_model.py:66-70,118-153`), with inner validation on the last 20 game days (`:184-189`). The one-shot `fit()` was deliberately removed in `f2d0206` "so a one-shot fit cannot leak the holdout". Season folds in `models/shared/splits.py` keep a postseason guard and check chronological order.
4. **Point-in-time quote handling in the discrepancy engine.** It rejects quotes after the cutoff and stale quotes (`market_discrepancy_engine/quotes.py:186-190`), keeps the latest quote per (book, selection) (`:159-163`), and flags conflicting prices that share a timestamp (`:168-179`). Pricing refuses snapshots whose `fetched_at` has no timezone (`contract_pricing.py:392-393`).
5. **Correct core odds math.**
   - `american_decimal` (`quotes.py:82-91`) and `american_to_implied_probability`/`remove_vig` (`src/models/odds.py:20-42`) are standard.
   - Settlement handles push and void (`contract_pricing.py:119-143`: fair probability uses decided draws only).
   - EV = `p_win*(d-1) - p_loss`, with zero on refunds (`comparisons.py:14-16`).
   - Portfolio covariance comes from shared simulation draws, so same-game correlation is captured (main.ipynb cell 7).
6. **Defensive portfolio optimizer.** It validates labels, symmetry and PSD (with eigenvalue repair), checks factor-limit feasibility, and verifies constraints after solving (`portfolio_optimization.py:139-280`). The objective `mu·w − λ/2 wΣw` is the standard fractional-Kelly approximation.
7. **Documented provenance for fitted constants.** Out-of-sample fit notes sit next to the constants: `scoring.py:27-41` (defense priors fit 2020-25, scored on 2025-26), `overtime.py:6-12`, `blowout.py:10-14`, `rebounds.py:17-20`.
8. **Reproducible, correct minutes in the simulation (verified by running it).** The synthetic run reproduces exactly with a fixed seed, and regulation team minutes are exactly 240 in every non-OT simulation (`/tmp/audit/a1_scripts/bench_sim.py` output: `team minutes (no-OT sims): min 240.0000 max 240.0000`, `same seed reproducible: True`).
9. **Repo-relative data paths in code.** `src/paths.py:16-23` walks up to `pyproject.toml`. Absolute `/Users/<user>/...` paths appear only in committed notebook outputs, not in code (see A1-36).
10. **Secrets kept in the environment.** The SGO key is read from env (`src/scrapers/nba_props.py:5`, `tennis_props.py:5`), as are the DB URL (`src/utils/db.py:48`) and Kalshi credentials (`kalshi_scraper.py:33-34`). I found no live secret in tracked files or history. Pattern hits on `eyJ…` and `AKIA…` in 5 commits were false positives inside base64 PNG notebook outputs, for example `notebooks/learning.ipynb`.

## 5. Identified weaknesses (summary)

- **A fresh clone cannot run the simulation engine.** Its data-loader package was never committed (A1-1).
- **The test suite is largely broken and nothing runs it.** There are 63 collection errors and 29 failures, many of them stale tests pointing at deleted packages (A1-11 to A1-17), and there is no CI.
- **Documentation does not match the code.** The README describes a deleted `nba_simulator_v2`, and `limitations.md` says features missing that are now implemented (A1-30 to A1-32).
- **Dependency management is not reproducible.** `requirements.txt` cannot be installed as written, several imports are undeclared, and `uv.lock` is empty (A1-3 to A1-5).
- **Modeling gaps feed directly into betting decisions:**
  - no home-court advantage (A1-19)
  - the blowout draw is independent of the simulated score (A1-20)
  - raw, unshrunk model probabilities are ranked by max EV (A1-23)
  - the live minutes model and its residual pool come from different fits (A1-7).
- **Heavy duplication.** About 7,250 lines are duplicated between NBA and MLB scrapers (A1-33), and the live predictor exists in near-identical copies (A1-34).
- **Repository bloat.** The packed `.git` is 659 MiB of historical data blobs, and 208 tracked numba/pytensor cache files remain (A1-37, A1-38).

## 6. Technical debt

| Item | Evidence |
|---|---|
| No `[project]` metadata; `sys.path` hacks are the import mechanism | `pyproject.toml` (35 lines, no `[project]`); `sys.path.insert` in `scripts/*` (4 files), `notebooks/nba/*/src/*` (18 files), `src/scrapers/nba/nba_pinnacle.py:90`, every test conftest |
| `uv.lock` is a 3-line stub with no packages | `uv.lock` = `version = 1 / revision = 3 / requires-python` |
| No CI (`.github/` absent), no pre-commit config | `ls -la` of repo root |
| mypy config hides missing modules | `pyproject.toml:17 ignore_missing_imports = true`. mypy on the engine reports 7 minor errors and is silent about the missing `game_simulation_engine.data` (A1-1). |
| ruff | `ruff check --no-cache .` gives **1,760** issues (1,139 E501, 177 I001, 151 E402, 139 F821, …). Excluding `.superpowers,.agents,notebooks` gives **777** (556 E501, 121 I001, 43 UP017, 18 UP024, 13 E402, 10 F401). All 139 F821 are in `.superpowers/scratch/{cqr_stage2_cell,cell_8b}.py`. |
| Typos baked into public names and artifacts | `MarketDiscrpancyEngine` (`market_discrepancy_engine/__init__.py:3`, 7 references in `.py` files); `coach_roation_last_10` in the saved model (renamed at runtime in main.ipynb cell 2 and slate.ipynb cell 3); `game_enviroment` in tests and old paths; camelCase `findOpp` in `src/live/helpers.py` |
| Confusing naming | `src/pbp_cleaning.py` (cleaning, 908 lines) versus `src/pbp_clean.py` (building tables, 416 lines). They are two stages, not duplicates. `pbp_clean.py:3` gives its usage as `python clean_pbp.py`, a file that does not exist. `OUTPUT_CSV` holds a `.parquet` path (`src/scrapers/nba_props.py:23`). |
| Very large modules | `src/features/minutes/teammate_minutes.py` 1,869 lines, `src/scrapers/nba/nba_prizepick.py` 1,802, `mlb_prizepick.py` 1,753, `nba_draftking.py` 1,573, `arbitrage.py` 1,572, `src/models/hierarchical_points.py` 1,497, `models/shared/metrics.py` 1,184, `notebooks/nba/points/src/points_xgb/state_layer.py` 1,950 |
| Dead or unused code | `src/models/odds.py:60-85 fractional_kelly` has no caller (grep). `load_built_assists` and `load_rebound_events` say "from_logs does not call this" (`assists.py:29`, `rebounds.py:53`), so the play-by-play paths for assists and rebounds are unwired (A1-27). `src/live/00_predict_points.py` has no test and no reference. `src/models/prop_board.py` (795 lines) and `minutes/minutes_check.py` are not imported by any test. |
| Committed scratch and agent tooling | `.superpowers/` (237 tracked files), `.agents/skills/*` (85 files), `skills/ML-SKILLS.md`, `text/*.txt`, `backtest_out/*` |

## 7. Potential bugs and findings

### Blocking and reproducibility

**A1-1: The simulation engine's data-loader package is untracked because the `.gitignore` rule `data/` matches it.** CONFIRMED, high confidence.
- **Imports:** `game_simulation_engine.data.loaders` and `.loaders_helpers` are imported by `usage/usage.py:7-8`, `scoring/scoring.py:6-7`, `assists/assists.py:6-7`, `rebounds/rebounds.py`, `possessions/possessions.py:43`, `minutes/minute_features.py:5`, `minutes/rotations.py`, `minutes/rotations_helper.py:8`, `scripts/run_minutes_model.py:13` and both notebooks.
- **Why it is untracked:** `git check-ignore -v game_simulation_engine/data/loaders.py` gives `.gitignore:1:data/`. The exception `!simulator/data/` (lines 2-3) refers to the old package path.
- **History:** `git log --all -- 'game_simulation_engine/data/*'` is empty. `f2908b5` deleted `simulator/data/loaders.py` and `loaders_helpers.py` (83 and 77 lines) without adding the new path.
- **Effect:** 11 test modules fail to collect with `ModuleNotFoundError: No module named 'game_simulation_engine.data'`. In a clean clone the notebooks, `scripts/run_minutes_model.py` and every engine class that has a `from_logs` method cannot import. The old version can be recovered from `git show 265fdf5:simulator/data/loaders.py`.

**A1-2: The shipped live minutes model is the removed one-shot fit and does not match the current model code.** CONFIRMED (artifact inspection), high confidence.
- **Saved artifact:** loading `models/saved_models/xgb_minutes_model.joblib` shows `max_depth=4`, `early_stopping_rounds=10`, 191 boosted rounds, `best_iteration=180` and 14 `feature_names_in_` including `coach_roation_last_10`.
- **Current code:** `minutes_model.py:28-32` only tunes depths 3 and 5, uses `early_stopping_rounds=50` (`:167`), refits without early stopping (`:179-182`), and lists 16 features (`:42-59`).
- **What the artifact matches:** exactly the `fit()` that `f2d0206` deleted (`max_depth=4, early_stopping_rounds=10`, eval on `VALID_SEASONS`).
- **Missing producer:** no code path writes this file. `scripts/run_minutes_model.py` never calls `save_model`, and grep finds `save_model(` only in tests.
- **Effect:** the notebooks overwrite `model.feature_columns = list(saved.feature_names_in_)` (main.ipynb cell 2), so `vacated_min_same_position` and `n_out_same_position` are silently unused live.
- **Leakage:** the artifact was trained on 2019-20 to 2024-25 and early-stopped on 2025-26, so it is not leaky for 2026-27 slates.

**A1-3: `requirements.txt` cannot be installed.** CONFIRMED, high confidence.
- **Conflict:** `requirements.txt:13-14` pins `sympy==1.14.0` and `mpmath==1.4.1`, but sympy 1.14.0 requires `mpmath<1.4,>=1.1.0` (verified via `importlib.metadata.requires('sympy')`).
- **Result:** pip aborts with ResolutionImpossible (`/tmp/audit/pip.log`).
- **Second conflict (POTENTIAL):** `requirements.txt:10-12` notes that ngboost must be installed with `--no-deps` because lifelines pins `pandas<3`, yet `ngboost==0.5.11` is still a normal requirement line.

**A1-4: Imports are missing from `requirements.txt`.** CONFIRMED, high confidence.
- **Undeclared imports (file counts are tracked `.py` and `.ipynb` files):**
  - `sqlalchemy` (4 files: `src/odds/{backfill_player_props,change_filter,load_snapshots}.py`, …)
  - `pymc` (7), `pytensor` (2: `src/models/hierarchical_points.py`, tests), `arviz` (4)
  - `shap` (5 notebooks), `cryptography` (`src/scrapers/nba/kalshi_scraper.py`)
  - `IPython` (5 notebooks), `pytest` (94 test files)
- **Transitive only:** `joblib`, `requests` and `urllib3` work only through other packages.
- **Effect:** `tests/models/test_hierarchical_points.py` and `test_varying_slopes.py` fail to collect (`No module named 'pymc'`, `'pytensor'`).
- **Unused pins:** statsmodels, sympy, mpmath and fsspec are pinned but never imported directly.

**A1-5: The lock file is empty and there is no `[project]` table.** CONFIRMED.
- `uv.lock` (52 bytes) lists no packages, and `pyproject.toml` declares no dependencies, so the README's install story has no lock behind it.
- **RECOMMENDATION:** add a `[project]` table with dependencies and extras for scrapers, bayes and db, then generate a real lock.

**A1-6: MLB scrapers crash when run as loose scripts, the mode their own code supports.** CONFIRMED (7 failing tests), high confidence.
- **The fallback:** `src/scrapers/mlb/mlb_novig.py:493-496` (and the same block in the 6 sibling scrapers) is `try: from .paths import … except ImportError: from paths import …`.
- **Why it fails:** `src/scrapers/mlb/paths.py:3` does `from src.paths import …`, which needs the repo root on `sys.path` before `ensure_repo_on_path` can put it there.
- **Test result:** `tests/scrapers/test_mlb_scraper_setup.py::test_mlb_scraper_imports_as_loose_script[*]` fails with `ModuleNotFoundError: No module named 'src'`.
- **NBA:** `src/scrapers/nba/paths.py` is identical, so the NBA scrapers likely have the same defect (POTENTIAL; not tested).

### Data leakage and time handling (the most important class)

**A1-7: The minutes residual distribution does not describe the shipped model's errors.** CONFIRMED mismatch; POTENTIAL miscalibration. Medium-high confidence.
- **Where the residuals come from:** `MinutesDistribution.from_predictions` builds residual pools from walk-forward predictions of the *monthly refit* models (`minutes_model.py:218-231`, `scripts/run_minutes_model.py:79`).
- **Where the centre comes from:** live projections come from the one-shot artifact (A1-2), and the simulation adds those residuals to it (`minutes_distribution.py:132-140`).
- **Effect:** player-minute quantiles and prop prices inherit an error distribution fitted on a different model and feature set.
- **Same-day refit:** `xgb_minutes_errors.joblib` was also committed in `f2908b5` (2026-12-13). Its pickle names the class `simulator.minutes.minutes_distribution`, which needs the shim at `minutes_distribution.py:210-214`.

**A1-8: Minutes features use who appeared in the game, which is post-game information and differs between training and live use.** POTENTIAL, medium confidence.
- **Features affected:**
  - `minutes_rank_by_team_last_10` ranks within the `(team_id, game_id)` rows present (`minute_features.py:88-96`).
  - `depth_rank_by_position` ranks the same way (`:136-145`).
  - `teammate_availability` treats a recent teammate as "missing" when he "has no row tonight" (`:147-…`).
- **Training rows:** from nba_api `PlayerGameLogs` (`src/pipeline/bronze/fetch.py:127`). I believe that endpoint returns only players who logged minutes, so the ranking set and the "missing" set encode who actually played, including DNP-CD.
- **Live rows:** `tonight` is the whole active roster from nba_api PlayerIndex (main.ipynb cell 1), so ranks and vacated counts are computed over a different population.
- **`starting`:** this feature (`:35-38`) is the realized starter in training but the Rotowire projection live.
- **Not verified:** the loader that shapes these logs is missing (A1-1).

**A1-9: Omitting `before` silently uses all data, including the future.** POTENTIAL, medium confidence.
- `SimulateGame.run(..., before=None)` (`simulation.py:145`), `Usage.player_usage(before=None)` (`usage.py:176`), `Scoring._games` (`:327`), `Possessions._games` (`:81-83`) and `Rebounds` and `Assists` all default to the full history.
- The notebooks pass `before`, but any backtest or helper that forgets it leaks with no warning.
- **RECOMMENDATION:** make `before` required, or raise an error when history extends past it.

**A1-10: Constants were tuned or checked on the 2026-27 holdout, then used to simulate 2026-27.** POTENTIAL (mild contamination), medium confidence.
- **Pace noise:** `possessions.py:22-23` says "sd … 4 is about the 2026-27 residual, 3.78 possessions on 353 games through 2026-12-14". main.ipynb cell 2 sets `possessions.backtest()` over the loaded season (`MAE 3.11 on 353 games, residual SD 3.78`).
- **Blowout and overtime:** `blowout.py:11-13` and `overtime.py:9-11` cite results on the 2026-27 holdout.
- **Effect:** any backtest of 2026-27 is partly in-sample.

**A1-11: Pricing a past slate without `as_of` uses post-tip snapshots.** POTENTIAL (documented), medium confidence.
- With `as_of=None`, `price_scraped_odds` uses `cutoff = now` on the slate's archive day (`contract_pricing.py:233-236`), so it can price against quotes scraped after tip.
- The docstring says so (`:226-229`), but the default is unsafe for backtests.

### Test-suite failures that reveal defects or drift

**A1-12: `tests/game_simulator/` (26 test modules plus conftest) tests a deleted package.** CONFIRMED.
- `tests/game_simulator/conftest.py:6` inserts `nba_game_simulator/src`, a directory removed in `f9b2840`.
- The imports `game_enviroment`, `game_events`, `possession_allocation`, `slate_backtest` and the rest are not found, so the whole directory errors at collection. The tests are dead.

**A1-13: `tests/line_movement/` (8 modules) imports deleted modules.** CONFIRMED.
- The tests import `line_movement.{detect,leaders,load,match,normalize,report,validate,viz}`.
- Only `notebooks/nba/line_movement_analysis/src/line_movement/closing.py` is tracked, and there is no `__init__.py`.

**A1-14: More tests reference files or packages that no longer exist.** CONFIRMED.
- `tests/live/test_minutes_live.py` and `test_ppm_live.py` import `src.live.{minutes_live,ppm_live}`.
- `tests/test_paths.py::test_layer_configs_find_the_clone_from_pyproject` opens `nba_simulator_v2/01_game_enviroment/l1env/config.py`.
- `tests/odds/test_latest_quote_indexes.py` opens `sql/migrations/20261023_odds_latest_quote_indexes.sql`.
- `tests/live/test_predict_points.py::test_feature_list_matches_the_points_notebook` opens `notebooks/nba/points/points_xgboost.ipynb`.
- `tests/models/test_ppm_sampler.py` (2 tests) needs `data/oos/nba/minutes_rate_oos.parquet`, which is gitignored data.

**A1-15: Tests still expect the old rate cap of 6.0; the code caps at 2.0.** CONFIRMED (test/code drift), high confidence.
- **Code:** `models/shared/oos.py:20 RATE_CAP = 2.0`.
- **Tests:** `tests/models/test_oos_frame.py:85-87` expects a cap of 6.0, `tests/models/test_simulate.py:187-188` says "A rate knot of 8 … uses 6", and `tests/points_xgb/test_features.py::test_assign_rate_target_caps_and_lags_within_player` gets `[0.5, 2.0]` where it expects `[0.5, 6.0]`. All three fail.
- **Open question:** a points-per-minute cap of 2.0 clips real outliers (for example 10 points in 4 minutes). Whether 2.0 or 6.0 is intended should be decided explicitly.

**A1-16: `QuoteChangeTracker` round-trip test depends on today's date.** CONFIRMED test defect.
- `save()` defaults `keep_from` to `datetime.now()` (`src/odds/quote_tracker.py:73-79`) and drops quotes from earlier Eastern-time days.
- The test saves quotes dated 2026-12-10 without `keep_from` (`tests/odds/test_quote_tracker.py:44-54`), so state is dropped on any other day and the test fails (`[24.5, 29.5] != [29.5]`).
- The code behavior is reasonable; the test needs `keep_from=_WHEN`.

**A1-17: The play-by-play rebound counter fails 3 of its own unit tests.** CONFIRMED (code/test disagree), medium confidence about which side is right.
- **How I ran it:** I loaded a stub for the missing `game_simulation_engine.data` (`-p a1_stubdata`, `PYTHONPATH=/tmp/audit/a1_scripts`, nothing written to the repo) and ran 13 engine test modules: **132 passed, 19 failed**. 16 failures touch the stubbed loaders.
- **The 3 real failures** are in `tests/test_rebounds.py`:
  - `test_counts_follow_cleaned_player_id_not_team_person_id`: `rim_n` is 2, expected 1.
  - `test_player_rebound_counts_when_reb_type_says_dead`: `corner3_n` is 1, expected 2.
  - `test_older_feed_uses_person_id_and_team_id`: `paint_n` is 3, expected 2.
- **Likely cause:** `_running_miss` (`rebounds.py:94-127`) forward-fills the miss label and never clears it after a rebound, so consecutive rebound rows count the same miss twice.
- **Production impact today:** none, because `Rebounds.from_logs` never passes play-by-play (`rebounds.py:229-240`). It will bite once that path is wired in.

**A1-18: More stale tests.** CONFIRMED.
- `tests/scrapers/test_nba_props_output.py:12` expects `nba_props.parquet`, but the code writes `nba_historical_odds.parquet` (`src/scrapers/nba_props.py:23`).
- `tests/test_portfolio_notebook.py` fails because `main.ipynb` now includes `novig` in `PORTFOLIO_BOOKS`.

### Simulation and pricing model risks

**A1-19: No home-court advantage in the simulation, yet its moneylines and spreads are screened for edges.** POTENTIAL (documented limitation with financial impact), high confidence it is absent.
- **Evidence it is absent:** `grep -rni "home_court|hca"` over `game_simulation_engine` finds only the minutes feature `is_home`. `SimulateGame` treats home and away symmetrically apart from the coin flip at `simulation.py:243`.
- **Documented:** `limitations.md` §7 says "No home-court advantage."
- **Effect:** `ContractPricingEngine.settlement_draws` prices moneyline and spread from these margins (`contract_pricing.py:164-167`), and `MarketDiscrpancyEngine` ranks them by EV. A systematic home bias of roughly 2-3 points (my estimate) will show up as away-side "edges".

**A1-20: The blowout draw is independent of the simulated score.** POTENTIAL (modeling), high confidence on the mechanism.
- **Mechanism:** the flag is drawn before the game with a fixed 20% chance (`simulation.py:173`, `blowout.py:13`), and starters lose about 3 minutes whatever the simulated margin turns out to be.
- **Effect:** the correlation between a big lead and starter minutes and stats (and so the correlation between player props and spread) has the wrong structure. Starters on the winning team of a close simulated game can still get blowout minutes.

**A1-21: Overtime appears under-predicted in committed output.** POTENTIAL, medium confidence.
- main.ipynb cell 4 output (commit `52935d5`, which came after the end-game logic in `3090094`) shows `overtime 0.0199` for LAL@NOP.
- `limitations.md:161` quotes about 6% for real games.
- This is a single game, so the evidence is weak. It should be checked against a multi-game backtest, because OT changes totals and player-prop tails.

**A1-22: The OT period's possession count has no pace noise.** POTENTIAL (minor). After regulation, `n_poss = pace` (`simulation.py:263`) uses the expected pace with no noise draw. This is low impact.

**A1-23: Raw model probabilities, with no market blend or shrinkage, are ranked by max EV.** POTENTIAL (winner's curse), high confidence on the mechanism.
- **Mechanism:** EV comes straight from simulation `p_win` and `p_loss` against the vigged price (`market_discrepancy.py:115-118`). Candidates are the top 50 by that EV (main.ipynb cell 7), and `mu` and `cov` are estimated from the same draws.
- **Comparison:** the deleted v2 README mentions a `shrunk` blend with the de-vigged market (`README.md:30,33`). The current engine has nothing like it.
- **DFS:** only the DFS path applies a haircut (`dfs_portfolio_optimization.py:221`, `leg_haircut`).
- **Effect:** model errors are selected for systematically.

**A1-24: The DFS payout tables are unverified placeholders, by the code's own admission.** CONFIRMED (self-documented), real-money risk.
- `portfolio_optimization_engine/dfs_portfolio_optimization.py:12-30`: "THESE ARE NOT VERIFIED AGAINST THE LIVE APPS … everything else is from memory."
- main.ipynb cell 8 sizes entries from them.

**A1-25: `slate.ipynb` and `main.ipynb` use different pace noise.** CONFIRMED (inconsistency).
- `main.ipynb` calls `possessions.backtest()` before passing `pace_sd=possessions.sd`.
- `slate.ipynb` never calls it (grep count 0), so it uses the constructor default `sd=4.0` (`possessions.py:11`).

**A1-26: Shot-shift and end-game lookups ignore the score margin.** POTENTIAL (minor). `EndGamePolicy.__init__` takes `shift2` and `shift3` from the margin-0 row only (`end_game.py:304-306`), and `shot_shift` is looked up by time alone (`:327-330`). The fit uses `|margin| ≤ 3` shots (`:162-166`). This is consistent, but a large lead late in the game still gets the contested-shot penalty.

**A1-27: Play-by-play paths for assists and rebounds exist but are not wired into the engine.** CONFIRMED.
- `Assists.from_logs` and `Rebounds.from_logs` never pass play-by-play (`assists.py:150-162`, `rebounds.py:229-240`, both docstrings "stays on the box score for now").
- Commits `60f36d0` ("Credit assists from the built event id …") and `5bd6c8e` ("Count rebounds from built events …") imply they are active. They are not, and the miss-type factors are all 1.

**A1-28: Engine-only seasons cause cold starts.** RECOMMENDATION. Every component is fit on one season (`from_logs(SEASON)` in slate.ipynb cell 3). In October, rates are mostly league priors. `limitations.md:208,218` acknowledges this.

**A1-29: `fractional_kelly` ignores push and void.** POTENTIAL (unused today). It assumes `p_loss = 1 - p` (`src/models/odds.py:72-75`). It has no callers, but anyone who adopts it for whole-number lines would over-bet.

### Documentation accuracy

**A1-30: The README describes a deleted program.** CONFIRMED.
- All 9 paths named in `README.md` are missing, including `nba_simulator_v2/main.py`, `nba_simulator_v2/05_evaluation/select_props.py` and `nba_simulator_v2/tests`.
- `git log --all -- 'nba_simulator_v2/*'` shows the tree was replaced in `f2908b5`.
- The documented CLI flags (`--book`, `--paper`, `--n-sims`), the sqlite log, and the market-derived pace ("Expected possessions come from the market line", README Workflow step 3) do not match the current engine. The current engine computes pace from gamelogs (`possessions.py:161-173`).

**A1-31: `game_simulation_engine/limitations.md` contradicts the code.** CONFIRMED.
- **Stale claims:**
  - `:60` "No blowout adjustment", but `minutes/blowout.py` and `simulation.py:173-177` implement one.
  - `:161` "No end-of-game behavior: no intentional fouling, clock management", but `end_game/end_game.py` and `simulation.py:266-289` handle it.
  - `:163` "No blowouts or garbage time".
  - `:167` "No team form", but there is a team shooting shock (`scoring.py:56-60,466`).
  - `:168` claims "0.9 ms per game".
- **Measured speed:** my synthetic benchmark runs at **8.4 ms per simulation** (A1-39).
- The file was last touched in `2ba58a7` and only partly updated.

**A1-32: `docs/system_architecture.md` and `docs/context.md` reference missing artifacts.** CONFIRMED.
- `models/saved_models/{min,pts}_nba_{model,tails}_2026-04-12.joblib`, `src/models/xgboost_models/`, `notebooks/nba/minutes/min_nba_model.ipynb`, `reports/dependence.md`, `notebooks/nba/copula/simulator_checks.ipynb`.
- `../PROPSIM_SPEC.MD` is outside the repo.

### Code quality and duplication

**A1-33: The NBA and MLB scrapers are near copies.** CONFIRMED.

`difflib` matching on lines (NBA lines / MLB lines, identical lines, ratio):

| Book | NBA lines | MLB lines | Identical lines | Ratio |
|---|---|---|---|---|
| pinnacle | 1345 | 1339 | 1301 | 0.97 |
| underdog | 625 | 626 | 609 | 0.97 |
| prizepick | 1802 | 1754 | 1696 | 0.95 |
| novig | 1382 | 1320 | 1260 | 0.93 |
| prophetx | 611 | 562 | 483 | 0.82 |
| draftking | 1573 | 1164 | 1043 | 0.76 |
| fanduel | 1378 | 987 | 857 | 0.72 |

That is about 7,250 duplicated lines, so every bug fix has to be made twice.

**A1-34: Three near-identical live point predictors.** CONFIRMED.
- `src/live/00_predict_points.py` and `01_predict_points.py` are both 582 lines. `diff` shows they differ only in the `FEATURES` list (mean versus median features, lines 17-54).
- `predict_points.py` (624 lines) differs from `01` by 134 diff lines.
- All three were added in one commit (`14f3bbe`), and `00` has no tests.

**A1-35: Python-level hot loops in the simulation.** CONFIRMED (profiled).
- **Benchmark:** `/tmp/audit/a1_scripts/bench_sim.py` (synthetic 2 teams × 10 players, real `EndGamePolicy`) took 8.42 ms per simulation, so the notebooks' default `N_SIMS=10_000` is about 84 s per game, or about 14 min for a 10-game slate.
- **Where the time goes** (cProfile, 400 simulations):
  - `MinutesDistribution.sample`: 3.73 s of 7.79 s (48%). This is per-simulation pandas: a Series per player plus `scale_to_total`, which alone is 1.42 s.
  - `Scoring.draw_rates`: 2.06 s (26%). It builds DataFrame columns and dicts per simulation.
  - The possession loop itself: only about 1.0 s (13%).
- **RECOMMENDATION:** vectorize minutes draws across simulations in NumPy and pre-extract rate arrays. The possession loop is not the first bottleneck.
- **Elsewhere:** row-wise loops over `iterrows()` and `itertuples()` appear in `dfs_portfolio_optimization.py:167` and `minute_features.py:172-200` (nested per-team, per-game Python loops).

**A1-36: Committed notebook outputs leak a local user path and are huge.** CONFIRMED (low severity).
- Absolute `/Users/<user>/Documents/...` paths appear in outputs: 233 lines in `notebooks/nba/points/backtest.ipynb`, 4 in `game_simulation_engine/main.ipynb`, and others.
- Several notebooks are 0.6-1.7 MB (for example `notebooks/nba/minutes/minutes_role_eda.ipynb`, 1.7 MB).
- **RECOMMENDATION:** strip outputs (nbstripout).

### Repository hygiene and security

**A1-37: Git history is 659 MiB of data blobs.** CONFIRMED.
- `git count-objects -vH` reports `size-pack: 659.37 MiB`.
- The largest historical blobs are:
  - `data/pbp_history/v1/pbp_events.parquet` (81.6 MB)
  - `data/historical/tennis_historical_odds.parquet` (39.5 MB)
  - `models/saved_models/pts_nba_model_01.joblib` (32.6 MB)
  - five `data/PlayByPlay/cleaned/s2X_pbp_cleaned.parquet` files of about 23-24 MB each
  - `models/bayesian_minutes_experiment/label_audit.csv` (21.8 MB)
  - `.superpowers/scratch/stage3/conditional_oof_rint.npy` (21.5 MB)
- The largest *currently tracked* file is `models/saved_models/xgb_minutes_errors.joblib` (3.3 MB).
- The two joblib files are tracked pickles (`models/saved_models/*.joblib`). Loading them runs arbitrary code, which is acceptable only for the owner's own artifacts.

**A1-38: Generated caches are still tracked after a commit that claimed to remove them.** CONFIRMED.
- `.superpowers/scratch/pytensor/` has 208 tracked files (132 `.nbi`, 73 `.nbc`, 2 `.py`, 1 `.lock`).
- `notebooks/nba/points/.superpowers/scratch/mpl/fontlist-v3.11.0.json` is also tracked.
- This is despite commit `f3b1f24` "Remove generated scratch caches".

**A1-39: Secrets review found no leaked credentials, but one gitignore gap.** POTENTIAL (low).
- No tracked secret was found (§4 item 10).
- `kalshi_scraper.py:34` defaults the private-key path to `kalshi_private_key.pem` in the working directory, and `.gitignore` has no `*.pem` rule, so a key dropped at the repo root could be committed by accident.
- `tests/scrapers/test_sgo_api_key.py` only checks source strings. It is a useful guard but tests no behavior.

**A1-41: Duplicate test basenames break collection whatever is installed.** CONFIRMED, high confidence.
- The `tests/*` subdirectories have no `__init__.py` and pytest uses the default `prepend` import mode.
- `tests/models/test_points_calibration.py` collides with `tests/points_xgb/test_points_calibration.py`, and `tests/points_xgb/test_scoring.py` collides with `tests/test_scoring.py`. Pytest reports "import file mismatch … use a unique basename" (`/tmp/audit/a1_pytest_full2.log`, around lines 462-468 and 663-669).
- One module of each pair can never be collected in a full run.

**A1-40: Brittle tests that read notebook or source text.** RECOMMENDATION. `tests/test_portfolio_notebook.py`, `tests/points_xgb/test_reliability_notebook.py`, `tests/test_paths.py` and `tests/live/test_predict_points.py` parse notebook JSON or source text. Several already fail from drift (A1-14, A1-18).

## 8. Test-suite results

**Collection run:**
```
cd /home/user/sports-quantitative-analysis && PYTHONDONTWRITEBYTECODE=1 timeout 600 \
  /tmp/auditvenv/bin/python -m pytest -q -p no:cacheprovider --co
→ Interrupted: 63 errors during collection
```

**Full run.** `pyproject` sets `addopts=-q`, which combined with `-q` hides the summary line, so I overrode it:
```
cd /home/user/sports-quantitative-analysis && PYTHONDONTWRITEBYTECODE=1 timeout 900 \
  /tmp/auditvenv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q \
  --continue-on-collection-errors --junitxml=/tmp/audit/a1_junit.xml
→ 29 failed, 834 passed, 407 warnings, 63 errors in 28.52s
```
Logs: `/tmp/audit/a1_pytest_full.log` and `/tmp/audit/a1_pytest_full2.log`.

**63 collection errors, by cause:**

| Cause | Modules | Classification | Finding |
|---|---|---|---|
| Missing `game_simulation_engine.data` (includes `test_slate_portfolio`; `test_possessions` fails at runtime for the same reason) | 11 | Defect | A1-1 |
| Duplicate test basenames (`tests/points_xgb/test_points_calibration.py`, `tests/test_scoring.py`) | 2 | Defect | A1-41 |
| `tests/game_simulator/*` (deleted `nba_game_simulator`) | 26 | Stale | A1-12 |
| `tests/line_movement/*` | 8 | Stale | A1-13 |
| `psycopg2` not installed (`tests/odds/*` 5, `tests/scrapers/test_nba_*` 7) | 12 | Environment | — |
| pymc / pytensor missing | 2 | Undeclared deps | A1-4 |
| Deleted `src.live` modules | 2 | Stale | A1-14 |
| **Total** | **63** | | |

**29 failures, by cause:**

| Cause | Count | Classification | Finding |
|---|---|---|---|
| psycopg2 | 9 | Environment | — |
| MLB loose-script imports | 7 | Defect | A1-6 |
| `RATE_CAP` drift | 3 | Stale test or code | A1-15 |
| Missing files (sql migration ×2, `points_xgboost.ipynb`, `nba_simulator_v2` config, gitignored parquet ×2) | 6 | Stale or data | A1-14 |
| Date-dependent quote-tracker test | 1 | Test defect | A1-16 |
| `nba_props` filename | 1 | Stale | A1-18 |
| Notebook books | 1 | Stale | A1-18 |
| `test_possessions` (missing data module) | 1 | Defect | A1-1 |

**Engine tests with the data module stubbed** (outside the repo, `-p a1_stubdata`): 132 passed and 19 failed. 16 failures are stub-related and 3 are real rebound-count failures (A1-17).

**Coverage gaps (no test imports the module):**
- `game_simulation_engine/minutes/minutes_check.py`
- `src/models/prop_board.py` (795 lines)
- `src/live/00_predict_points.py`

**Engine tests that exist but cannot run in a clean clone:** `test_simulation.py` (8 tests), `test_scoring.py` (21), `test_usage.py` (5), `test_rotations.py` (14), `test_assists.py`, `test_rebounds.py`, `test_minutes_model.py`, `test_minutes_distribution.py`, `test_minute_features.py`, `test_blowout.py`. In practice the core simulation has no running test coverage today.

**Engine and pricing modules whose tests do run:** `end_game`, `overtime`, `team_outcome`, `report_tables`, `contract_pricing`, `market_discrepancy`, `portfolio_optimization`, `dfs_portfolio_optimization`, `risk_management`.

**Static checks:** ruff counts are in §6. `mypy --explicit-package-bases game_simulation_engine contract_pricing_engine market_discrepancy_engine portfolio_optimization_engine risk_management models/shared` reports 7 errors in 4 files, all minor annotations except `dfs_portfolio_optimization.py:178-179`, where `list.append` is used in a tuple expression (a style smell, not a bug).

## 9. Areas requiring deeper investigation

1. **Recover `game_simulation_engine/data/loaders*.py`.** Confirm whether nba_api player logs include DNP rows. That settles A1-8 (rank and vacated features as leakage or train/live skew).
2. **Multi-game calibration backtest of the engine.** Measure overtime rate, margin and total SD, and home-win bias against reality (A1-19, A1-20, A1-21). Use strictly earlier `before` dates and constants frozen before the evaluation season (A1-10).
3. **Re-derive the minutes artifacts from one pipeline.** Save the model and its residual pool together, with a version stamp and the training date range (A1-2, A1-7).
4. **Decide the intended points-per-minute cap (2.0 versus 6.0)** and fix the code or the tests (A1-15).
5. **Fix `_running_miss`** before wiring play-by-play rebounds (A1-17), then reconcile the assist and rebound commit messages with `from_logs` (A1-27).
6. **Add market shrinkage or out-of-sample selection-bias control** before sizing real money (A1-23), and verify the DFS payout tables (A1-24).
7. **Leakage review of `src/features/minutes/teammate_minutes.py`** (1,869 lines) and `notebooks/nba/points/src/points_xgb/state_layer.py` (1,950 lines). They are large and I only sampled them.
8. **Repository surgery.** A history rewrite (git filter-repo) for data blobs, an `.gitignore` fix for `game_simulation_engine/data/` and `*.pem`, removal of the `.superpowers` caches, and a CI job running `pytest` with declared deps (A1-1, A1-37, A1-38).
