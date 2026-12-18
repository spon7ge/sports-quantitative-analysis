# Audit findings (reconciled)

Audited commit: `8f78219`. Agent 1 (analyst) raised 41 findings (A1-n). Agent 2 (independent auditor) re-checked all 41 and added 11 (A2-n). Agent 3 (this document) merged duplicates and settled the disagreements with further code inspection and the owner's out-of-repo backtest results. The full agent reports are in `appendix_agent1_analyst.md` and `appendix_agent2_auditor.md`.

Every finding was checked by an agent other than the one that raised it. No source file was modified.

**Status labels**
- **Confirmed defect:** shown to be wrong by code, by a run, or by data.
- **Risk:** a real mechanism whose size has not been measured.
- **Recommendation:** an improvement, not a defect.

**Severity scale.** It is calibrated for a single-user research repo whose output sizes real-money bets. Anything that makes probabilities or stakes wrong ranks highest. Hygiene problems rank lowest.

**Evidence outside git.** Some evidence comes from `/mnt/project-files/backtest_pinnacle/` (the owner's walk-forward engine backtest: 352 games and 959 graded props, 2026-10-23 to 2026-12-13, run with every model queried `before=D`) and `/mnt/project-files/home_court/results/team_hca.json`. These files are not in the repository. The backtest ran a slightly newer engine than `8f78219` (see the overview).

---

## Critical

### F-01: Prop edges the pipeline sizes are not real; the model's probabilities are badly overconfident against the market
- **Status:** confirmed defect (by backtest). **Confidence:** high. **Sources:** A1-23, A2-3, with backtest evidence added by Agent 3.
- **Code evidence:**
  - EV is computed straight from raw simulated probabilities with no market blend (`market_discrepancy_engine/market_discrepancy.py:115-118`).
  - The only filter is a minimum, `|EV| >= min_ev` (`:115-134`), with no ceiling on EV or on disagreement with the market.
  - main.ipynb cell 7 takes the top 50 candidates by EV, and cell 7's committed output staked on candidates with EV of 66-158%: Saddiq Bey assists Over 4.5 at 14.80 with the model at 17.4%, and NOP moneyline at 3.70.
  - DFS entries show about 250% EV, all built around one player.
- **Backtest evidence:**
  - `results_dec16_engine/props_betting.csv`: 709 prop bets at closing prices with average model EV **+16.7%** returned **−6.0%** ROI (SE 3.5%). At an EV threshold of 10%, 406 bets with average EV +25.6% returned −3.2%.
  - `props_calibration.csv`: when the model said 0.12 the outcome rate was 0.49, and when it said 0.83 the rate was 0.20. The closing price stayed near 0.48 throughout and tracked the outcome.
  - `summary.json`: in a logit of outcome on closing price and model, the model coefficient is −0.07 (p = 0.50) and the closing coefficient is 1.04 (p = 0.004). The model adds no information beyond the close.
- **Consequence.** Ranking by raw EV selects the bets where the model is most wrong. Expected-return figures ("Expected bankroll return 5.05%") are not credible.
- **Fix:** see roadmap R-01. Stop sizing sportsbook props on raw model EV. Shrink toward the de-vigged market (or Pinnacle), cap the disagreement, and require positive out-of-sample ROI or CLV on the backtest before re-enabling.

## High

### F-02: The simulated game margin is too wide, so moneyline and spread probabilities are pulled toward 50%
- **Status:** confirmed defect. **Confidence:** high. **Sources:** A2-1, A1-21, plus the owner's note at `limitations.md:161`.
- **Engine-implied margin SD:**
  - main.ipynb output (`home_win 0.4498`, margin −2.18) implies about 17.2 points.
  - The backtest's median implied SD is 17.4 (`games_graded.csv`, computed by Agent 3).
  - Agent 2's synthetic runs give 17.2-18.0.
- **Reality:** realised margin SD around the closing spread is **13.9** over the same 352 games, and the raw margin SD is 15.4.
- **Calibration:** `results_dec16_engine/win_calibration.csv` shows the model's 0.36 bin won 24% and its 0.63 bin won 77%. The model is underconfident on team results. Win Brier is 0.233 for the model against 0.211 for a normal(close spread, 13) baseline.
- **Totals:** totals are biased by −3.1 points (`summary.json`). The working-copy pace fix may address this; it is not yet in git.
- **Mechanism:**
  - Possessions are independent and alternate strictly (`simulation.py:243-264`), so the two teams' scores share only pace.
  - The blowout flag ignores the simulated score (F-09).
  - Overtime comes out at about 2% against about 6% in real games (`limitations.md:161`, main.ipynb output 0.0199).
- **Consequence.** Every underdog moneyline and spread looks +EV.
- **Fix:** R-04.

### F-03: The repository has no versioned calibration or backtest gate for the engine
- **Status:** confirmed. **Confidence:** high. **Source:** A2-2, refined by Agent 3.
- **Correction to Agent 2.** A walk-forward harness does exist (`/mnt/project-files/backtest_pinnacle/scripts/sim_bt4.py`, `analyze.py`), and it is what produced the evidence for F-01 and F-02. But it is outside git, hard-codes `/home/user/bt/...` paths, and nothing in the repo or tests checks distributional properties. `tests/test_simulation.py` covers mechanics only.
- **Consequence.** Model changes can silently worsen calibration, and F-01 and F-02 were never blocking.
- **Fix:** R-02.

### F-04: The engine's data-loader package was never committed, so a clean clone cannot run the engine
- **Status:** confirmed defect. **Confidence:** high. **Source:** A1-1, verified by A2 and Agent 3.
- **Evidence:**
  - `git check-ignore -v game_simulation_engine/data/loaders.py` gives `.gitignore:1:data/`.
  - The `!simulator/data/` exception at `.gitignore:2-3` points to the old package path.
  - The package is imported by `usage.py:7-8`, `scoring.py:6-7`, `assists.py:6-7`, `rebounds.py:7`, `possessions.py:43`, `rotations.py:6`, `rotations_helper.py:8`, `minute_features.py:5`, `scripts/run_minutes_model.py:13` and both notebooks.
  - Without it, 11 test modules fail to collect.
- **Resolution of A2's open question:** the files exist in the owner's working copy (`/mnt/project-files/game_simulation_engine/data/loaders.py`, 83 lines; `loaders_helpers.py`, 82 lines). This is a commit omission, not lost code. Three other engine files are also ahead of git (see the overview).
- **Fix:** R-03.

## Medium

### F-05: There is no home-court advantage, but it is smaller than first estimated
- **Status:** confirmed absent. **Confidence:** high. **Source:** A1-19.
- **Severity disagreement.** A1 rated it Medium with a "2-3 points" guess; A2 raised it to High. **Ruling: Medium.**
  - The owner's measurement (`home_court/results/team_hca.json`) gives a home margin of **+1.17 ± 0.81** over 368 games and an adjusted HCA of **1.46 ± 0.74**.
  - That is a real, systematic bias on every team market. It is smaller than the F-02 dispersion error, and spreads and totals already enter pace and pricing through the market.
- **Evidence:** there is no HCA term in `game_simulation_engine/`; the sides are symmetric apart from the coin flip at `simulation.py:243`.
- **Fix:** R-04 (add about +1.4 points to home expected margin through a scoring-rate shift, refit each season).

### F-06: Questionable and doubtful players always play full projected minutes
- **Status:** confirmed. **Confidence:** high. **Source:** A2-4.
- **Evidence:** only `out` and `ofs` remove a player (`rotations_helper.py:11`). "ques" and "doubt" both map to `questionable` (`:209`), which is computed (`rotations.py:59-64`) but never used. `play_prob` is never set (`minutes_distribution.py:183-186`), as `limitations.md:59` admits.
- **Consequence.** Teammates' props are understated in the worlds where the player sits, and injury-driven line moves look like edges.
- **Fix:** R-06.

### F-07: The live minutes model and its error distribution come from different fits
- **Status:** confirmed. **Confidence:** high. **Sources:** A1-2, A1-7.
- **Evidence:**
  - `models/saved_models/xgb_minutes_model.joblib` has depth 4, `early_stopping_rounds=10` and 14 features, including the typo `coach_roation_last_10`. That matches the one-shot `fit()` deleted in `f2d0206`.
  - Current code: depth grid (3, 5) (`minutes_model.py:28-32`), `early_stopping_rounds=50` (`:167`), 16 features (`:42-59`).
  - Residual pools come from the monthly walk-forward refits (`minutes_model.py:218-231`).
  - main.ipynb overrides `feature_columns` from the artifact, so two current features are silently unused.
  - No code writes the artifact.
- **Leakage:** the artifact was trained through 2024-25 and validated on 2025-26, so it does not leak into 2026-27 slates.
- **Fix:** R-07.

### F-08: Sportsbook and DFS books are sized separately, and risk limits are not aggregated
- **Status:** risk. **Confidence:** medium. **Source:** A2-5.
- **Evidence:** main.ipynb cells 7 and 8 have separate bankrolls of 1000, each with a 5% total cap and a 2% per-player cap. `risk_management` is never called from the notebooks. In the committed run, Saddiq Bey is at the sportsbook cap and in every top DFS entry.
- **Consequence.** If the bankroll is shared, effective per-player exposure is 4%, and the correlation between books is ignored.
- **Fix:** R-08.

### F-09: The blowout adjustment is drawn independently of the simulated score
- **Status:** confirmed mechanism. **Confidence:** high. **Sources:** A1-20, A2-7.
- **Evidence:** the flag is drawn before play at a fixed 20% (`simulation.py:173`, `blowout.py:13`). The shift does not depend on margin (`blowout.py:16-40`). It is also added on top of residual pools that, by the code's own comment, already contain blowouts (`blowout.py:20-22`).
- **Consequence.** Prop and spread correlation has the wrong structure, and starter tails are slightly inflated. This feeds F-02.
- **Fix:** part of R-04.

### F-10: Replays combine frozen odds with the newest lineups and rosters
- **Status:** risk. **Confidence:** medium. **Source:** A2-6.
- **Evidence:** main.ipynb freezes odds at `ODDS_AS_OF_MINUTE`, but `load_rotowire(LINEUP_DIR, team)` takes the newest snapshot (`rotations_helper.py:217`). The same is true of `load_teams_active_roster()` and `load_rotowire_starters()` (`minute_features.py:316-317`).
- **Consequence.** Any retrospective run knows news the market did not yet price, which biases replayed edges upward. Live runs are unaffected.
- **Fix:** R-09.

### F-11: Minutes rank features are computed over different player sets in training and live use
- **Status:** risk (mechanism confirmed, size unknown). **Confidence:** medium. **Source:** A1-8.
- **Evidence:**
  - Ranks are computed within the rows present for each (team, game) (`minute_features.py:86-96,136-145`).
  - The loader reads `data/silver/.../player_gamelogs.parquet` with no filter. Per `minutes_distribution.py:108-109`, those logs hold only appearances.
  - Live, `tonight` is the full active roster, including players listed OUT (they are dropped later, at `rotations.py:88`).
- **Fix:** R-07 (compute ranks on the roster available before the game in both settings).

### F-12: The test suite cannot be trusted as a signal, and nothing runs it
- **Status:** confirmed. **Confidence:** high. **Sources:** A1-12 to A1-18, A1-40, A1-41.
- **Result:** `pytest -p no:cacheprovider -o addopts="" --continue-on-collection-errors` gives **834 passed, 29 failed, 63 collection errors**. Cause of the 63 collection errors:
  - 34 modules test deleted packages (`tests/game_simulator/` 26, `tests/line_movement/` 8);
  - 11 fail on F-04;
  - 12 because psycopg2 is not installed (an environment limit);
  - 2 from undeclared pymc/pytensor;
  - 2 from deleted `src.live` modules;
  - 2 from duplicate basenames (`tests/models/test_points_calibration.py` vs `tests/points_xgb/…`, and `tests/test_scoring.py` vs `tests/points_xgb/test_scoring.py`), so one of each pair never runs.
- **Real failures among the 29:**
  - date-dependent `test_quote_tracker` (needs `keep_from=_WHEN`);
  - `RATE_CAP` 2.0 in code (`models/shared/oos.py:19`) against 6.0 in three tests: an intent decision is needed;
  - MLB scrapers fail when run as loose scripts (`mlb/paths.py:3`; the normal `-m` path works).
- **Real failures with the loader stubbed:** 3 rebound-counter tests. `_running_miss` (`rebounds.py:94-127`) never clears after a rebound. This is not used in production today.
- **No CI:** `.github/` is absent.
- **Fix:** R-05.

### F-13: The DFS payout tables are self-declared as unverified
- **Status:** confirmed (self-documented). **Confidence:** high. **Source:** A1-24.
- **Severity:** A1 rated it High; A2 rated it Medium. **Ruling: Medium.** The tables are flagged in code and in the notebook, and stakes are capped.
- **Evidence:** `portfolio_optimization_engine/dfs_portfolio_optimization.py:12-30` says "NOT VERIFIED AGAINST THE LIVE APPS … from memory".
- **Note:** the backtest's `dfs_robust.txt` shows leg hit rates of 0.53-0.57 that rise with the model threshold. That may be a genuine signal, but whether it clears break-even depends on exactly these payouts.
- **Fix:** R-10.

### F-14: Dependencies cannot be reproduced
- **Status:** confirmed. **Confidence:** high. **Sources:** A1-3, A1-4, A1-5.
- **Evidence:**
  - `requirements.txt` pins `sympy==1.14.0` with `mpmath==1.4.1`, but sympy needs `mpmath<1.4`, so pip fails with ResolutionImpossible.
  - `ngboost` is listed although the comment says to install it with `--no-deps`.
  - Imported but undeclared: sqlalchemy, pymc, pytensor, arviz, shap, cryptography, joblib, pytest.
  - `uv.lock` is an empty 52-byte stub, and `pyproject.toml` has no `[project]` table.
- **Fix:** R-05.

## Low

| ID | Finding | Evidence | Source |
|---|---|---|---|
| F-15 | The README describes the deleted `nba_simulator_v2`; `limitations.md` and `docs/*` contradict the code | README names 9 missing paths; `limitations.md:60,161,163,167,168` (no blowouts or end game, "0.9 ms/game"; measured about 8.4 ms per simulation) | A1-30, A1-31, A1-32 |
| F-16 | `before=None` silently uses all history | `simulation.py:145`, `usage.py:176`, `scoring.py:326-327`, `possessions.py:79-83` | A1-9 |
| F-17 | Partial scrapes are saved as if complete; a newer partial snapshot hides an older full one | `nba_pinnacle.py:412-425`; `contract_pricing.py:381-398` ignores the `error` field | A2-8 |
| F-18 | The started-game filter fails open when the tip time is missing; main.ipynb has no tip − lead guard | `src/scrapers/game_clock.py:3-4,47-50` | A2-9, A1-11 |
| F-19 | The end-phase loop has no progress guard (latent infinite loop if the policy has `seconds <= 0`) | `simulation.py:274-288`; the shipped CSV is safe | A2-10 |
| F-20 | Performance: about 8.4 ms per simulation, 48% of it in per-simulation pandas minutes sampling | `minutes_distribution.py:104-150`; `scoring.py:433-499` | A1-35 |
| F-21 | Assists and rebounds play-by-play paths exist but are unwired, although commit messages imply otherwise | `assists.py:150-162`, `rebounds.py:229-240` | A1-27 |
| F-22 | Repo bloat: 659 MiB pack of historical data blobs, 208 tracked numba/pytensor cache files, committed agent and scratch folders, notebook outputs with local `/Users/...` paths | `git count-objects -vH`; `.superpowers/scratch/pytensor/` | A1-36, A1-37, A1-38 |
| F-23 | Duplication: NBA and MLB scrapers (about 7,250 identical lines); three copies of the live predictor | `src/scrapers/{nba,mlb}/*`; `src/live/0{0,1}_predict_points.py` | A1-33, A1-34 |
| F-24 | Small modelling simplifications | Pace SD differs between the notebooks (A1-25); shot shift ignores margin (A1-26); OT possessions have no pace noise (A1-22); single-season cold start (A1-28) | A1 |
| F-25 | Constants were tuned on the 2026-27 season | `blowout.py:9-12`, `overtime.py:7-11`, `possessions.py:22-23`. This contaminates only retrospective scoring of 2026-27, not live use | A1-10 (downgraded by A2) |
| F-26 | `fractional_kelly` ignores push and void (dead code) | `src/models/odds.py:60-85`, no callers | A1-29 |
| F-27 | Security items | Covered in `SECURITY_AUDIT.md` | A1-39, A2-11 |

## Rejected or reframed claims

- **"Harness doesn't exist" (A2-2):** reframed. It exists outside git and is not a gate (F-03).
- **"HCA is about 2-3 points, High" (A1-19, A2):** measured at about 1.2-1.5. Ruled Medium (F-05).
- **"Real margin SD is about 12-13, commonly cited" (A2-1):** replaced with the measured 13.9 from the owner's own data. The conclusion is unchanged.
- **"As_of=None prices post-tip" (A1-11):** downgraded. Scrapers drop started games; what remains is F-18.
- **"No hard-coded credential" (A1-39):** imprecise. A public FanDuel web-client key is hard-coded (see `SECURITY_AUDIT.md`).
- **mypy "7 minor errors":** not meaningful as a quality signal, because `pyproject.toml:21-30` disables most pandas-relevant error codes.
- **"Vacated-minutes features leak" (part of A1-8):** these do not affect live predictions, because the shipped model lacks them (F-07).
- No finding by either agent was a pure false positive. Most disagreements were about severity.
