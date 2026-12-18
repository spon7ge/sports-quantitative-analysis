# Agent 2: Independent Auditor report

Repository: `/home/user/sports-quantitative-analysis` (HEAD `8f78219`). Read-only audit.

**Method.** I re-checked Agent 1's claims against the code, notebook outputs and git, and re-ran selected tests. All tests ran with `PYTHONDONTWRITEBYTECODE=1 ... pytest -p no:cacheprovider -o addopts=""`. The engine tests used Agent 1's out-of-repo stub for the missing data package (`-p a1_stubdata`). I also ran two new synthetic simulation experiments, kept outside the repo in `/tmp/audit/a2_scripts/`:
- `ot_check.py` measures OT rate, margin SD and home-win rate for two identical teams.
- `margin_noise.py` measures the margin SD that comes from possession noise alone.

For the history secret scan, I ran `git grep` across all 50 commits. Only file names were printed, and the one key-like hit is redacted below.

**Repo hygiene.** I ran no Python with `-I`. `git status --porcelain --ignored` was empty before and after my work, and I created nothing inside the repo.

**Severity scale.** It is calibrated for a single-user local research repo that informs real-money bets:
- **Critical/High:** wrong probabilities, leakage or sizing that can lose money or invalidate a backtest.
- **Low:** hygiene and documentation problems.

---

## 1. Verification of Agent 1 findings

| ID | Verdict | My evidence / reason | Sev (A1 → A2) |
|---|---|---|---|
| A1-1 data loader untracked | **VERIFIED** | `git check-ignore -v game_simulation_engine/data/loaders.py` → `.gitignore:1:data/`. The directory does not exist in this clone. 15 import sites: `usage.py:7-8`, `scoring.py:6-7`, `assists.py:6-7`, `rebounds.py:7`, `possessions.py:43`, `rotations.py:6`, `rotations_helper.py:8`, `minute_features.py:5`, `scripts/run_minutes_model.py:13`, 3 tests. `simulation.py` itself imports cleanly, but every `SimulateGame` caller needs these classes. The stale exception `!simulator/data/` is at `.gitignore:2-3`. | High → **High** (not Critical: the owner probably has the files locally, but they have no backup or history) |
| A1-2 shipped minutes model is old one-shot fit | **VERIFIED** | Loading the artifact gives `max_depth=4`, `early_stopping_rounds=10`, 191 rounds, `best_iteration=180`, and 14 features including `coach_roation_last_10`. Code has grid depths (3, 5) (`minutes_model.py:28-32`), `early_stopping_rounds=50` (`:167`) and 16 features (`:42-59`). main.ipynb cell 2 overrides `feature_columns`. | → **Medium** (provenance / skew; not leakage for 2026-27) |
| A1-3 requirements unsatisfiable | **VERIFIED** | `importlib.metadata.requires('sympy')` → `mpmath<1.4,>=1.1.0`; `requirements.txt` pins `mpmath==1.4.1`; `/tmp/audit/pip.log:1`. | → **Low** (single user) |
| A1-4 undeclared imports | **VERIFIED** (spot-checked sqlalchemy `src/utils/db.py:19`, cryptography in kalshi) | | Low |
| A1-5 empty lock / no `[project]` | **VERIFIED** | `uv.lock` is 52 bytes. `pyproject.toml` has a top-level `requires-python` key but no `[project]` table. | Low (RECOMMENDATION) |
| A1-6 MLB loose-script import | **VERIFIED** | `mlb_novig.py:493-496` plus `mlb/paths.py:3`. `nba/paths.py` is identical. My run gave **8** failed and 2 passed (A1 reported 7). `run_all_odds.py:177` launches scrapers with `-m`, so the normal path is unaffected. | → **Low** |
| A1-7 residual pool ≠ live model errors | **VERIFIED** (mismatch) | `MinutesDistribution` pools come from walk-forward refits (`minutes_model.py:218-231`, `minutes_distribution.py:37-75`), and those residuals are applied around the old artifact's projections. | Medium |
| A1-8 minutes features use post-game participation | **PARTIALLY VERIFIED** (mechanism confirmed, magnitude unknown) | Ranks are taken within the `(team_id, game_id)` rows present (`minute_features.py:86-96,136-145`). The repo itself says logs hold only appearances (`minutes_distribution.py:108-109`: "residual pools hold only games a player appeared in"), so in training the ranked set is who actually played. Live, `tonight` is the whole active roster **including players Rotowire lists as OUT** (main.ipynb cell 1 `slate_for`; OUT players are dropped only later, in `Rotations.project`, `rotations.py:88`). So an injured star lowers his teammates' rank live, while in training his absence raised them. The `vacated_*` part does not apply to the shipped model, which lacks those features (A1-2). `Rotations.redistribute_vacated` partly compensates. | → **Medium** |
| A1-9 `before=None` silently uses everything | **VERIFIED** | `simulation.py:145`, `usage.py:176`, `scoring.py:326-327`, `possessions.py:79-83`, `rotations.py:19`. Both notebooks pass `before`. | Low (hardening) |
| A1-10 constants tuned on 2026-27 | **PARTIALLY VERIFIED** | Comments at `blowout.py:9-12`, `overtime.py:7-11`, `possessions.py:22-23`. `possessions.backtest()` sets `sd` from all loaded games of the season (`possessions.py:189-233`). This contaminates only a *retrospective* evaluation of 2026-27. Live use for tonight relies on past data only. | → **Low** |
| A1-11 `as_of=None` prices post-tip snapshots | **VERIFIED but downgraded** | The docstring (`contract_pricing.py:232-235`) admits it. Every NBA scraper, however, filters games that have started (`src/scrapers/game_clock.py`, imported by all `nba_*.py` scrapers), so a post-tip snapshot normally no longer contains the game. The remaining risk is the fail-open case (A2-9). | → **Low** |
| A1-12 `tests/game_simulator` dead | **VERIFIED** | `conftest.py:6` points to `nba_game_simulator/src`, which does not exist. | Low |
| A1-13 `tests/line_movement` dead | **VERIFIED** | Only `closing.py` exists under `notebooks/nba/line_movement_analysis/src/line_movement/`. | Low |
| A1-14 tests referencing missing files | **VERIFIED** (spot-checked: `sql/` absent, `src/live/minutes_live.py` absent, `nba_simulator_v2` absent) | | Low |
| A1-15 RATE_CAP 2.0 vs tests 6.0 | **VERIFIED** | `models/shared/oos.py:19` (changed in `14f3bbe`). Re-ran: `test_capped_rate_clips_at_six...` and `test_constant_knots...` fail. This is the legacy points stack, not the game engine. | → **Low** (an open question on intent) |
| A1-16 date-dependent quote-tracker test | **VERIFIED** | Re-ran: `[24.5, 29.5] != [29.5]`. `quote_tracker.py:73-80` defaults to `datetime.now`, and the test (`test_quote_tracker.py:44-54`) passes no `keep_from`. | Low |
| A1-17 rebound counter fails own tests | **VERIFIED** | Re-ran with the stub: the 3 named tests fail (`rim_n` 2 ≠ 1, …). `_running_miss` (`rebounds.py:94-127`) clears only on a make or an unmapped miss, never on a rebound row. It is unused in production (`from_logs` stays on the box score). | Low |
| A1-18 stale props filename / notebook books test | **VERIFIED** | `test_nba_props_output.py:12` vs `nba_props.py:23`. | Low |
| A1-19 no home-court advantage | **VERIFIED** | No HCA term exists in `game_simulation_engine/` (grep hits only the minutes feature `is_home`). Sides are symmetric apart from the coin flip at `simulation.py:243`. `limitations.md:16,97,110,165,176` lists it as a known gap. The synthetic run gives a home-win rate of 0.47-0.48 for identical teams (the coin flip plus noise). | Medium → **High** (it directly biases every moneyline and spread; see A2-1) |
| A1-20 blowout independent of score | **VERIFIED** | The flag is drawn before play (`simulation.py:173`), and the shift does not depend on the margin (`blowout.py:16-40`). This also feeds A2-1 and A2-7. | Medium |
| A1-21 overtime under-predicted | **VERIFIED** (stronger than A1's "weak evidence") | The output shows 0.0199 (main.ipynb line 1590). The author's own note says about 2% against about 6% real (`limitations.md:161`). My synthetic replication gives 2.7% ± 0.3% with the fitted EndGamePolicy and 2.1% without it. | → **Medium** (part of A2-1) |
| A1-22 OT possessions without noise | **VERIFIED** | `simulation.py:263`. | Low (preference) |
| A1-23 raw EV ranking / winner's curse | **VERIFIED, upgraded** | The committed run *staked* the effect: candidates with EV 66-158% (main.ipynb lines 3106, 4247-4261: Saddiq Bey assists O4.5 at 14.80 with model 17.4%, NOP ML at 3.70 with EV 66%), giving "Staked: 50.00" (line 4070). DFS entries show EV of about 250%, and every top entry contains Saddiq Bey (lines 4997, 5365-5396). No filter on market disagreement exists (`market_discrepancy.py:115-134` only applies `min_ev`). | Medium → **High** |
| A1-24 DFS payout tables unverified | **VERIFIED** | `dfs_portfolio_optimization.py:12-31`. The notebook also prints a warning (main.ipynb cell 8 comment). | High → **Medium** (self-flagged, values plausible, limits of 5% total; still real-money exposure if trusted) |
| A1-25 slate vs main pace SD | **VERIFIED** | slate.ipynb passes `pace_sd=possessions.sd` without `backtest()`, so it uses 4.0 instead of 3.78. | Low (negligible effect) |
| A1-26 shot shift ignores margin | **VERIFIED** | `end_game.py:304-306,327-330`. | Low |
| A1-27 pbp assists/rebounds unwired | **VERIFIED** | Comments in main.ipynb cell 2 and `from_logs`. | Low |
| A1-28 single-season cold start | **VERIFIED** (RECOMMENDATION) | | Low |
| A1-29 `fractional_kelly` ignores push | **VERIFIED** | `src/models/odds.py:60-85`, no callers. It is correct for half-point lines. | Low (latent) |
| A1-30 README describes deleted program | **VERIFIED** | `nba_simulator_v2` is absent, and README mentions it 9 times. | Low |
| A1-31 `limitations.md` stale | **VERIFIED, with nuance** | Lines 60, 161, 163, 167 and 168 are stale as A1 says. Line 161 also holds a *still-true* warning ("about 2% overtime… margins were wider than real… win probabilities… too close to 50%") that A1 did not carry into its model-risk section (see A2-1). | Low |
| A1-32 docs reference missing artifacts | **VERIFIED** | Checked 5 paths named in `docs/system_architecture.md`; all are missing. | Low |
| A1-33 NBA/MLB scraper duplication | **VERIFIED** (spot-check: pinnacle diff is 82 lines over 1,344) | | Low (maintainability) |
| A1-34 duplicate live predictors | **VERIFIED** (`00` vs `01`: 20 diff lines) | | Low |
| A1-35 hot loops | **PARTIALLY VERIFIED** | My synthetic 3,000-simulation runs took about 10 ms per simulation, which is consistent. I did not re-profile. | Low (performance only) |
| A1-36 `/Users/...` paths in outputs | **VERIFIED** (4 in main.ipynb, 233 in backtest.ipynb) | | Low |
| A1-37 659 MiB pack | **VERIFIED** (`git count-objects -vH`) | | Low |
| A1-38 tracked pytensor cache | **VERIFIED** (208 files) | | Low |
| A1-39 secrets: none, `.pem` gap | **PARTIALLY VERIFIED** | The `.pem` gap is real (`kalshi_scraper.py:34`; `.gitignore` has no `*.pem`). "No hard-coded credential" is imprecise: a FanDuel public web-client API key is hard-coded at `src/scrapers/nba/nba_fanduel.py:75` and `mlb/mlb_fanduel.py:57` (value redacted). It is a site-public key, not the user's secret. | Low |
| A1-40 tests parse notebook/source text | **VERIFIED** | `tests/test_portfolio_notebook.py:85` and `tests/test_dfs_portfolio_optimization.py:130` `exec` code extracted from `main.ipynb`. | Low |
| A1-41 duplicate test basenames | **VERIFIED** | Both pairs exist, there is no `__init__.py` under `tests/`, and the log shows the "unique basename" hint (`a1_pytest_full2.log:468,669`). | Low-Medium (tests silently never run) |

A1 strengths re-checked:
- **#4 point-in-time quotes:** agree.
- **#5 odds math:** agree. `american_to_decimal`, `american_to_implied_probability` and `remove_vig` (`src/models/odds.py:8-41`), `american_decimal` (`quotes.py:74-83`), DFS `_american_prob` (`dfs_portfolio_optimization.py:63-65`) and EV (`comparisons.py:14-16`) are all correct.
- **#6 optimizer:** agree. It is long-only, caps are enforced, the result is re-verified after solving (`portfolio_optimization.py:273-279`), and division by zero is guarded (`:236-238`).
- **#8 reproducibility:** agree.

One caveat on A1's static checks: `pyproject.toml` disables mypy's `attr-defined`, `arg-type`, `index`, `union-attr`, `return-value`, `assignment`, `operator` and `call-overload` error codes. A1's "mypy reports 7 minor errors" therefore says little about type safety.

---

## 2. New findings

### A2-1: The engine's game-margin distribution is about 35-40% too wide, which pulls moneyline and spread probabilities toward 50%. **High.** POTENTIAL RISK (structural mechanism CONFIRMED; real-data magnitude Medium confidence)

**Evidence:**
- **Committed real-data run.** main.ipynb lines 1582-1590 give `home_win 0.4498`, `margin −2.18`, `overtime 0.0199`. Under a normal approximation, P(margin>0)=0.4498 with mean −2.18 implies an SD of about **17.2 points** (about 15.7-19.1 over the Monte Carlo SE).
- **Synthetic, full model** (`a2_scripts/ot_check.py`, two identical teams, 3,000 sims): non-OT margin SD 17.6 without the end-game policy and 18.0 with it; OT rate 2.1-2.7%.
- **Synthetic, possession noise only** (`a2_scripts/margin_noise.py`: fixed minutes, near-fixed rates, `pace_sd=0`, no blowout): margin SD **17.2**, team-points SD 12.25, home/away points correlation **0.00**.
- **Author's note:** `limitations.md:161` says "margins were wider than real. Win probabilities likely come out a little too close to 50%."

**Explanation.**
- Possessions alternate strictly and are independent (`simulation.py:243-264`), so the two teams' scores are uncorrelated apart from shared pace.
- In real NBA games the final margin around the closing spread has an SD of about 12-13 points. That is a commonly cited figure; confirm it against the repo's own closing-line data (`scripts/write_nba_closing_lines.py`).
- Real games also contain score-dependent effects: garbage time, blowout benching tied to the actual margin, and end-game behaviour. The engine has only the end-game part, and A1-20's blowout flag is not tied to the margin.

**Consequences.**
- A favourite of 6 points is about 69% to win with SD 12, but only about 64% with SD 17.
- Every underdog moneyline, underdog spread and alternate spread or total therefore looks systematically +EV.
- Together with A1-19 (no HCA), this biases every team market the portfolio may buy. The committed run staked NOP ML at 3.70 with the model at 45% (EV +66%).
- Player-prop and spread correlations built on these draws inherit the wrong joint structure.

**Fix.**
1. Build the calibration harness (A2-2), then compare simulated margin and total SD and the OT rate with actual results.
2. Correct the structure: tie the blowout or garbage-time minutes to the simulated margin and add a game-level shared component. As a stop-gap, rescale the margin about its mean before pricing team markets.
3. Exclude team markets from sizing until the calibration matches.

### A2-2: The simulation that drives real-money sizing has no out-of-sample calibration or backtest harness. **High.** CONFIRMED gap. Confidence High.

**Evidence:**
- `SimulateGame` is referenced only by the notebooks, `contract_pricing.py`, `team_outcome.py`, `dfs_portfolio_optimization.py` and `tests/test_simulation.py` (grep).
- `limitations.md:174` lists "Backtest harness … Brier score, reliability plot … closing lines" as the top unbuilt item.
- The only backtest in the engine is the pace backtest (`possessions.py:189-233`).
- `tests/test_simulation.py` (8 tests) checks mechanics only: shared blowout draw, OT five, defense wiring. Nothing checks distributional properties.

**Consequences.** Nobody has measured the win, spread, total or prop calibration or the CLV of the bets this pipeline sizes. A1-19, A1-20, A1-21, A1-23 and A2-1 cannot be ranked or bounded.

**Fix.** Run a walk-forward harness over past slates, with `before=game_date`, constants frozen before the evaluation window (A1-10), and odds as of tip − lead time. Report Brier and log loss against de-vigged closing lines, PIT histograms for props, and simulated CLV. Gate sizing on it.

### A2-3: Nothing stops the pipeline from staking on implausible model-versus-market disagreements. **High.** CONFIRMED (code plus committed output). Confidence High.

**Evidence:**
- `market_discrepancy.py:115-134` filters only on `|EV| ≥ min_ev`. There is no upper bound on EV or probability edge, and no check against de-vigged peer prices, although `sportsbook_differences` and Pinnacle quotes are available in the same report.
- main.ipynb cell 7 takes the top 50 by EV, and cell 8 builds DFS entries from the highest `p_cond` legs.
- The committed run staked $50 on 11 positions with EV between 66% and 158% (lines 4247-4261) and $24.50 on DFS entries with EV of about 250% (line 5365 onward).

**Explanation.** A 100%+ EV on a liquid prop is almost always model error: minutes, role, injury news, or A2-1. Ranking by EV selects exactly these errors, which is A1-23's mechanism. The 1% position and 2% per-player caps bound the damage, but expected-return figures such as "Expected bankroll return 5.05%" are wildly overstated.

**Fix.**
- Cap |model − de-vigged consensus| (for example ≤ 5-8 pp), or require the edge to persist after shrinking toward the market (for example 70/30).
- Prefer markets where Pinnacle is available.
- Log flagged outliers for review instead of sizing them.

### A2-4: Questionable and doubtful players are always simulated as playing full projected minutes. **Medium.** CONFIRMED (documented limitation). Confidence High.

**Evidence:**
- Only `out` and `ofs` remove a player (`rotations_helper.py:11`).
- "ques" and "doubt" both map to `questionable` (`rotations_helper.py:209`). That flag is computed (`rotations.py:59-64`) but never used.
- `play_prob` is never set, so `_draw_dressed` makes everyone play (`minutes_distribution.py:183-186`). `limitations.md:59` confirms "nothing fills yet."

**Consequences.**
- A doubtful player gets a full share of minutes and usage in every simulation.
- His teammates' minutes and usage, and so their props, are understated in the worlds where he sits.
- The team-strength estimate is overstated.
- Lines moved on injury news then look like "edges" on the teammates.

**Fix.** Map Rotowire badges to `play_prob` (for example questionable 0.5, doubtful 0.15, calibrated historically), or skip sizing on games with unresolved news.

### A2-5: Sportsbook and DFS books are sized independently and `risk_management` is not wired in, so per-player and total limits are not aggregated. **Medium.** POTENTIAL RISK. Confidence Medium.

**Evidence:**
- main.ipynb cell 7 has `PORTFOLIO_BANKROLL=1000`, `MAX_TOTAL=0.05` and `MAX_PER_PLAYER=0.02`.
- Cell 8 has `DFS_BANKROLL=1000`, `DFS_MAX_TOTAL=0.05` and `DFS_MAX_PER_PLAYER=0.02`, with a separate `optimize` call.
- `risk_management.measure_exposure` and `limit_breaches` are not called from either notebook (grep).
- In the committed run, Saddiq Bey is at the 2.00% cap in the sportsbook book (output after line 4261), and every top DFS entry also contains Bey.

**Consequences.** If both books draw on the same money:
- per-player exposure reaches 4% and game exposure 10%;
- the covariance between books (same simulation draws, same model error) is ignored.

**Fix.** Size both books in one optimizer call over the stacked return matrix, or at least run `measure_exposure` and `limit_breaches` on the combined positions before staking.

### A2-6: Replays mix frozen odds with the newest news and rosters (look-ahead in retrospective runs). **Medium.** POTENTIAL RISK. Confidence Medium.

**Evidence:**
- main.ipynb freezes odds at `ODDS_AS_OF_MINUTE="2026-12-14T19:00"` (`main.ipynb:2886`).
- It still loads:
  - the newest Rotowire lineup with no date (`load_rotowire(LINEUP_DIR, team)`, `main.ipynb:187`; the default "newest snapshot (live)" at `rotations_helper.py:217`);
  - the newest active roster (`load_teams_active_roster()`);
  - the newest starters (`build_live_features` → `load_rotowire_starters()`, `minute_features.py:316-317`);
  - full-season logs for `possessions.backtest()`.
- slate.ipynb filters lineups to the slate *date* (`load_rotowire(..., date=SLATE_DATE)`) but takes the newest snapshot of that day, not the newest at or before each game's odds cutoff.

**Consequences.** When the notebook runs later than the odds cutoff, the model knows lineup and injury news the market did not yet reflect, and it reports "edges" that were not available. Results of any such replay or backtest are biased upward. Live runs where everything is "now" are unaffected.

**Fix.** Give every loader an `as_of` and select snapshots with `fetched_at ≤ odds cutoff` (`load_rotowire(..., first_confirmed=True)` already exists for backtests).

### A2-7: The blowout shift double-counts variance and is mis-correlated. **Low.** CONFIRMED mechanism. Confidence Medium.

`blowout.py:20-22` notes that the residual pools "already hold blowouts", then adds a second, independent ±shift: starters −2.4 or +0.6 minutes, roughly SD ≈ cut·√(r(1−r)) ≈ 1.2 minutes. This variance does not depend on the simulated margin (A1-20). It slightly inflates starter-minute variance and fattens starters' prop tails; it is small next to a residual SD of about 5-6 minutes. **Fix:** remove the shift or condition it on the simulated margin.

### A2-8: Partial scrapes are saved, and later used, as if complete. **Low-Medium.** POTENTIAL RISK. Confidence Medium.

**Evidence:**
- A failed game page is kept as `{"error": ..., "props": []}` (`nba_pinnacle.py:412-425,1089-1101,1125-1137`).
- No consumer reads `error` (grep over `arbitrage.py`, `snapshot_io.py`, `contract_pricing_engine`, `market_discrepancy_engine`, `portfolio_optimization_engine`).
- `_latest_snapshot` (`contract_pricing.py:381-398`) takes the newest file at or before the cutoff, so a newer partial snapshot hides an older complete one.
- `missing_books` reports only books with no file at all.
- Broad handlers that return empty results, e.g. `nba_pinnacle.py:640-653,686,802-823` and `nba_prizepick.py:618,967`.

**Consequences.** Markets silently vanish, and best-price and cross-book comparisons are distorted.

**Fix.** Stamp snapshots with per-game status and skip or flag degraded snapshots in `_latest_snapshot`.

### A2-9: The started-game filter fails open, and main.ipynb has no tip-time guard. **Low.** CONFIRMED (by design). Confidence Medium.

- `game_clock.py:3-4` treats a missing or unparseable start as "not started", and `parse_start` (around `game_clock.py:47-50`) treats naive timestamps as UTC.
- slate.ipynb derives tip times (`slate_portfolio.py:28-45`) and caps the cutoff at tip − lead. main.ipynb does neither.
- A game without a start time can therefore be priced from in-play odds.

**Fix.** Require tip − lead ≤ cutoff in main.ipynb as well, and drop quotes for games whose start time is unknown.

### A2-10: The end-phase loop has no progress guard. **Low.** CONFIRMED (latent).

`simulation.py:274-288` subtracts `open_seconds` or `foul_seconds` from the policy table. A refit that writes 0 or NaN would loop forever; the shipped CSV is safe (min `seconds` 3.18, no NaN). **Fix:** validate positive finite seconds in `EndGamePolicy.__init__`.

### A2-11: Postgres TLS uses `sslmode=require`, which encrypts but does not verify the server. **Low.** CONFIRMED.

`src/utils/db.py:57`. A MITM could read or alter odds snapshots and the database credentials. **Fix:** `sslmode=verify-full` with the provider's CA bundle.

---

## 3. Security review

- **Secrets in tree and history.** The history scan (50 commits, non-notebook text) for PEM private keys, `postgres://user:pass@`, bearer tokens, `sk-` and AKIA keys, long cookie headers and `api_key/secret/token/password = "<16+ chars>"` found **one** hit. It is the FanDuel public web-client key, value redacted (`nba_fanduel.py:75`, `mlb_fanduel.py:57`).
  - It is not a user secret, but A1's statement is imprecise.
  - No `.env`, `.pem`, cookie or `storage_state` file was ever committed (`git log --all --name-only`).
  - SGO, DB and Kalshi credentials come from the environment or `.env`, and `.env` is ignored.
  - **Gaps:** no `*.pem` rule (Kalshi defaults to `./kalshi_private_key.pem`, `kalshi_scraper.py:34`); no `.env.*` pattern.
  - `tests/scrapers/test_sgo_api_key.py` is a source-string guard only, as A1 said.
- **Unsafe deserialization.** `joblib.load` of tracked pickles happens in `minutes_distribution.py:215`, `minutes_model.py`'s artifact path, and main.ipynb cell 2. The trust boundary is the repo itself, so this is acceptable for the owner's own artifacts. Do not load pickles from forks or downloads. There is no `pickle.load`, `yaml.load`, `torch.load`, `eval` or `exec` on external data in production code.
  - `box.eval(expr)` at `dfs_portfolio_optimization.py:156` uses expressions from the fixed `PRIZEPICKS_STATS`/`UNDERDOG_STATS` maps (scraped `stat_type` is mapped, not evaluated), so it is safe.
  - The test files that `exec` notebook source are local and trusted.
- **Subprocess.** `run_all_odds.py:177-181` uses list-form `Popen([python, "-m", module])` with module names from code. There is no `shell=True`.
- **SQL.** Identifiers are interpolated from code constants or from columns aligned to the table schema (`db.py:272-279`, `load_snapshots.py:712`, `backfill_player_props.py:165`). Values are parameterized (`:league`, `execute_values`). No injection path was found.
- **TLS.** No `verify=False` anywhere. Postgres `sslmode=require` does not verify the server (A2-11).
- **Path traversal.** Snapshot paths are built from book names in code and dates in ISO format. Not applicable.
- **Scraping practices (neutral note).** The PrizePicks scraper bypasses DataDome/PerimeterX with curl_cffi TLS impersonation, Playwright captcha flows and CDP attach to the user's own browser (`nba_prizepick.py:5,28-40,138-151`), and persists session cookies to `data/props/prizepicks/.session_cookie.txt` (ignored, `:90-93`). DraftKings uses `impersonate="chrome"` (`nba_draftking.py:444`), and FanDuel uses a spoofed browser UA plus the site key. These likely conflict with operator terms. Because the same identities are probably used for real-money wagering, the account-restriction risk is practical as well as legal.
- **Personal data.** Commit metadata contains the author's personal email and a laptop hostname. `/Users/<user>` paths appear in notebook outputs (A1-36). No other PII was found in tracked text.

## 4. Reliability and error handling

- There are 103 `except Exception` handlers in production code and no bare `except:`. Most log and continue; the empty-result returns cluster in the Pinnacle and PrizePicks scrapers (A2-8).
- `load_snapshots.py:700-716` returns `None` on any database error, both when creating the engine and when running the query.
- **Stale prices:** handled well in the discrepancy engine (`max_quote_age=30 min`, `quotes.py:189-193`). The quote age is the snapshot's `fetched_at`, not the per-market update time.
- **Timezones:**
  - Pricing rejects naive `fetched_at` and `as_of` (`contract_pricing.py:246-247,394-395`; `quotes.py:43-51`). Good.
  - Archive file names are interpreted as `America/Los_Angeles` (`contract_pricing.py:29,386-388`). An hour is ambiguous at the DST fall-back, which is negligible.
  - `game_clock` treats naive starts as UTC (A2-9).
- **Validation:** the pricing and optimizer inputs are validated thoroughly. The scraped payloads behind them have no schema check, and the `error` field is ignored (A2-8).
- **Latent crash:** `minutes_model._inner_split` raises `IndexError` for windows with fewer than 20 game days (`minutes_model.py:191-196`). Low.

## 5. Testing gaps

1. **No statistical or property tests of engine output.** Nothing checks margin SD, OT rate, home-win rate, prop calibration, or minutes summing to 240 on real data. This is the root of A2-1 and A2-2.
2. **The core engine cannot run in a clean clone** (A1-1). In practice, `usage`, `scoring`, `assists`, `rebounds`, `rotations` and `minute_features` have zero running coverage. With the stub, 3 real rebound failures remain (A1-17).
3. **Tests exec notebook source** (`test_portfolio_notebook.py:85`, `test_dfs_portfolio_optimization.py:130`). They fail on any notebook edit, and they test notebook glue rather than library behaviour.
4. **Date dependence:** `test_quote_tracker.py` (A1-16). `tests/scrapers/test_nba_pinnacle.py:116` builds fixtures from `datetime.now`, which combined with `game_has_started` filtering could become time-sensitive. Not observed failing; unverified.
5. **Silently skipped tests:** duplicate basenames (A1-41) and about 40 dead modules (A1-12, A1-13, A1-14) hide real regressions in noise. Nothing runs the suite automatically.
6. **No tests** for `minutes_check.py`, `src/models/prop_board.py` or `src/live/00_predict_points.py` (A1), or for the interaction between `questionable` and `play_prob` (A2-4).

## 6. Rejected, downgraded, or preference-only claims

- **A1-11** downgraded to Low: scrapers already drop started games (`game_clock`), so `as_of=None` rarely yields post-tip prices for the game.
- **A1-10** downgraded to Low: it affects only retrospective evaluation of 2026-27, not live use. "Holdout" contamination is the right framing; "leakage" into live predictions is not.
- **A1-24** downgraded from High to Medium: the tables are self-flagged, the notebook warns, the values are plausible and stakes are capped. It remains a real-money risk if trusted.
- **A1-3, A1-5, A1-6** are reproducibility issues; Low for a single-user repo. A1-6 affects only direct `python mlb_x.py` runs, not the `run_all_odds` path.
- **Preference or maintainability, not correctness:** A1-22, A1-25, A1-26, A1-33, A1-34, A1-35, A1-36, A1-37, A1-38, A1-40.
- **A1-39 / A1 strength #10** ("no hard-coded credentials") is imprecise: the FanDuel public client key is hard-coded. It is not sensitive, but it is a credential.
- **A1-8:** the `vacated_min_same_position`/`n_out_same_position` part does not affect live predictions, because the shipped model lacks those features (A1-2). The rank-feature skew remains.
- **A1 "Engine tests cannot run" list:** `test_blowout` and `test_minutes_distribution` partly pass with the stub; the claim holds only for a clean clone. This is a nuance, not an error.
- **Upgraded:** A1-19 (Medium → High), A1-23 (Medium → High) and A1-21 (stronger evidence). A1 understated the financial impact of the simulation's dispersion and selection effects, which the committed notebook outputs show directly.

## 7. Open questions

1. Does the owner still hold `game_simulation_engine/data/{loaders,loaders_helpers}.py` locally? If not, only `git show 265fdf5:simulator/data/loaders.py` survives, and it is an older version.
2. What is the actual SD of the simulated margin on real slates, compared with the realised margin around the closing spread? (A2-1; a run over slate.ipynb outputs would settle it.)
3. Are the sportsbook and DFS bankrolls the same money? (A2-5)
4. Was the committed main.ipynb run executed after 19:00 PT on 2026-12-14? That would make it an A2-6 replay with fresher news than the odds. And had LAL@NOP tipped by then? (The scrapers' started-game filter suggests not.)
5. Is the intended points-per-minute cap 2.0 or 6.0? (A1-15)
6. Does nba_api `PlayerGameLogs` include DNP rows in the loader the owner uses? The repo's own comment says no (`minutes_distribution.py:108-109`), which supports A1-8.
