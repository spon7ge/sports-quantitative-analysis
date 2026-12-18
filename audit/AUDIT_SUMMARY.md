# Audit summary

Commit `8f78219` (2026-12-14). Three-agent, read-only audit: an analyst, an independent auditor who re-checked every claim, and a lead who reconciled the two against the code and the owner's backtest results. No source file was changed.

## Overall assessment

**The engineering is better than the edge.** The pipeline from simulation through pricing, screening and sizing is well structured:
- strict `before` filtering and lagged features;
- correct odds math;
- careful point-in-time quote handling;
- a defensive optimizer with good tests.

But the owner's own walk-forward backtest shows that the probabilities feeding the sizer are not yet trustworthy:
- **Props:** 709 bets at closing prices with average model EV of +17% returned **−6% ROI**. In calibration bins where the model said 12%, outcomes hit 49%. The model adds no information beyond the closing price (logit p = 0.50).
- **Team markets:** the simulated margin is too wide (SD about 17.5 against 13.9 realised), so win probabilities are pulled toward 50% and underdogs look like value.

In its current state the system should be treated as a research tool, not as something to bet from. That is fixable without a rewrite.

## What it does

It scrapes 10 odds and lineup sources, builds NBA game logs and play-by-play, and simulates each game possession by possession (pace, minutes, usage, shooting, assists, rebounds, end game, overtime). It then prices props and team markets from the draws, compares them with the books, and sizes sportsbook and pick'em portfolios. It runs locally from notebooks. There is no server, so web-style categories (authentication, API design) do not apply.

## What is done well

- **Leakage discipline:** every component filters `game_date < before`, and features are `shift(1)`. The one-shot minutes fit was removed to protect the holdout.
- **Odds and settlement math is correct:** de-vig, American/decimal conversion, push and void, EV.
- **Point-in-time quotes:** cutoff, staleness, and timezone-aware timestamps are enforced.
- **The portfolio optimizer** validates its inputs, repairs PSD covariance, and re-checks constraints after solving.
- **Fitted constants** carry out-of-sample provenance notes.
- **Simulations** are reproducible under a seed, and regulation minutes sum exactly to 240.
- **Secrets** come from the environment, and none has ever been committed.

## What is broken or dangerous (top 6)

1. **F-01 (Critical):** bets are ranked on raw model EV with no market anchor or edge cap. The committed run staked on 66-158% "edges". The backtest shows those edges are model error.
2. **F-02 (High):** the margin distribution is too wide and overtime is too rare, which biases every moneyline and spread.
3. **F-04 (High):** `game_simulation_engine/data/` is matched by `.gitignore` `data/` and was never committed. A clean clone cannot run the engine. The owner's working copy has the files, and is also ahead of git in 3 engine files.
4. **F-03 (High):** the backtest harness that revealed 1 and 2 lives outside git and gates nothing.
5. **F-06, F-07, F-08 (Medium):**
   - Questionable and doubtful players always play.
   - The live minutes model is an older fit than its error distribution.
   - Sportsbook and DFS limits are not aggregated.
6. **F-12 (Medium):** 834 tests pass, but 63 modules fail to collect (about 40 target deleted code) and 29 fail, with no CI. The suite is not a usable signal.

## Technical debt in one line

Unreproducible dependencies, `sys.path` imports, stale docs (the README describes a deleted program), about 7,250 duplicated scraper lines, a 659 MiB git history of data blobs, and tracked caches and agent scratch. See `TECHNICAL_DEBT.md`.

## Security

No critical or high issues. Minor items:
- no `*.pem` ignore rule, next to a Kalshi key path that defaults to the repo root;
- Postgres TLS that doesn't verify the server;
- a hard-coded FanDuel public client key;
- trusted-only pickle loading;
- scraping that impersonates a browser, with account-restriction risk.

See `SECURITY_AUDIT.md`.

## Priorities

| Priority | Items |
|---|---|
| **P0** | R-03 commit the missing engine files · R-01 anchor probabilities to the market, cap edges, pause prop sizing · R-02 put the backtest in the repo as a gate |
| **P1** | R-04 fix margin, HCA, blowout and OT · R-05 repair the tests, dependencies and CI · R-06 injury probabilities · R-07 one minutes pipeline · R-08 combined risk check · R-09 point-in-time loaders · R-10 verify DFS payouts |
| **P2** | Documentation, repo hygiene, partial-scrape handling, guards, performance, TLS |
| **P3** | Deduplication, dead code, typos, small model refinements |

See `IMPROVEMENT_ROADMAP.md` for acceptance criteria and dependencies.

## Documents

- `REPOSITORY_OVERVIEW.md`: architecture, data flow, module map
- `AUDIT_FINDINGS.md`: 27 reconciled findings with evidence, severity, confidence and rulings on disagreements
- `SECURITY_AUDIT.md`
- `TECHNICAL_DEBT.md`
- `IMPROVEMENT_ROADMAP.md`
- `appendix_agent1_analyst.md`, `appendix_agent2_auditor.md`: the raw agent reports. Paths under `/tmp/audit/` in them refer to the auditors' scratch space and are not kept.

## Limits of this audit

- **Environment:** psycopg2, playwright and selenium were not installed, so 12 database and scraper test modules and 9 further tests were not exercised.
- **Missing package:** engine tests ran only with a stub for the missing `data` package.
- **Backtest evidence:** the backtest results come from the owner's shared folder, on an engine slightly newer than the audited commit, and were not re-run.
- **Unsampled files:** two very large feature files (`teammate_minutes.py`, `state_layer.py`) were only sampled for leakage.
