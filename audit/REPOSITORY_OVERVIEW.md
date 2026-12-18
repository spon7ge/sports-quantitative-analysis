# Repository overview

Audited commit: `8f78219` on 2026-12-14 (50 commits, 768 tracked files). The audit was read-only: no source file was changed.

## What the repository does

This is a single-developer research monorepo for quantitative NBA betting (with some MLB and tennis scraping). It:

1. Scrapes sportsbook, exchange and pick'em boards: Pinnacle, DraftKings, FanDuel, Novig, ProphetX, PrizePicks, Underdog, Kalshi, Rotowire lineups and SportsGameOdds.
2. Builds NBA game logs and play-by-play tables from `nba_api`.
3. Fits per-player and per-team models: minutes, usage, shooting, assists, rebounds and pace.
4. Simulates each game possession by possession (Monte Carlo) to get box-score distributions.
5. Prices props and team markets from those draws, compares them with scraped prices, and sizes a portfolio of bets and pick'em entries.

There is no web server, API, scheduler, container or CI. Postgres (`src/utils/db.py`, via `SUPABASE_DB_URL`) is optional storage for odds snapshots. Everything else is Parquet, JSON or CSV on local disk under a gitignored `data/` tree.

## Layers and data flow

```
Ingestion
  src/scrapers/{nba,mlb}/*        per-book scrapers -> data/props/<book>/<league>/ (+ optional Postgres odds.*)
  src/pipeline/bronze, silver     nba_api game logs -> data/silver/nba/<season>/regular_season/*.parquet
  src/pbp_cleaning.py, pbp_clean.py  play-by-play clean -> built events / stints / team_game
        |
Features and research models
  src/features/{minutes,points,assists}   shift(1)-lagged feature builders
  models/shared/                          walk-forward splits, quantiles, NGBoost, conformal, copulas
  src/models/                             PyMC points models, odds math, settlement
  notebooks/nba/**                        research notebooks (about 13 MB)
        |
Game simulation engine (most active area: 17 of the last 20 commits)
  game_simulation_engine/
    data/loaders*.py      (NOT IN GIT, see F-04)
    minutes/              XGB minutes model, rotations, residual sampling, blowout, overtime
    possessions/          pace
    usage/ scoring/ assists/ rebounds/   per-player rates
    end_game/             last-two-minutes policy (fouling, clock)
    simulations/          SimulateGame: the possession loop
    team_outcome/         box scores, win/spread/total, Monte Carlo SE
        |
Pricing, screening, sizing
  contract_pricing_engine/        draws -> fair prices; joins scraped boards as of a cutoff
  market_discrepancy_engine/      point-in-time quotes, EV, cross-book differences
  portfolio_optimization_engine/  mean-variance (fractional-Kelly) sizing for sportsbooks and DFS entries
  risk_management/                exposure, hedging, CLV, drawdown (not called by the notebooks)
        |
Drivers
  game_simulation_engine/main.ipynb (one game, executed, outputs committed)
  game_simulation_engine/slate.ipynb (whole slate, never executed in git)
  scripts/*.py, src/scrapers/run_*.py
```

## Simulation call chain (main.ipynb)

1. `load_playerlogs()`, then `build_live_features` (`minutes/minute_features.py:133`), then the saved `XGBRegressor` (`models/saved_models/xgb_minutes_model.joblib`), then `Rotations(...).project(news)` (`minutes/rotations.py`). This gives projected minutes summing to 240.
2. `Possessions(season).expected(...)` gives pace (`possessions/possessions.py:161-173`).
3. `Usage`, `Scoring`, `Assists` and `Rebounds` are each built with `.from_logs(season)` and every query is filtered with `game_date < before`.
4. `SimulateGame(...).run(home, away, pace, n=10_000, before=SLATE_DATE)` (`simulations/simulation.py:100-211`). For each simulation it draws the blowout flag, samples minutes, redraws rates, plays the possessions, plays the last 120 seconds under `EndGamePolicy`, and plays overtime on a tie.
5. `TeamOutcome` summarises the draws. `ContractPricingEngine.price_scraped_odds` and `MarketDiscrpancyEngine.analyze` price and screen them, and `PortfolioOptimizationEngine.optimize` sizes the bets.

## Internal dependency map

```
contract_pricing_engine       -> src.models, src.scrapers
market_discrepancy_engine     -> contract_pricing_engine, src.scrapers
portfolio_optimization_engine -> contract_pricing_engine, market_discrepancy_engine, src.scrapers
game_simulation_engine        -> game_simulation_engine.data (untracked), market_discrepancy_engine (report_tables only)
models.shared                 -> src.models
src.scrapers <-> src.odds     cycle, broken only by function-local imports
src.live                      -> src.features, src.models, src.pipeline, src.scrapers
```

Imports work through `sys.path` insertion (`src/paths.py:26-31`, notebook first cells, test conftests). There is no installable package: `pyproject.toml` has no `[project]` table.

## Directory status

| Path | Purpose | Status |
|---|---|---|
| `game_simulation_engine/` | Possession simulation | Active; cannot import from a clean clone (F-04) |
| `contract_pricing_engine/`, `market_discrepancy_engine/`, `portfolio_optimization_engine/`, `risk_management/` | Pricing and sizing | Active, well tested |
| `src/scrapers/` | Odds and lineup ingestion | Active; NBA and MLB copies are about 70-97% identical |
| `src/pipeline/`, `src/features/`, `src/models/`, `models/shared/` | Data pipeline and earlier model stacks | Partly legacy (points stack) |
| `src/live/` | Earlier live point predictors | Three near-duplicate files; likely superseded |
| `notebooks/` | Research | About 13 MB of outputs committed |
| `tests/` | pytest | 834 pass; about 40 modules test deleted code (F-12) |
| `docs/`, `README.md`, `game_simulation_engine/limitations.md` | Documentation | Largely out of date (F-15) |
| `.superpowers/`, `.agents/`, `skills/`, `text/`, `backtest_out/`, `artifacts/` | Agent tooling, scratch, outputs | Should not be in the source tree (F-22) |

## Working copy versus git

The project's shared folder holds a newer working copy of the engine. Three files differ from `8f78219`:
- `possessions/possessions.py` adds `team_games` true-possession pace and `drift_games`.
- `simulations/simulation.py` adds the `p_last` hold-for-last-shot logic.
- `end_game/end_game.py`, which goes with it.

That copy also holds the untracked `data/loaders.py` and `data/loaders_helpers.py`. The out-of-sample backtest harness and its results (`backtest_pinnacle/`) live there too, not in git. This audit grades the committed code but uses those backtest results as evidence, labelled as such.
