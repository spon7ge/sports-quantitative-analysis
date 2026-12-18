# Technical debt

Debt is cost that slows change without being wrong today. Correctness problems are in `AUDIT_FINDINGS.md`. Effort: **S** < half a day, **M** 1-3 days, **L** > 3 days.

## Build and dependencies

| Item | Evidence | Cost of leaving it | Effort |
|---|---|---|---|
| No installable package; imports via `sys.path` | `pyproject.toml` has no `[project]` table; `sys.path.insert` in `src/paths.py:26-31`, 4 scripts, 18 notebook modules, `nba_pinnacle.py:90`, every conftest | Import order bugs (A1-6); mypy needs `--explicit-package-bases`; tools can't find modules | M |
| `requirements.txt` can't be installed; undeclared imports; empty `uv.lock` | F-14 | A fresh environment can't be built | S |
| `game_simulation_engine/` and `contract_pricing_engine/` lack `__init__.py` | Namespace packages; mypy "found twice" error on `scoring.py` | Tooling confusion | S |
| Import cycle `src.scrapers` ↔ `src.odds` | Function-local imports, e.g. `nba_pinnacle.py:1236` | Fragile refactors | M |
| Generic code imports the repo root from the MLB scraper helper | `src/utils/db.py:21`, `src/odds/quote_tracker.py:92` → `src.scrapers.mlb.paths.repo_root` | Odd coupling | S |

## Code structure

| Item | Evidence | Effort |
|---|---|---|
| NBA and MLB scrapers are 72-97% identical, about 7,250 duplicated lines | difflib table in the Agent 1 appendix (A1-33) | L (extract a shared per-book base; do it only when touching a scraper) |
| Three copies of the live points predictor | `src/live/00_predict_points.py`, `01_predict_points.py` (differ only in `FEATURES`), `predict_points.py` | S (delete if superseded by the engine, or keep one and parameterise it) |
| Very large modules | `teammate_minutes.py` 1,869 lines; `nba_prizepick.py` 1,802; `arbitrage.py` 1,572; `hierarchical_points.py` 1,497; `state_layer.py` 1,950 | Split only when a change touches them |
| Two-stage play-by-play code with confusing names | `src/pbp_cleaning.py` (clean) vs `src/pbp_clean.py` (build); `pbp_clean.py:3` cites a nonexistent `clean_pbp.py` | S |
| Typos in public names and artifacts | `MarketDiscrpancyEngine`; `coach_roation_last_10`, which is renamed at runtime; `game_enviroment` | S (alias the old name) |
| Dead or unwired code | `fractional_kelly` (`src/models/odds.py:60-85`); play-by-play assists and rebounds loaders (`assists.py:29`, `rebounds.py:53`); `minutes_check.py`; `prop_board.py` (795 lines, untested) | S to remove, or wire with tests |
| Pickle shim for the old module path | `minutes_distribution.py:210-214` maps `simulator.minutes...` | Goes away when artifacts are regenerated (R-07) |

## Tests

| Item | Evidence | Effort |
|---|---|---|
| About 40 test modules target deleted code | `tests/game_simulator/` (conftest points to `nba_game_simulator/src`), `tests/line_movement/`, `tests/live/test_{minutes,ppm}_live.py` | S (delete or move to an archive) |
| Duplicate test basenames hide 2 modules | A1-41 | S (add `__init__.py` or rename) |
| Tests that `exec` notebook source | `tests/test_portfolio_notebook.py:85`, `tests/test_dfs_portfolio_optimization.py:130` | M (move notebook logic into functions, test those) |
| Tests depending on today's date | `tests/odds/test_quote_tracker.py:44-54`; `tests/scrapers/test_nba_pinnacle.py:116` | S |
| No statistical tests of engine output | F-03 | M |

## Repository hygiene

| Item | Evidence | Effort |
|---|---|---|
| 659 MiB `.git` of historical data blobs | Largest: `data/pbp_history/v1/pbp_events.parquet` (82 MB), tennis odds (40 MB), `pts_nba_model_01.joblib` (33 MB), five play-by-play seasons of about 24 MB each | M; the rewrite is irreversible and needs the owner's go-ahead (R-12) |
| 208 tracked numba/pytensor cache files, despite commit `f3b1f24` | `.superpowers/scratch/pytensor/` | S |
| Agent tooling and scratch in the source tree | `.superpowers/` (237 files), `.agents/` (85), `skills/`, `text/`, `backtest_out/` | S (move out or ignore) |
| Notebook outputs committed (13 MB, local paths) | `notebooks/**`, `main.ipynb` | S (nbstripout) |
| Working copy ahead of git | 3 engine files and `data/` differ (overview) | S, but urgent (R-03) |

## Documentation

| Item | Evidence | Effort |
|---|---|---|
| The README documents a deleted program | `nba_simulator_v2` mentioned 9 times; none of those paths exists | S |
| `limitations.md` contradicts the code | Lines 60, 161, 163, 167, 168 | S |
| `docs/system_architecture.md`, `docs/context.md` point to missing artifacts | 5 checked paths missing; `../PROPSIM_SPEC.MD` is outside the repo | S |
| Commit messages overstate the wiring | `60f36d0`, `5bd6c8e` say assists and rebounds come from events; `from_logs` still uses the box score | Note in the docs |
