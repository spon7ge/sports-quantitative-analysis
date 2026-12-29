# NBA XGBoost research

This repository trains and scores quantile XGBoost models for NBA player
points and minutes. Walk-forward folds, holdout scoring, feature ablation,
calibration, and market comparison live next to those notebooks.

Python 3.12 or newer. From the repository root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

There is no website or server to deploy.

## Notebooks

- `points/01_data_check.ipynb` — pre-tip points data check
- `points/02_eda_signals.ipynb` — lagged scoring-signal EDA
- `points/03_cv_setup.ipynb` — walk-forward training and scoring protocol
- `points/04_baselines.ipynb` — unfitted points baselines to beat
- `points/05_linear.ipynb` — linear minutes, rate, and points models
- `points/05b_starters.ipynb` — starter information for minutes and points
- `notebooks/point_models/00_points_xgboost.ipynb` — points quantile model
- `notebooks/point_models/01_points_xgboost.ipynb` — median-rate variant
- `notebooks/point_models/backtest.ipynb` — closing-line check of the points model
- `notebooks/point_models/live_test.ipynb` — live points predictions
- `notebooks/point_models/points_role_eda.ipynb` — role EDA for points
- `notebooks/minute_models/00_minutes_xgboost.ipynb` through `03_minutes_xgboost.ipynb`
- `notebooks/minute_models/minutes_role_eda.ipynb` — role EDA for minutes

Shared training and walk-forward code is in `models/shared`. Points and
minutes feature builders are in `src/features`.

## Data refresh

Commands for play-by-play, positions, and closing lines are in `text/notes.txt`.
Raw and processed tables stay under `data/`, which is gitignored.

The game simulation engine in `game_simulation_engine/` still uses the saved
minutes XGBoost bundle in `models/saved_models`.
