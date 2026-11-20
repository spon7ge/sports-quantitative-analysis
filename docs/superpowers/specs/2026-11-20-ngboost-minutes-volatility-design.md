# NGBoost Minutes Volatility Features

## Goal

Extend the exploratory NBA minutes NGBoost model with causal measures of recent
minutes volatility and add a native NGBoost feature-importance view.

## Feature Design

The model will add five inputs:

- `min_std_10`, which already exists in the shared minutes feature pipeline.
- `q1_min_std_l10` through `q4_min_std_l10`, computed from cleaned
  play-by-play role observations.

Each quarter feature is the pandas sample standard deviation (`ddof=1`) of the
player's quarter minutes over at most 10 prior appearances. The current game is
shifted out before rolling, and at least two finite prior observations are
required. Missing values remain missing for NGBoost to handle consistently with
the existing feature frame.

Quarter standard deviations belong in `src/features/minutes/pbp_role.py` beside
the existing prior-game quarter EWMs. They will be exported through
`PBP_ROLE_FEATURES`, so the notebook's existing feature assembly includes them
without notebook-local duplication. The notebook will add `min_std_10` to its
explicit `KEPT_FEATURES`.

## Model-Driver View

After walk-forward training, the notebook will inspect the underlying shared
NGBoost model from `models_last["q_0.50"]`. A new cell will display native
feature importance separately for the Normal distribution's location and scale
parameters. This distinguishes features driving predicted minutes from features
driving predictive uncertainty.

The cell will validate the importance matrix shape against `MIN_FEATURES`, build
a labeled DataFrame, and plot horizontal bars for both parameters. It will use
the last walk-forward model rather than the blind holdout model, preserving the
holdout as a one-shot evaluation.

## Validation

Tests will be written first in `tests/models/test_pbp_role.py`. They will prove:

- the current game's quarter minutes do not enter its own standard deviation;
- only the latest 10 prior appearances are retained;
- fewer than two prior observations produce a missing value;
- all four quarter standard-deviation columns are exported.

The focused PBP role tests will be run before and after implementation. The
notebook JSON will be parsed, and its code cells will be compiled to catch
syntax errors without rerunning the expensive model training.

## Scope

This change does not alter NGBoost hyperparameters, split dates, holdout usage,
artifact naming, or the existing EWM feature definitions. It does not use
external market data.
