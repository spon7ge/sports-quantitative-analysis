# Calibrated NGBoost versus Calibrated XGBoost

## Goal

Compare the calibrated NBA minutes NGBoost forecast with the saved
conformal-calibrated XGBoost forecast on exactly the same untouched 2026-27
player-games.

## Forecast Sources

The NGBoost side is the frozen all-OOF affine Normal calibration already
produced in `notebooks/nba/minutes/04_minutes_ngboost.ipynb`. Its quantiles
remain the calibrated Normal quantiles. This comparison does not refit or
change that calibration.

The XGBoost side is `models/saved_models/min_nba_model_01.joblib`. Predictions
use `predict_calibrated_quantiles`, so the bundle's stored conformal offsets,
cold-start fallback, sorting, and clipping are applied. The bundle is not
retrained and its calibration table is not refit.

The XGBoost feature values come from the current pre-split positive-minutes
frame. Rows are recovered by an inner match on `game_id` and `player_id`
against the NGBoost holdout. Every saved feature name must already exist.
Missing features, duplicate player-games, or mismatched `game_date` or
`minutes` values raise before scoring. No feature is imputed.

This scores the saved model on the current definitions of its named features.
It does not claim to reproduce an older notebook run if those definitions have
since changed.

## Comparison Contract

Both prediction maps contain the trained knot columns `q_0.05` through
`q_0.95`. Scores use the shared helpers:

- per-quantile pinball and central coverage from `score_predictions`;
- q50 RMSE and 11-knot CRPS from `holdout_point_distribution`;
- mean weighted interval score from `wis_values`;
- 80% and 90% interval widths from `interval_sharpness`;
- starter and bench slices.

The signed differences are calibrated XGBoost minus calibrated NGBoost.
Negative pinball, CRPS, RMSE, and WIS differences favor XGBoost. Coverage is
reported as each model's absolute coverage and its distance from the nominal
80% or 90% target; a signed coverage gap is not treated as a winner by itself.

Uncertainty uses `paired_date_bootstrap` with `N_BOOT` and `SEED`. It resamples
game dates and reports 95% intervals for the XGBoost-minus-NGBoost differences
in row-level q50 pinball and WIS.

Normal NLL, PIT, and Normal CRPS remain NGBoost diagnostics only. They are not
added to the cross-model table because calibrated XGBoost has no parametric
density.

## Implementation

A pure comparison function will accept aligned labels, dates, starter labels,
and the two prediction maps. It will validate equal lengths, finite labels,
and the required quantile columns, then return the metric table and bootstrap
intervals. Focused tests will use synthetic predictions to prove row alignment,
difference signs, and rejection of mismatched inputs.

The notebook will call that function after the calibrated NGBoost holdout
evaluation. It will display the overall table, role slices, interval sharpness,
and bootstrap intervals. No model training, calibration fitting, or artifact
replacement occurs.

## Scope

The comparison uses one saved XGBoost bundle and the current NGBoost holdout.
It does not tune either model, select a promotion winner automatically, or use
external market data.
