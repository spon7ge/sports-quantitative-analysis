# NGBoost Normal Distribution Calibration

## Goal

Add a leakage-safe calibration layer to the NBA minutes NGBoost experiment
that corrects the Normal distribution's location and scale while preserving one
coherent distribution for quantiles, probabilities, densities, and samples.

## Calibration Model

For each out-of-fold player-game, retain NGBoost's raw Normal location
`mu_i` and strictly positive scale `sigma_i`. Define the standardized residual:

`z_i = (minutes_i - mu_i) / sigma_i`.

Fit one global affine correction on eligible OOF rows:

- `location_bias_z = mean(z_i)`
- `scale_multiplier = std(z_i, ddof=0)`

Apply it to any raw Normal forecast:

- `mu_cal = mu + sigma * location_bias_z`
- `sigma_cal = sigma * scale_multiplier`

The calibrated forecast remains Normal. All calibrated quantiles come from the
same calibrated distribution, so they cannot cross. CDF, PDF, and random draws
must use the same corrected location and scale.

The fitter will reject empty, non-finite, misaligned, or non-positive-scale
inputs. It will also reject a fitted scale multiplier that is non-finite or not
strictly positive rather than silently producing a degenerate distribution.

## Leakage Control and Evaluation

`run_walk_forward` will retain raw OOF `dist_loc` and `dist_scale` alongside
the existing quantiles. The distribution parameters must come from the same
fold model that produced each validation prediction.

Calibration evaluation will be nested by fold. For evaluation fold `k`, the
calibrator is fit only on OOF rows from folds before `k` and then applied to
fold `k`. Fold 1 has no earlier OOF calibration sample and is excluded from
the calibrated comparison. The final serving calibrator is fit on all
walk-forward OOF rows only after the nested evaluation is complete.

The 2026-27 holdout is never used to fit or select calibration. Its raw
distribution parameters are generated once by the model trained on the
pre-holdout pool, then the frozen all-OOF calibrator is applied once.

## Diagnostics and Acceptance

The notebook will compare raw and calibrated distributions using:

- q50 pinball;
- 80% and 90% interval coverage;
- Normal negative log likelihood;
- Normal CRPS;
- PIT mean, standard deviation, KS distance from Uniform(0, 1), and histogram;
- starter and bench diagnostic slices.

Nested OOF metrics are the decision evidence. Holdout results are reported but
must not change the calibration method or parameters. The notebook does not
auto-select a winner or replace the raw artifact; it reports the raw-versus-
calibrated evidence for an explicit later promotion decision.

## Model and Artifact Interfaces

`QuantileNGBoost` will expose the raw or calibrated predictive distribution,
not just one quantile. A calibration value object will hold
`location_bias_z` and `scale_multiplier`, apply the affine correction, and be
serializable.

The notebook will keep both raw and calibrated holdout predictions for
comparison. The saved calibrated exploratory bundle will use the separate
artifact stem `min_nba_ngboost_calibrated`, leaving `min_nba_ngboost`
untouched. It will contain calibrated quantile wrappers plus a calibration
payload in metadata with:

- method name;
- location bias;
- scale multiplier;
- OOF row count;
- OOF date range.

Loading the saved wrappers must preserve calibrated quantile predictions and
distribution access. Feature importance continues to read the underlying raw
NGBoost model and is unaffected by calibration.

## Testing

Tests will be written before implementation and will prove:

- known biased and under-dispersed Normal forecasts recover the expected
  location and scale correction;
- calibrated quantiles remain ordered and agree with the calibrated CDF/PDF;
- calibrated sampling uses the corrected parameters;
- invalid and degenerate calibration inputs fail loudly;
- walk-forward OOF rows retain fold-aligned raw location and scale;
- nested calibration never uses the scored fold or future folds;
- holdout labels never enter calibration fitting;
- serialized model wrappers retain calibrated predictions.

The notebook JSON and all code cells will be parsed after edits. Focused
NGBoost and calibration tests will run without executing the expensive
notebook training.

## Scope

This change uses one global correction. Starter/bench results are diagnostics,
not separate calibrators. It does not add PIT-isotonic mapping, quantile-specific
offsets, hyperparameter tuning, new dependencies, or external market data.
