# Pregame minutes distribution

Calibrated marginal minutes for one player in one game, built beside the
template/adapter pipeline. It does not edit that pipeline.

The use is a pregame prop distribution: P(0), P(short night), and quantiles.
It is not a lineup simulator and it is not a claim of betting edge.

## Windows

Same trio Layer 3 feature selection uses:

- validation, for the family and the calibration choice: 2022-23, 2023-24, 2024-25
- test, scored once: 2025-26
- confirmation, scored once: 2026-27 partial season

Layer 2's confirmation season (2024-25) is inside this validation window, not a holdout.

## Rerun

From this layer, with the repository virtualenv:

```bash
cd nba_simulator_v2/03_player_rotation
../../.venv/bin/python -m minutes_dist
../../.venv/bin/python -m pytest tests/test_minutes_dist.py -q --tb=line -o testpaths=tests --rootdir=.
```

Seed is `20261115`. The run writes:

- `minutes_dist/artifacts/selection.json` (locked before test scoring)
- `minutes_dist/artifacts/predictions_{validation,test,confirmation}.parquet`
- `minutes_dist/reports/minutes_distribution.md`
- `minutes_dist/reports/metrics_by_segment.csv`
- `minutes_dist/reports/reliability.csv`

The feature list and the as-of-tipoff tags are `minutes_dist/feature_registry.yaml`.

## Confirmed lineup

`starting` is 1 for the five confirmed starters and 0 for every other candidate.
Historical games fill it from the five non-blank `start_position` values. A live
row must fill it from the confirmed five. `starter_min_missing_teammates`,
`total_stars_active`, and `main_starters_out` are refused: they use who played
tonight.

`minutes_dist.plug.assert_pluggable` checks a feature list or a bundle dict
before layer 3 scores it.

`minutes_dist.saved_minutes` scores the completed `min_nba_model_01` bundle.
That model is minutes given the player played. It was trained through
2026-04-12 on these 12 columns: `starting`, `starter_rank`, `start_rate_10`,
`season_start_rate`, `min_avg_lN`, `min_lag_1`, `min_ewm_hl_10`,
`player_days_since_appearance`, `player_appearances_prev_7d`, `min_p80_10`,
`min_p80_minus_p20_10`, `is_home`. `score_saved_minutes` refuses any row on
or before that training end. The untouched played-row window is the notebook
holdout, 2026-10-20 through 2026-11-15, loaded with `load_played_holdout`.
2025-26 is inside the training window, so this bundle is not a test of that
season. The candidate-panel mixture is unchanged and still owns P(0).
