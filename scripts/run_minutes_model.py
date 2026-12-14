"""Train and validate the minutes model.

Run from the repo root:
    python -m scripts.run_minutes_model
    python -m scripts.run_minutes_model --window anchored
    python -m scripts.run_minutes_model --fixed-params
    python -m scripts.run_minutes_model --audit
"""

import argparse
import time

from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.minutes.minute_features import MinuteFeaturesBuilder
from game_simulation_engine.minutes.minutes_model import XGBoostMinutesModel
from game_simulation_engine.minutes.minutes_report import (
    BASELINES,
    BIG_MISS_MINUTES,
    bias_report,
    big_miss_report,
    feature_importance,
    gap_chart,
    progress_line,
    score,
    subgroup_report,
)

ROLLING_TRAIN_DAYS = 3 * 365
TARGET_GAP = 0.5
# The most common choice in the tuned rolling run.
FIXED_PARAMS = {"max_depth": 5, "min_child_weight": 10, "n_estimators": 200}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--window",
        choices=["rolling", "anchored"],
        default="rolling",
        help="Training window for the walk-forward and the audit.",
    )
    parser.add_argument(
        "--fixed-params",
        action="store_true",
        help=f"Skip tuning and use {FIXED_PARAMS} every month.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Score the 2026-27 holdout. Run once, after tuning is final.",
    )
    args = parser.parse_args()
    train_days = ROLLING_TRAIN_DAYS if args.window == "rolling" else None
    params = FIXED_PARAMS if args.fixed_params else None

    print("Building features (about 80s)...", flush=True)
    start = time.time()
    features = MinuteFeaturesBuilder(load_playerlogs()).build()
    print(f"Built {len(features):,} rows in {time.time() - start:.0f}s")

    model = XGBoostMinutesModel(features)
    tuning = "fixed parameters" if args.fixed_params else "tuned inside each window"
    print(f"\n{args.window} walk-forward, one refit per month, {tuning}")
    start = time.time()

    def show_progress(done, total, month):
        print(
            "\r" + progress_line(done, total, month, time.time() - start),
            end="",
            flush=True,
        )

    if args.window == "rolling":
        results = model.walk_forward_rolling(
            train_days=train_days, params=params, on_month=show_progress
        )
    else:
        results = model.walk_forward_anchored(params=params, on_month=show_progress)
    print("\n")
    distribution_path = model.save_minutes_distribution()
    distribution = model.minutes_distribution
    print(
        f"Saved minute errors from {distribution.n_player_games:,} "
        f"out-of-sample player-games through "
        f"{distribution.as_of.date()} to {distribution_path}"
    )

    baseline_columns = [f"{name}_mae" for name in BASELINES]
    print(
        results[
            [
                "month",
                "max_depth",
                "min_child_weight",
                "n_estimators",
                "mae",
                *baseline_columns,
                "gap",
                "n_player_games",
            ]
        ].to_string(index=False)
    )

    print("\nMinutes the model beats the best baseline by, per month:")
    print(gap_chart(results, target=TARGET_GAP))

    overall = score(model.predictions)
    print(
        f"\nAll months together: model MAE {overall['mae']:.2f} on "
        f"{overall['n_player_games']:,} player-games"
    )
    for name in BASELINES:
        baseline_gap = overall[f"{name}_mae"] - overall["mae"]
        print(f"  beats {name:<10} by {baseline_gap:.2f} minutes")

    print("\nBy subgroup (gap is vs. the best baseline in that group):")
    print(subgroup_report(model.predictions).round(2).to_string(index=False))

    print("\nFeature importance (share of gain in the last fitted model):")
    print(feature_importance(model.model).round(3).to_string(index=False))

    print("\nBias by predicted minutes (positive = predicting too many minutes):")
    print(bias_report(model.predictions).round(2).to_string(index=False))

    misses = big_miss_report(model.predictions)
    share = misses["n_player_games"].sum() / len(model.predictions)
    print(
        f"\nBig misses (off by more than {BIG_MISS_MINUTES} minutes, "
        f"{share:.1%} of player-games), by cause:"
    )
    print(misses.round(2).to_string(index=False))

    if args.audit:
        print(
            f"\nFinal audit on {model.TEST_SEASONS} ({args.window}):",
            model.final_audit(train_days=train_days),
        )


if __name__ == "__main__":
    main()
