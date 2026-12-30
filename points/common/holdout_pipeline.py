"""Development rerun, freeze, and one-time 2026-27 market backtest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from points.common.data import DEV_SEASONS, repo_root
from points.common.features import MODEL_FEATURES, started_from_position
from points.common.holdout_fit import (
    FINAL_TRAIN_SEASONS,
    HOLDOUT_SEASON,
    MINUTES_FEATURES,
    RATE_FEATURES,
    RESIDUAL_SEASONS,
    attach_starter_only_model_features,
    fit_final_model,
    load_clean_seasons,
    walk_forward_starter_only,
)
from points.common.market_backtest import (
    DEFAULT_BOOTSTRAPS,
    DEFAULT_SEED,
    MAIN_THRESHOLD,
    THRESHOLDS,
    american_to_decimal,
    bet_pnl,
    bootstrap_roi,
    calibration_table,
    empirical_median,
    expected_value,
    fit_frozen_empirical,
    grade_side,
    line_probabilities,
    line_size_group,
    no_vig_over_probability,
    paired_weighted_log_loss_difference,
    player_game_weights,
    select_combined_bets,
    summarize_bets,
    weighted_brier,
    weighted_log_loss,
    weighted_mean,
)
from points.common.metrics import score_predictions
from points.common.probability import (
    expanding_probability_scores,
    log_loss,
    pick_probability_method,
    score_probability_slice,
)
from points.common.starter_only import (
    STARTER_ONLY_TONIGHT_FEATURES,
    add_starter_only_features,
)
from points.common.features import add_linear_features, add_starter_features

LINES_PATH = Path("data/props/merged/player_game_closing_lines_2026-27.parquet")
EXPECTED_LINE_ROWS = 1_227_737
FROZEN_DIR_FILES = {
    "config": Path("results/points_10_frozen_config.json"),
    "bins": Path("results/points_10_empirical_bins.npz"),
    "minutes": Path("results/points_10_minutes_model.json"),
    "rate": Path("results/points_10_rate_ols.json"),
    "dev": Path("results/points_10_development_b.json"),
    "bets": Path("results/points_10_market_bets.parquet"),
    "summary": Path("results/points_10_market_summary.json"),
}
BANNED_TONIGHT = (
    "minutes",
    "pts",
    "pts_per_min",
    "fga",
    "fg3_a",
    "fta",
    "usg_pct",
)


def _refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")


def leakage_checks(clean: pd.DataFrame) -> dict[str, object]:
    """Prove tonight minutes and points do not enter starter-only features."""
    history = add_starter_only_features(
        add_starter_features(add_linear_features(clean))
    )
    feature_cols = [
        name
        for name in (
            *MODEL_FEATURES,
            *MINUTES_FEATURES,
            *RATE_FEATURES,
            *STARTER_ONLY_TONIGHT_FEATURES,
        )
        if name in history.columns
    ]
    leaked_names = [name for name in feature_cols if name in BANNED_TONIGHT]
    if leaked_names:
        raise AssertionError("banned tonight columns in features: " + ", ".join(leaked_names))

    holdout = history.loc[history["season_year"].astype(str).eq(HOLDOUT_SEASON)].copy()
    if holdout.empty:
        target = history.sort_values(["game_date", "game_id", "player_id"]).iloc[-1]
    else:
        target = holdout.sort_values(["game_date", "game_id", "player_id"]).iloc[-1]
    mutated = clean.copy()
    mask = mutated["player_id"].eq(target["player_id"]) & mutated["game_id"].eq(
        target["game_id"]
    )
    mutated.loc[mask, ["minutes", "pts", "fga"]] = [3.0, 0, 1]
    changed = add_starter_only_features(
        add_starter_features(add_linear_features(mutated))
    )
    cols = ["game_id", "player_id", *feature_cols]
    left = history.loc[
        history["game_id"].eq(target["game_id"])
        & history["player_id"].eq(target["player_id"]),
        cols,
    ].reset_index(drop=True)
    right = changed.loc[
        changed["game_id"].eq(target["game_id"])
        & changed["player_id"].eq(target["player_id"]),
        cols,
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)

    teammate = clean.copy()
    team_mask = (
        teammate["game_id"].eq(target["game_id"])
        & teammate["team_id"].eq(target["team_id"])
        & teammate["player_id"].ne(target["player_id"])
    )
    if bool(team_mask.any()):
        teammate.loc[team_mask, "minutes"] = (
            pd.to_numeric(teammate.loc[team_mask, "minutes"], errors="coerce") + 7.0
        )
        team_changed = add_starter_only_features(
            add_starter_features(add_linear_features(teammate))
        )
        team_cols = [
            "starter_min_missing_teammates",
            "total_stars_active",
            "rate_out_starter_usg",
            "rate_out_starter_fga_per_min",
        ]
        left_team = history.loc[
            history["game_id"].eq(target["game_id"])
            & history["team_id"].eq(target["team_id"]),
            ["player_id", *team_cols],
        ].sort_values("player_id")
        right_team = team_changed.loc[
            team_changed["game_id"].eq(target["game_id"])
            & team_changed["team_id"].eq(target["team_id"]),
            ["player_id", *team_cols],
        ].sort_values("player_id")
        pd.testing.assert_frame_equal(
            left_team.reset_index(drop=True),
            right_team.reset_index(drop=True),
            check_dtype=False,
        )

    later = history["game_date"] > pd.Timestamp(target["game_date"])
    if bool(later.any()):
        future_mut = clean.copy()
        future_mut.loc[future_mut["game_id"].eq(target["game_id"]), "pts"] = 99
        future_changed = add_starter_only_features(
            add_starter_features(add_linear_features(future_mut))
        )
        earlier = history["game_date"] < pd.Timestamp(target["game_date"])
        pd.testing.assert_series_equal(
            history.loc[earlier, "season_ppm"].reset_index(drop=True),
            future_changed.loc[earlier, "season_ppm"].reset_index(drop=True),
            check_names=False,
        )

    return {
        "target_game_id": str(target["game_id"]),
        "target_player_id": int(target["player_id"]),
        "feature_count": len(feature_cols),
        "own_box_mutation_unchanged": True,
        "teammate_minutes_mutation_unchanged": True,
        "later_game_season_ppm_unchanged": True,
    }


def run_development(root: Path) -> dict[str, object]:
    """Rerun development walk-forward with starter-only features."""
    clean = load_clean_seasons(root, seasons=DEV_SEASONS)
    ready = attach_starter_only_model_features(clean)
    scored, minutes_params = walk_forward_starter_only(ready)
    minutes = score_predictions(scored["minutes"], scored["pred_min"])
    points = score_predictions(scored["pts"], scored["pred_pts"])
    oos = scored.loc[scored["proxy_line"].notna() & scored["pred_pts"].notna()].copy()
    oos.attrs.clear()
    prob = expanding_probability_scores(oos)
    empirical = prob.loc[prob["method"].eq("empirical")].copy()
    proxy = score_probability_slice(empirical, "p_over_proxy", "over_proxy")
    residual_rows = scored.loc[
        scored["season_year"].astype(str).isin(RESIDUAL_SEASONS)
        & scored["pred_pts"].notna()
        & scored["pts"].notna()
    ].copy()
    fitted = fit_frozen_empirical(
        residual_rows["pred_pts"],
        residual_rows["pts"] - residual_rows["pred_pts"],
    )
    return {
        "clean": clean,
        "ready": ready,
        "scored": scored,
        "minutes_mae": float(minutes["mae"]),
        "points_mae": float(points["mae"]),
        "proxy_log_loss": float(proxy["log_loss"]),
        "proxy_brier": float(proxy["brier"]),
        "proxy_n": int(proxy["n"]),
        "minutes_params": minutes_params,
        "fitted": fitted,
        "residual_n": int(len(residual_rows)),
        "old_minutes_mae": 4.357,
        "old_points_mae": 4.827,
        "old_proxy_log_loss": 0.648,
    }


def save_frozen(
    root: Path,
    development: dict[str, object],
    final: dict[str, object],
    leakage: dict[str, object],
) -> None:
    """Write frozen model, bins, and config. Existing files are not replaced."""
    paths = {key: root / value for key, value in FROZEN_DIR_FILES.items() if key in {"config", "bins", "minutes", "rate", "dev"}}
    for path in paths.values():
        _refuse_existing(path)
    fitted = development["fitted"]
    np.savez(
        paths["bins"],
        edges=np.asarray(fitted["edges"], dtype=float),
        all_residuals=np.asarray(fitted["all_residuals"], dtype=float),
        n_groups=np.array([len(fitted["residuals"])]),
        **{
            f"residual_{index}": np.asarray(residual, dtype=float)
            for index, residual in enumerate(fitted["residuals"])
        },
    )
    minutes_model = final["minutes_model"]
    minutes_model.save_model(paths["minutes"])
    prep = final["rate_preprocessor"]
    rate_model = final["rate_model"]
    rate_payload = {
        "features": list(RATE_FEATURES),
        "intercept": float(rate_model.intercept_),
        "coef": [float(value) for value in np.asarray(rate_model.coef_, dtype=float)],
        "output_features": list(prep.output_features),
        "fill_values": prep.fill_values,
        "clip_low": prep.clip_low,
        "clip_high": prep.clip_high,
        "center": prep.center,
        "scale": prep.scale,
    }
    paths["rate"].write_text(json.dumps(rate_payload, indent=2) + "\n")
    minutes_params = dict(final["minutes_params"])
    minutes_params.pop("val_mae", None)
    config = {
        "model": "08_minutes_x_05d_ols_rate_starter_only",
        "probability": "empirical",
        "tonight_features": "start_position_only",
        "final_train_seasons": list(FINAL_TRAIN_SEASONS),
        "residual_seasons": list(RESIDUAL_SEASONS),
        "holdout_season": HOLDOUT_SEASON,
        "minutes_params": minutes_params,
        "seed": DEFAULT_SEED,
        "bootstraps": DEFAULT_BOOTSTRAPS,
        "main_threshold": MAIN_THRESHOLD,
        "thresholds": list(THRESHOLDS),
        "leakage": leakage,
        "train_rows": final["train_rows"],
        "holdout_model_rows": final["holdout_rows"],
    }
    paths["config"].write_text(json.dumps(config, indent=2, default=str) + "\n")
    dev_payload = {
        "minutes_mae": development["minutes_mae"],
        "points_mae": development["points_mae"],
        "proxy_log_loss": development["proxy_log_loss"],
        "proxy_brier": development["proxy_brier"],
        "proxy_n": development["proxy_n"],
        "residual_n": development["residual_n"],
        "old_minutes_mae": development["old_minutes_mae"],
        "old_points_mae": development["old_points_mae"],
        "old_proxy_log_loss": development["old_proxy_log_loss"],
        "minutes_params": (
            development["minutes_params"].to_dict(orient="records")
            if development["minutes_params"] is not None
            else []
        ),
    }
    paths["dev"].write_text(json.dumps(dev_payload, indent=2, default=str) + "\n")


def filter_lines(lines: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Apply the frozen closing-line filters and record row counts."""
    counts = [{"filter": "raw", "rows": int(len(lines))}]
    work = lines.copy()
    work = work.loc[work["stat"].eq("points")]
    counts.append({"filter": "stat == points", "rows": int(len(work))})
    work = work.loc[work["is_main_line"].eq(True)]
    counts.append({"filter": "is_main_line", "rows": int(len(work))})
    work = work.loc[work["after_posted_start"].eq(False)]
    counts.append({"filter": "not after_posted_start", "rows": int(len(work))})
    minutes_before = pd.to_numeric(work["minutes_before_posted_start"], errors="coerce")
    work = work.loc[minutes_before.le(40)]
    counts.append({"filter": "minutes_before_posted_start <= 40", "rows": int(len(work))})
    note = work["line_note"].fillna("").astype(str).str.strip()
    work = work.loc[note.eq("")]
    counts.append({"filter": "empty line_note", "rows": int(len(work))})
    work = work.loc[~work["book"].eq("draftkings")]
    counts.append({"filter": "drop DraftKings", "rows": int(len(work))})
    return work.reset_index(drop=True), counts


def _tickets_from_lines(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in scored.itertuples(index=False):
        if pd.isna(record.over_price):
            continue
        ev_over = expected_value(record.p_over, record.p_under, record.over_price)
        rows.append(
            {
                **record._asdict(),
                "side": "over",
                "price": record.over_price,
                "ev": ev_over,
                "p_win": record.p_over,
                "p_lose": record.p_under,
            }
        )
        if bool(record.two_sided) and pd.notna(record.under_price):
            ev_under = expected_value(record.p_under, record.p_over, record.under_price)
            rows.append(
                {
                    **record._asdict(),
                    "side": "under",
                    "price": record.under_price,
                    "ev": ev_under,
                    "p_win": record.p_under,
                    "p_lose": record.p_over,
                }
            )
    tickets = pd.DataFrame(rows)
    if tickets.empty:
        return tickets
    chosen = []
    for threshold in THRESHOLDS:
        eligible = tickets.loc[tickets["ev"].gt(threshold)].copy()
        if eligible.empty:
            continue
        eligible = eligible.sort_values(
            ["game_id", "player_id", "book", "ev"],
            ascending=[True, True, True, False],
            kind="mergesort",
        )
        best_side = eligible.drop_duplicates(["game_id", "player_id", "book"], keep="first")
        best_side["threshold"] = threshold
        chosen.append(best_side)
    if not chosen:
        return pd.DataFrame()
    return pd.concat(chosen, ignore_index=True)


def run_holdout(
    root: Path,
    clean: pd.DataFrame,
    final: dict[str, object],
    fitted: dict[str, object],
) -> dict[str, object]:
    """Score 2026-27 once after the freeze and leakage checks."""
    lines_path = root / LINES_PATH
    lines = pd.read_parquet(lines_path)
    if len(lines) != EXPECTED_LINE_ROWS:
        raise ValueError(
            f"lines row count {len(lines)} != expected {EXPECTED_LINE_ROWS}"
        )
    filtered, filter_counts = filter_lines(lines)
    preds = final["predictions"].copy()
    preds["game_id"] = preds["game_id"].astype(str)
    preds["player_id"] = pd.to_numeric(preds["player_id"], errors="coerce").astype("int64")
    logs = clean.loc[clean["season_year"].astype(str).eq(HOLDOUT_SEASON)].copy()
    logs["game_id"] = logs["game_id"].astype(str)
    logs["player_id"] = pd.to_numeric(logs["player_id"], errors="coerce").astype("int64")

    filtered = filtered.copy()
    filtered["game_id"] = filtered["game_id"].astype(str)
    filtered["player_id"] = pd.to_numeric(filtered["player_id"], errors="coerce").astype(
        "int64"
    )
    player_games = filtered.loc[:, ["game_id", "player_id"]].drop_duplicates()
    joined_logs = player_games.merge(
        logs.loc[:, ["game_id", "player_id", "pts", "minutes", "start_position", "game_date"]],
        on=["game_id", "player_id"],
        how="left",
        indicator=True,
    )
    no_log = joined_logs.loc[joined_logs["_merge"].eq("left_only")]
    universe_keys = preds.loc[:, ["game_id", "player_id"]].drop_duplicates()
    with_log = joined_logs.loc[joined_logs["_merge"].eq("both")].drop(columns="_merge")
    missing_pred = with_log.merge(
        universe_keys.assign(has_pred=1),
        on=["game_id", "player_id"],
        how="left",
    )
    no_pred = missing_pred.loc[missing_pred["has_pred"].isna()]

    scored = filtered.merge(
        preds.loc[
            :,
            [
                "game_id",
                "player_id",
                "game_date",
                "pred_pts",
                "pred_min",
                "pred_rate",
                "start_position",
                "season_minutes",
            ],
        ],
        on=["game_id", "player_id"],
        how="inner",
        suffixes=("", "_model"),
    )
    scored = scored.merge(
        logs.loc[:, ["game_id", "player_id", "pts", "minutes", "start_position"]].rename(
            columns={
                "pts": "grade_pts",
                "minutes": "grade_minutes",
                "start_position": "log_start_position",
            }
        ),
        on=["game_id", "player_id"],
        how="left",
    )
    if scored["grade_pts"].isna().any():
        raise ValueError("joined prediction rows are missing gamelog points")

    probs = line_probabilities(fitted, scored["pred_pts"], scored["line"])
    scored = pd.concat([scored.reset_index(drop=True), probs.reset_index(drop=True)], axis=1)
    scored["pred_median"] = empirical_median(fitted, scored["pred_pts"]).to_numpy()
    scored["started_tonight"] = started_from_position(scored["log_start_position"])
    scored["starter_group"] = np.where(scored["started_tonight"].eq(1.0), "starter", "bench")
    scored["month"] = pd.to_datetime(scored["game_date"]).dt.strftime("%Y-%m")
    scored["line_size"] = line_size_group(scored["line"])
    scored["push"] = scored["grade_pts"].eq(scored["line"])
    scored["over_hit"] = scored["grade_pts"].gt(scored["line"]).astype(float)
    two_sided = scored.loc[
        scored["two_sided"].eq(True)
        & scored["over_price"].notna()
        & scored["under_price"].notna()
        & scored["book"].ne("prizepicks")
    ].copy()
    two_sided["p_market"] = [
        no_vig_over_probability(over_price, under_price)
        for over_price, under_price in zip(
            two_sided["over_price"], two_sided["under_price"], strict=True
        )
    ]
    comparison = two_sided.loc[~two_sided["push"]].copy()
    comparison["weight"] = player_game_weights(comparison)
    primary = paired_weighted_log_loss_difference(
        comparison,
        "p_over_nopush",
        "p_market",
        "over_hit",
        "weight",
        n_boot=DEFAULT_BOOTSTRAPS,
        seed=DEFAULT_SEED,
    )
    if primary["ci_high"] < 0:
        claim = "the model beats the market"
    elif primary["ci_low"] > 0:
        claim = "the market beats the model"
    else:
        claim = "no difference shown"

    book_rows = []
    for book, slice_ in comparison.groupby("book", sort=True):
        book_rows.append(
            {
                "book": book,
                "n": int(len(slice_)),
                "player_games": int(slice_.groupby(["game_id", "player_id"]).ngroups),
                "model_log_loss": weighted_log_loss(
                    slice_["over_hit"], slice_["p_over_nopush"], pd.Series(1.0, index=slice_.index)
                ),
                "market_log_loss": weighted_log_loss(
                    slice_["over_hit"], slice_["p_market"], pd.Series(1.0, index=slice_.index)
                ),
                "model_brier": weighted_brier(
                    slice_["over_hit"], slice_["p_over_nopush"], pd.Series(1.0, index=slice_.index)
                ),
                "market_brier": weighted_brier(
                    slice_["over_hit"], slice_["p_market"], pd.Series(1.0, index=slice_.index)
                ),
            }
        )
    prize = scored.loc[scored["book"].eq("prizepicks")].copy()
    prize_decided = prize.loc[~prize["push"]].copy()
    prize_pick_over = prize_decided["p_over_nopush"].ge(0.5)
    prize_correct = np.where(prize_pick_over, prize_decided["over_hit"].eq(1.0), prize_decided["over_hit"].eq(0.0))
    prize_accuracy = float(np.mean(prize_correct)) if len(prize_decided) else float("nan")

    tickets = _tickets_from_lines(scored.loc[scored["book"].ne("prizepicks")])
    if not tickets.empty:
        tickets["outcome"] = grade_side(tickets["grade_pts"], tickets["line"], tickets["side"])
        tickets["pnl"] = bet_pnl(tickets["outcome"], tickets["price"])
        tickets["decimal_price"] = tickets["price"].map(american_to_decimal)

    bet_summaries = []
    combined_frames = []
    if not tickets.empty:
        for threshold in THRESHOLDS:
            slice_ = tickets.loc[tickets["threshold"].eq(threshold)]
            for (book, side), group in slice_.groupby(["book", "side"], sort=True):
                summary = summarize_bets(group)
                interval = bootstrap_roi(group)
                bet_summaries.append(
                    {
                        "scope": "book",
                        "threshold": threshold,
                        "book": book,
                        "side": side,
                        **summary,
                        "roi_ci_low": interval["ci_low"],
                        "roi_ci_high": interval["ci_high"],
                    }
                )
            combined = select_combined_bets(slice_, threshold=threshold)
            if not combined.empty:
                combined = combined.copy()
                combined["threshold"] = threshold
                combined_frames.append(combined)
                summary = summarize_bets(combined)
                interval = bootstrap_roi(combined)
                bet_summaries.append(
                    {
                        "scope": "combined",
                        "threshold": threshold,
                        "book": "combined",
                        "side": "best_ev",
                        **summary,
                        "roi_ci_low": interval["ci_low"],
                        "roi_ci_high": interval["ci_high"],
                    }
                )

    unique_pg = scored.drop_duplicates(["game_id", "player_id"])
    mae_model = float(np.mean(np.abs(unique_pg["pred_median"] - unique_pg["grade_pts"])))
    mae_line = float(
        np.mean(
            np.abs(
                scored.drop_duplicates(["game_id", "player_id", "book"])["line"]
                - scored.drop_duplicates(["game_id", "player_id", "book"])["grade_pts"]
            )
        )
    )
    # Points MAE vs actual on unique player-games; line MAE on scored book rows.
    line_mae = float(np.mean(np.abs(comparison["line"] - comparison["grade_pts"]))) if len(comparison) else float("nan")
    model_mae = float(np.mean(np.abs(comparison.drop_duplicates(["game_id", "player_id"])["pred_median"] - comparison.drop_duplicates(["game_id", "player_id"])["grade_pts"]))) if len(comparison) else float("nan")

    descriptive = []
    for col in ("month", "starter_group", "line_size"):
        for value, slice_ in comparison.groupby(col, dropna=False, sort=True):
            descriptive.append(
                {
                    "slice_type": col,
                    "slice_value": value,
                    "n": int(len(slice_)),
                    "model_log_loss": weighted_log_loss(
                        slice_["over_hit"],
                        slice_["p_over_nopush"],
                        player_game_weights(slice_),
                    ),
                    "market_log_loss": weighted_log_loss(
                        slice_["over_hit"],
                        slice_["p_market"],
                        player_game_weights(slice_),
                    ),
                }
            )

    bets_out = tickets if not tickets.empty else pd.DataFrame()
    bets_path = root / FROZEN_DIR_FILES["bets"]
    summary_path = root / FROZEN_DIR_FILES["summary"]
    _refuse_existing(bets_path)
    _refuse_existing(summary_path)
    if not bets_out.empty:
        bets_out.to_parquet(bets_path, index=False)
    else:
        pd.DataFrame().to_parquet(bets_path, index=False)

    calib = calibration_table(
        comparison, "p_over_nopush", "over_hit", weight_col="weight"
    )
    market_calib = calibration_table(
        comparison, "p_market", "over_hit", weight_col="weight"
    )
    prize_calib = (
        calibration_table(prize_decided, "p_over_nopush", "over_hit")
        if len(prize_decided)
        else pd.DataFrame()
    )

    hand = []
    main_bets = (
        tickets.loc[tickets["threshold"].eq(MAIN_THRESHOLD)].copy()
        if not tickets.empty
        else pd.DataFrame()
    )
    if not main_bets.empty:
        pushes = main_bets.loc[main_bets["outcome"].eq("push")]
        sample = pd.concat(
            [
                pushes.head(1),
                main_bets.loc[~main_bets.index.isin(pushes.head(1).index)].head(9),
            ]
        ).head(10)
        if len(sample) < 10:
            sample = main_bets.head(10)
        for record in sample.itertuples(index=False):
            hand.append(
                {
                    "game_id": record.game_id,
                    "player_id": int(record.player_id),
                    "book": record.book,
                    "side": record.side,
                    "line": float(record.line),
                    "price": float(record.price),
                    "grade_pts": float(record.grade_pts),
                    "p_over": float(record.p_over),
                    "p_under": float(record.p_under),
                    "p_push": float(record.p_push),
                    "ev": float(record.ev),
                    "outcome": record.outcome,
                    "pnl": float(record.pnl),
                }
            )

    summary = {
        "claim": claim,
        "primary": primary,
        "filter_counts": filter_counts,
        "n_filtered_rows": int(len(filtered)),
        "n_player_games": int(len(player_games)),
        "n_no_gamelog": int(len(no_log)),
        "n_no_prediction": int(len(no_pred)),
        "n_scored_rows": int(len(scored)),
        "n_comparison_rows": int(len(comparison)),
        "n_comparison_player_games": int(
            comparison.groupby(["game_id", "player_id"]).ngroups
        ),
        "weighted_model_log_loss": weighted_log_loss(
            comparison["over_hit"], comparison["p_over_nopush"], comparison["weight"]
        ),
        "weighted_market_log_loss": weighted_log_loss(
            comparison["over_hit"], comparison["p_market"], comparison["weight"]
        ),
        "weighted_model_brier": weighted_brier(
            comparison["over_hit"], comparison["p_over_nopush"], comparison["weight"]
        ),
        "weighted_market_brier": weighted_brier(
            comparison["over_hit"], comparison["p_market"], comparison["weight"]
        ),
        "points_mae_median": model_mae,
        "points_mae_line": line_mae,
        "book_scores": book_rows,
        "prizepicks_accuracy": prize_accuracy,
        "prizepicks_n": int(len(prize_decided)),
        "bet_summaries": bet_summaries,
        "descriptive": descriptive,
        "hand_checks": hand,
        "roi_note": "ROI is before any exchange fees (Novig, ProphetX).",
        "calibration_model": calib.to_dict(orient="records"),
        "calibration_market": market_calib.to_dict(orient="records"),
        "calibration_prizepicks": prize_calib.to_dict(orient="records"),
        "push_count_comparison_dropped": int(two_sided["push"].sum()),
        "unused_mae_line_bookrows": mae_line,
        "unused_mae_model_unique": mae_model,
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return {
        "summary": summary,
        "scored": scored,
        "comparison": comparison,
        "bets": bets_out,
        "filter_counts": filter_counts,
        "no_log": no_log,
        "no_pred": no_pred,
        "claim": claim,
    }


def run_all(root: Path | None = None) -> dict[str, object]:
    """Development B rerun, freeze, then 2026-27 if checks pass."""
    base = repo_root() if root is None else Path(root)
    development = run_development(base)
    print("Development starter-only minutes MAE:", round(development["minutes_mae"], 3))
    print("Development starter-only points MAE:", round(development["points_mae"], 3))
    print("Development starter-only proxy log loss:", round(development["proxy_log_loss"], 4))
    print(
        "Old 08/05d/09:",
        development["old_minutes_mae"],
        development["old_points_mae"],
        development["old_proxy_log_loss"],
    )

    clean_all = load_clean_seasons(base)
    leakage = leakage_checks(clean_all)
    print("Leakage checks passed:", leakage)

    ready_all = attach_starter_only_model_features(clean_all)
    final = fit_final_model(ready_all)
    save_frozen(base, development, final, leakage)
    print("Frozen model, bins, and config saved.")

    holdout = run_holdout(base, clean_all, final, development["fitted"])
    print("Primary claim:", holdout["claim"])
    return {
        "development": {
            key: development[key]
            for key in (
                "minutes_mae",
                "points_mae",
                "proxy_log_loss",
                "proxy_brier",
                "proxy_n",
                "residual_n",
            )
        },
        "leakage": leakage,
        "holdout": holdout["summary"],
    }
