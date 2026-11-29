"""Command line: parse records, fit parameters, run the backtest."""

from __future__ import annotations

import argparse
import logging

from src.backtest import holdout_window, run_backtest, validation_window
from src.config import L3Config
from src.data import build_or_load_records, load_box, reconcile_with_box
from src.fit import fit_params


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Layer 3 two-step possession usage model")
    parser.add_argument("command", choices=("parse", "fit", "validate", "backtest"))
    parser.add_argument("--games", type=int, default=None,
                        help="games to evaluate (default: config for backtest, all for validate)")
    parser.add_argument("--sims", type=int, default=None, help="simulations per game (default: config)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("l1env").setLevel(logging.WARNING)
    cfg = L3Config()

    if args.command == "parse":
        records = build_or_load_records(cfg, rebuild=True)
        cfg.reports.mkdir(parents=True, exist_ok=True)
        path = cfg.reports / "parse_reconciliation.csv"
        reconcile_with_box(records, load_box(cfg)).to_csv(path, index=False)
        print(path)
    elif args.command == "fit":
        records = build_or_load_records(cfg)
        params = fit_params(records.chances, records.rebounds, records.possessions, bins=cfg.bins, shrink=cfg.shrink)
        params.save(cfg.artifacts / "params")
        print(cfg.artifacts / "params")
    else:
        window = validation_window(cfg) if args.command == "validate" else holdout_window(cfg)
        print(run_backtest(cfg, window, n_games=args.games, n_sims=args.sims))


if __name__ == "__main__":
    main()
