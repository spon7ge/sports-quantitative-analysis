from __future__ import annotations

import argparse
import logging

from l1env.config import configure_runtime_env

configure_runtime_env()

from l1env.pipeline import STEPS, run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m l1env", description="Layer 1 game environment pipeline")
    parser.add_argument("step", choices=sorted(STEPS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.step)


if __name__ == "__main__":
    main()
