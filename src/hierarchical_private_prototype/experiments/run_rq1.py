"""RQ1 (How much do rare leaves gain?): main grid, Tables 1 and 3-6, Fig. 5 left.

Thin wrapper: ``python -m hierarchical_private_prototype.experiments.run_rq1 --config configs/rq1.yaml``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..utils.io import load_config
from ..utils.logging import configure
from .run_experiment import stage_evaluate, stage_run

DEFAULT_CONFIG = "configs/rq1.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    configure("INFO")
    run_dir = stage_run(load_config(args.config), Path(args.config).stem, Path(args.out), args.run_id)
    stage_evaluate(run_dir)
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
