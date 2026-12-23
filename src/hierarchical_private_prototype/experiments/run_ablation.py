"""Single-component ablations (consistency, correction, back-off) on the shared transcript.

Thin wrapper: ``python -m hierarchical_private_prototype.experiments.run_ablation --config configs/ablations/consistency.yaml``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..utils.io import load_config
from ..utils.logging import configure
from .run_experiment import stage_evaluate, stage_run

DEFAULT_CONFIG = "configs/ablations/consistency.yaml"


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
