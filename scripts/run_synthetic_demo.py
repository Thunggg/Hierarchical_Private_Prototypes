#!/usr/bin/env python
"""Synthetic smoke test of the whole pipeline (CPU, about a minute).

Runs the RQ1, RQ2 and RQ3 suites on generated data plus the quick theory
checks. Every output is labelled "synthetic smoke-test output, not a paper
result".

    python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hierarchical_private_prototype.experiments.run_experiment import stage_evaluate, stage_run  # noqa: E402
from hierarchical_private_prototype.experiments.verify_theory import verify  # noqa: E402
from hierarchical_private_prototype.utils.io import load_config  # noqa: E402
from hierarchical_private_prototype.utils.logging import configure  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "synthetic_demo.yaml"))
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    parser.add_argument("--all-suites", action="store_true", default=True,
                        help="also run the smoke twins of rq2 and rq3 (default)")
    parser.add_argument("--skip-theory", action="store_true")
    args = parser.parse_args()
    configure("INFO")
    out = Path(args.out)
    configs = [Path(args.config)]
    if args.all_suites:
        configs += [ROOT / "configs" / "smoke_rq2.yaml", ROOT / "configs" / "smoke_rq3.yaml"]
    for cfg_path in configs:
        cfg = load_config(cfg_path)
        if not cfg.get("data", {}).get("synthetic"):
            raise SystemExit(f"{cfg_path} is not a synthetic config")
        run_dir = stage_run(cfg, cfg_path.stem, out)
        stage_evaluate(run_dir)
        print(run_dir)
    if not args.skip_theory:
        results = verify(out / "theory_checks", quick=True)
        for name, result in results.items():
            print(f"theory check {name}: {'PASS' if result['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
