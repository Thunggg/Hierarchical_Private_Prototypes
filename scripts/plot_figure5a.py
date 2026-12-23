#!/usr/bin/env python
"""Generate Figure 5a plots (PNG/PDF) directly from ``paper/code/results/manuscript/rq1.csv``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hierarchical_private_prototype.experiments.plot_previews import plot_figure5a_from_rq1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq1-csv", type=Path, default=Path("paper/code/results/manuscript/rq1.csv"))
    parser.add_argument("--out", type=Path, default=Path("paper/figures/generated"))
    args = parser.parse_args(argv)
    written = plot_figure5a_from_rq1(args.rq1_csv, args.out)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
