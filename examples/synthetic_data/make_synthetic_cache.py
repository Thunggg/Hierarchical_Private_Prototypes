#!/usr/bin/env python
"""Write a synthetic feature cache in the real on-disk format (for trying adapters and the CLI)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hierarchical_private_prototype import SYNTHETIC_LABEL  # noqa: E402
from hierarchical_private_prototype.data.synthetic import SyntheticSpec, generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).parent / "cache"))
    args = parser.parse_args()
    cache, _ = generate(SyntheticSpec(branching=(3, 3), dim=16, unbalanced=True))
    print(cache.save(Path(args.out) / "synthetic", {"label": SYNTHETIC_LABEL}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
