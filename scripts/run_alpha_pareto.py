#!/usr/bin/env python
"""Wrapper for dense alpha-sweep Pareto evaluation and matched-operating-point comparison."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hierarchical_private_prototype.experiments.alpha_pareto import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
