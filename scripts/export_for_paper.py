#!/usr/bin/env python
"""Wrapper for ``hpp export``; see ``python -m hierarchical_private_prototype.cli export --help``."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hierarchical_private_prototype.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["export", *sys.argv[1:]]))
