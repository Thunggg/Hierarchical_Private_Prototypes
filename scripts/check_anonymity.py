#!/usr/bin/env python
"""Fail if a directory contains identifying strings (used by ``make anonymous-archive``).

Patterns: e-mail addresses, absolute user home paths (Windows and POSIX) and
the identifying tokens listed in ``HPP_ANON_TOKENS`` (comma separated, set by
the authors locally; never committed).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PATTERNS = [
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9_.-]+", re.IGNORECASE),
    re.compile(r"/(home|Users)/[A-Za-z0-9_.-]+/"),
]
ALLOWED = {"noreply@anthropic.com", "anon.email@domain.com"}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "outputs"}
TEXT = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".cff", ".sh", ".cfg", ".csv", ".json", ".tex", ""}


def main(root: str) -> int:
    tokens = [t.strip().lower() for t in os.environ.get("HPP_ANON_TOKENS", "").split(",") if t.strip()]
    hits = []
    for path in Path(root).rglob("*"):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if not path.is_file() or path.suffix not in TEXT or path.name == "check_anonymity.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in PATTERNS:
            for match in pattern.findall(text) if pattern.groups == 0 else [m.group(0) for m in pattern.finditer(text)]:
                if match not in ALLOWED:
                    hits.append(f"{path}: {match}")
        lowered = text.lower()
        hits += [f"{path}: token {t!r}" for t in tokens if t in lowered]
    for hit in hits:
        print(hit)
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
