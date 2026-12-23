"""Public taxonomy stress transforms (draft Section RQ3 and Appendix "Ablations
and adaptive query stress").

* ``original``: the public taxonomy.
* ``shallow``: contract one internal level ("shallower contractions").
* ``unbalanced``: insert three intermediate levels on a public hashed subset of
  branches ("deeper unbalanced versions").
* ``padding_control``: insert three depth-only levels on every branch; tree
  distance is still evaluated on the original tree. This is the paired
  depth-only padding control that separates taxonomy changes from accounting.

Ported from the drafting scaffold ``run.py`` (``stress_paths``,
``evaluation_geometry``).
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

STRESS_MODES = ("original", "shallow", "unbalanced", "padding_control")
_PAD_CONTROL = "padding-control-"


def _stable_hash(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:4], 16)


def stress_paths(class_paths: Sequence[Sequence[str]], mode: str) -> list[list[str]]:
    paths: list[list[str]] = [list(p) for p in class_paths]
    if mode == "original":
        return paths
    if mode == "shallow":
        out = []
        for path in paths:
            if len(path) == 1:
                out.append(path)
                continue
            # contract one internal level: the second level when it exists,
            # otherwise the only internal level (e.g. CIFAR superclasses).
            remove = min(1, len(path) - 2)
            out.append(path[:remove] + path[remove + 1:])
        if len({tuple(p) for p in out}) != len(out):
            raise ValueError("contraction produced duplicate class paths")
        return out
    if mode == "unbalanced":
        return [p[:-1] + [f"{p[0]}|stress-1", f"{p[0]}|stress-2", f"{p[0]}|stress-3"] + p[-1:]
                if _stable_hash(p[0]) % 3 == 0 else p for p in paths]
    if mode == "padding_control":
        return [p[:-1] + [f"{'/'.join(p[:-1])}|{_PAD_CONTROL}{i}" for i in (1, 2, 3)] + p[-1:]
                for p in paths]
    raise ValueError(f"unknown tree stress mode {mode!r}; expected one of {STRESS_MODES}")


def strip_padding_control(path: Sequence[str]) -> tuple[str, ...]:
    """Map a padding-control node path back to the original tree."""
    return tuple(part for part in path if _PAD_CONTROL not in part)
