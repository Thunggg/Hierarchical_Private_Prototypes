"""Deterministic public splits and selections (draft Appendix B, Table 2).

All selections are keyed by a public SHA-256 hash with a fixed namespace so
they are reproducible and independent of private data.
Ported from the drafting scaffold ``prepare.py``.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import numpy as np

# Namespaces used by the drafting scaffold; keep them so manifests match.
INAT_SPECIES_NAMESPACE = "M3-inat-v1"
INAT_VAL_NAMESPACE = "M3-inat-val-v1"
CIFAR_TAIL_NAMESPACE = "M3-cifar-tail-v1"
CIFAR_INDEX_NAMESPACE = "M3-cifar-index-v1"
CIFAR_VAL_NAMESPACE = "M3-cifar-val-v1"
AIRCRAFT_VAL_NAMESPACE = "M3-aircraft-val-v1"

# Shot-bin thresholds (draft Section 5.1, "Metrics"; Zhong et al. 2021).
MANY_THRESHOLD = 100  # many: n > 100
FEW_THRESHOLD = 20  # few: n < 20; medium: 20 <= n <= 100


def keyed(value: Any, namespace: str) -> str:
    return hashlib.sha256(f"{namespace}:{value}".encode()).hexdigest()


def hash_select(ids: Iterable[Any], count: int, namespace: str) -> list[Any]:
    """Select ``count`` ids by public hash order, returned in sorted id order."""
    ids = list(ids)
    if not 0 < count <= len(ids):
        raise ValueError(f"cannot select {count} of {len(ids)}")
    return sorted(sorted(ids, key=lambda i: keyed(i, namespace))[:count])


def split_per_class(rows: list[dict[str, Any]], namespace: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split an external labelled split into disjoint calibration and test halves per class."""
    by_class: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[row["label"]].append(row)
    cal, test = [], []
    for label, group in sorted(by_class.items()):
        if len(group) < 2:
            raise ValueError(f"the external split needs at least two images for class {label}")
        ordered = sorted(group, key=lambda r: keyed(r["id"], namespace))
        mid = len(ordered) // 2
        cal.extend(ordered[:mid])
        test.extend(ordered[mid:])
    return cal, test


def cifar_tail_targets(n_classes: int = 100, head: int = 500, ratio: float = 100.0) -> dict[int, int]:
    """Geometric per-class targets from ``head`` down to ``head/ratio`` (Table 2: 500 to 5)."""
    ordering = sorted(range(n_classes), key=lambda label: keyed(label, CIFAR_TAIL_NAMESPACE))
    counts = np.floor(head * (1.0 / ratio) ** (np.arange(n_classes) / (n_classes - 1))).astype(int)
    return dict(zip(ordering, counts.tolist()))


def shot_group(train_count: np.ndarray) -> np.ndarray:
    """Return 'many' / 'medium' / 'few' per entry of training counts."""
    train_count = np.asarray(train_count)
    out = np.full(train_count.shape, "medium", dtype=object)
    out[train_count > MANY_THRESHOLD] = "many"
    out[train_count < FEW_THRESHOLD] = "few"
    return out
