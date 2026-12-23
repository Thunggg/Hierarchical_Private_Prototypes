"""Adaptive observer (draft Appendix B, "Ablations and adaptive query stress").

The observer sees the released classifier and, after scoring each public
unlabelled candidate once, chooses the bottom decile of queries by leaf
interval slack (lower leaf margin minus best competing upper score). A
seeded uniformly drawn subset of the same size is the control. Ground-truth
labels are looked up only after selection. The selection tests whether
ambiguous queries expose poor utility or trivial back-off. It does not touch
private records and makes no membership-leakage claim. Capabilities and the
fraction come from ``ThreatModel``.
"""
from __future__ import annotations

import numpy as np

from ..data.schemas import Predictions
from ..threat_model import ThreatModel
from ..utils.seeding import derived_rng


def adaptive_selection(test: Predictions, threat: ThreatModel) -> np.ndarray:
    """Indices of the lowest-slack ``adaptive_fraction`` of the candidate pool (label-free)."""
    count = max(1, int(len(test.leaf_slack) * threat.adaptive_fraction))
    return np.argsort(test.leaf_slack, kind="stable")[:count]


def random_control(n_pool: int, count: int, seed: int) -> np.ndarray:
    return derived_rng(seed, "adaptive_random_control").choice(n_pool, count, replace=False)
