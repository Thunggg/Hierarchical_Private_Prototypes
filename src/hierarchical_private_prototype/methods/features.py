"""Algorithm 1, line 1: bound frozen training and query features.

Draft Section 2: features ``x`` are normalized to norm ``R > 0`` for nonzero
encoder outputs (zero outputs stay zero, so ``||x|| <= R`` always holds).
"""
from __future__ import annotations

import numpy as np


def bound_features(x: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Scale every nonzero row to norm ``radius``; zero rows stay zero."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("features must be 2-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("features contain non-finite values")
    if radius <= 0:
        raise ValueError("radius R must be positive")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(radius * x, norm, out=np.zeros_like(x), where=norm > 0)
