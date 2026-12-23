"""Input validation shared by data, methods and experiments."""
from __future__ import annotations

import numpy as np


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite_matrix(x: np.ndarray, name: str = "array") -> np.ndarray:
    x = np.asarray(x)
    require(x.ndim == 2, f"{name} must be 2-D, got shape {x.shape}")
    require(bool(np.all(np.isfinite(x))), f"{name} contains non-finite values")
    return x


def positive_shares(shares: np.ndarray, levels: int) -> np.ndarray:
    shares = np.asarray(shares, dtype=float)
    require(shares.shape == (levels,), f"expected {levels} level shares, got {shares.shape}")
    require(bool(np.all(np.isfinite(shares)) and np.all(shares > 0)),
            "positive finite budget required at every depth")
    return shares


def labels_in_range(y: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(y)
    require(y.ndim == 1, "labels must be 1-D")
    require(bool(np.all((y >= 0) & (y < n_classes))), "labels outside the public label set")
    return y.astype(np.int64)
