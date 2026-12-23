"""Algorithm 1, line 2: per-depth Gaussian sums and counts (draft Eq. 1).

At each node ``v`` on depth ``ell``:

    Y_v = S_v + Z_v,   Z_v ~ N(0, a_S I_d / rho_ell)
    N_v = n_v + xi_v,  xi_v ~ N(0, a_n / rho_ell)

The flat comparator (draft Section 4 "Theoretical Analysis") puts all of
``rho`` on the leaves and sums descendant leaf estimates for internal nodes,
giving raw factor ``m_v / rho``.

Ported from the drafting scaffold (``sufficient_statistics``, ``measurement``).
"""
from __future__ import annotations

import numpy as np

from ..data.schemas import Release
from ..data.tree import Tree
from ..utils.validation import labels_in_range, positive_shares
from .features import bound_features
from .privacy import noise_constants


def sufficient_statistics(tree: Tree, x: np.ndarray, y: np.ndarray, radius: float = 1.0,
                          batch_size: int = 4096) -> np.ndarray:
    """True node statistics ``[S_v, n_v]`` for every node (|V| x (d+1))."""
    y = labels_in_range(y, tree.n_leaves)
    if len(x) != len(y):
        raise ValueError("features and labels are misaligned")
    leaf = np.zeros((tree.n_leaves, x.shape[1] + 1))
    for start in range(0, len(y), batch_size):
        labels = y[start:start + batch_size]
        np.add.at(leaf[:, :-1], labels, bound_features(x[start:start + batch_size], radius))
        np.add.at(leaf[:, -1], labels, 1.0)
    return tree.aggregate(leaf)


def _scale_vector(dim: int, radius: float, gamma: float | None) -> np.ndarray:
    a_s, a_n = noise_constants(dim, radius, gamma)
    return np.r_[np.full(dim, a_s), a_n]


def hierarchical_release(tree: Tree, truth: np.ndarray, rho: float, shares: np.ndarray,
                         rng: np.random.Generator, radius: float = 1.0,
                         gamma: float | None = None) -> Release:
    """Eq. (1). ``shares`` are fractions of ``rho`` per depth (sum to one)."""
    shares = positive_shares(shares, len(tree.frontier))
    if not np.isclose(shares.sum(), 1.0, atol=1e-9):
        raise ValueError("level shares must sum to one (sum_ell rho_ell = rho)")
    dim = truth.shape[1] - 1
    precision = rho * shares  # rho_ell
    raw = 1.0 / precision[tree.depth]
    noise = rng.normal(size=truth.shape) * np.sqrt(_scale_vector(dim, radius, gamma)[None, :] * raw[:, None])
    return Release(truth + noise, raw, rho, rho * shares, "hierarchical")


def flat_release(tree: Tree, truth: np.ndarray, rho: float, rng: np.random.Generator,
                 radius: float = 1.0, gamma: float | None = None) -> Release:
    """Equal-budget flat comparator: all of rho on leaves, ancestors by summation."""
    dim = truth.shape[1] - 1
    noise = rng.normal(size=(tree.n_leaves, dim + 1)) * np.sqrt(_scale_vector(dim, radius, gamma) / rho)
    values = tree.aggregate(truth[tree.leaf_nodes] + noise)
    return Release(values, tree.descendant_leaf_counts() / rho, rho, None, "flat")
