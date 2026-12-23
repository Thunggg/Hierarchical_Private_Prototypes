"""Closed forms of Theorem 2, Corollary 1, Theorem 3 and Proposition 4.

All quantities are "factors": variances divided by the common scale a_S (per
sum coordinate) or a_n (count), in units of 1/rho.
"""
from __future__ import annotations

import math

import numpy as np

from ..data.tree import Tree
from ..methods.consistency import reconcile


def marginal_factors(tree: Tree, rho: float, shares: np.ndarray) -> np.ndarray:
    """h_v = A_v B^{-1} A_v^T with B = A^T diag(rho_ell) A (Theorem 2)."""
    _, h = reconcile(tree, rho * np.asarray(shares, dtype=float))
    return h


def flat_factors(tree: Tree, rho: float) -> np.ndarray:
    """Equal-budget flat factor m_v / rho (Theorem 2)."""
    return tree.descendant_leaf_counts() / rho


def leaf_lower_bound(rho: float) -> float:
    """Theorem 2: for a leaf, h_v >= 1/rho."""
    return 1.0 / rho


def internal_improvement_condition(tree: Tree, rho: float, shares: np.ndarray) -> np.ndarray:
    """Theorem 2 sufficient condition rho_{ell(v)} > rho / m_v (per node)."""
    m = tree.descendant_leaf_counts()
    return rho * np.asarray(shares)[tree.depth] > rho / m


def sum_risk(dim: int, a_s: float, h: np.ndarray) -> np.ndarray:
    """Theorem 2: E||S_hat - S||^2 = d a_S h_v."""
    return dim * a_s * np.asarray(h)


def count_risk(a_n: float, h: np.ndarray) -> np.ndarray:
    """Theorem 2: E(n_hat - n)^2 = a_n h_v."""
    return a_n * np.asarray(h)


def mean_mse_bound(dim: int, a_s: float, a_n: float, radius: float, h: float, n: float) -> float:
    """Theorem 2, Eq. (msebound) for n_v > 0."""
    if n <= 0:
        raise ValueError("bound stated for n_v > 0")
    return (8 * (dim * a_s + radius**2 * a_n) * h / n**2
            + 8 * radius**2 * math.exp(-n**2 / (8 * a_n * h)))


def mean_mse_leading(dim: int, a_s: float, a_n: float, mu_norm_sq: float, h: float, n: float) -> float:
    """Theorem 2 small-noise term (d a_S + a_n ||mu||^2) h / n^2 (interior mean, n > 1)."""
    return (dim * a_s + a_n * mu_norm_sq) * h / n**2


def four_leaf_example(rho: float) -> dict[str, float]:
    """Worked example after Theorem 2: root share rho/4, leaf share 3 rho/4, four leaves."""
    return {"root_factor": 16 / (7 * rho), "root_flat": 4 / rho,
            "leaf_factor": 8 / (7 * rho), "leaf_flat": 1 / rho}


def balanced_eigenvalues(group_sizes: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """u_k = sum_{ell >= k} m_ell rho_ell (proof of Theorem 3)."""
    m = np.asarray(group_sizes, dtype=float)
    return np.cumsum((m * np.asarray(shares, dtype=float))[::-1])[::-1]


def agreement_failure_probability(n_nodes: int, t: float) -> float:
    """Proposition 4: the simultaneous event fails with probability at most 3|V| e^{-t} (= alpha)."""
    return 3 * n_nodes * math.exp(-t)


def chi_norm_tail(dim: int, t: float) -> float:
    """Laurent-Massart: P(||G|| > sqrt(d) + sqrt(2t)) <= e^{-t}; returns the bound."""
    return math.exp(-t)
