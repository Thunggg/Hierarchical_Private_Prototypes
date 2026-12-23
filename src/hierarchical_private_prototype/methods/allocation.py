"""Level allocation (draft Theorem 3 and Appendix B "Mechanism controls").

``balanced_split`` is the closed form of Theorem 3 (Eq. 5) for balanced,
strictly refining frontiers and positive workload weights, with adjacent
block pooling (pool-adjacent-violators on r_k = beta_k / c_k).

``public_split`` minimizes the public linear objective ``sum_v w_ell h_v``
on a real tree by the recursion of Lemma 1, subject to a per-depth floor of
``0.01/(L+1)`` of the total (Appendix B). ``allocation_variants`` builds the
RQ2 comparison set (uniform, balanced closed form with a one-percent uniform
mix, leaf shares 0.2/0.4/0.6/0.8).

Ported from the drafting scaffold (``balanced_split``, ``public_split``,
``allocation_variants``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..data.tree import Tree
from .consistency import reconcile

DEFAULT_FLOOR_FRACTION = 0.01  # Appendix B: at least 0.01/(L+1) of rho per depth
DEFAULT_LEAF_SHARES = (0.2, 0.4, 0.6, 0.8)
BALANCED_UNIFORM_MIX = 0.01


@dataclass(frozen=True)
class AllocationCoefficients:
    q: np.ndarray
    beta: np.ndarray
    c: np.ndarray

    @property
    def r(self) -> np.ndarray:
        return self.beta / self.c


def allocation_coefficients(group_sizes: ArrayLike, weights: ArrayLike) -> AllocationCoefficients:
    """beta_k, c_k, q_k of Theorem 3. ``group_sizes[ell] = m_ell`` (m_0 > ... > m_L = 1)."""
    m: np.ndarray = np.asarray(group_sizes, dtype=float)
    w: np.ndarray = np.asarray(weights, dtype=float)
    if m.shape != w.shape or m[-1] != 1 or np.any(np.diff(m) >= 0) or np.any(w <= 0):
        raise ValueError("strictly refining balanced frontiers (m_L = 1) and positive weights required")
    groups = m[0] / m  # number of nodes at depth k when the root covers m_0 leaves
    q = np.diff(np.r_[0.0, groups])  # rank(P_k - P_{k-1})
    c = np.diff(np.r_[0.0, 1.0 / m])  # c_0 = 1/m_0, c_k = 1/m_k - 1/m_{k-1}
    beta = q * np.cumsum((w * m)[::-1])[::-1]  # q_k sum_{ell >= k} w_ell m_ell
    return AllocationCoefficients(q, beta, c)


def pooled_precisions(beta: ArrayLike, c: ArrayLike, rho: float = 1.0) -> np.ndarray:
    """Solve min sum_k beta_k/u_k s.t. sum_k c_k u_k = rho, u_0 >= ... >= u_L > 0.

    Block pooling of Theorem 3: pool adjacent blocks whose weighted mean
    r = B/C increases from left to right; u_k = rho sqrt(B_J/C_J) / sum_H sqrt(B_H C_H).

    Note (audits/math_to_code_audit.md, T3-a): under Theorem 3's hypotheses
    q_k / c_k = m_0 for every k, hence r_k = m_0 sum_{ell>=k} w_ell m_ell is
    strictly decreasing and no pooling ever occurs. The general routine is
    kept (and tested on general inputs) because the draft states it.
    """
    beta_a: np.ndarray = np.asarray(beta, dtype=float)
    c_a: np.ndarray = np.asarray(c, dtype=float)
    if np.any(beta_a <= 0) or np.any(c_a <= 0) or beta_a.shape != c_a.shape:
        raise ValueError("positive beta and c of equal length required")
    blocks: list[tuple[int, int, float, float]] = []
    for k in range(len(beta_a)):
        blocks.append((k, k + 1, float(beta_a[k]), float(c_a[k])))
        while len(blocks) > 1:
            (lo, _, b1, c1), (_, hi, b2, c2) = blocks[-2], blocks[-1]
            if b1 / c1 >= b2 / c2:
                break
            blocks[-2:] = [(lo, hi, b1 + b2, c1 + c2)]
    normalisation = sum(math.sqrt(b * cost) for _, _, b, cost in blocks)
    u = np.empty_like(beta_a)
    for lo, hi, b, cost in blocks:
        u[lo:hi] = rho * math.sqrt(b / cost) / normalisation
    return u


def balanced_split(group_sizes: ArrayLike, weights: ArrayLike, rho: float = 1.0) -> np.ndarray:
    """Theorem 3, Eq. (5): optimal per-depth shares rho_k (they sum to ``rho``)."""
    co = allocation_coefficients(group_sizes, weights)
    m = np.asarray(group_sizes, dtype=float)
    u = pooled_precisions(co.beta, co.c, rho)
    return (u - np.r_[u[1:], 0.0]) / m  # rho_k = (u_k - u_{k+1}) / m_k


def balanced_objective(group_sizes: ArrayLike, weights: ArrayLike, shares: np.ndarray) -> float:
    """sum_k beta_k / u_k with u_k = sum_{ell >= k} m_ell rho_ell (proof of Theorem 3)."""
    co = allocation_coefficients(group_sizes, weights)
    m = np.asarray(group_sizes, dtype=float)
    u = np.cumsum((m * np.asarray(shares, dtype=float))[::-1])[::-1]
    return float(np.sum(co.beta / u))


def tree_objective(tree: Tree, shares: np.ndarray, weights: ArrayLike | None = None) -> float:
    """Public linear workload sum_ell w_ell sum_{v in V_ell} h_v via Lemma 1."""
    w = np.ones(len(tree.frontier)) if weights is None else np.asarray(weights, dtype=float)
    _, h = reconcile(tree, np.asarray(shares, dtype=float))
    return float(np.sum(w[tree.depth] * h))


def public_split(tree: Tree, weights: ArrayLike | None = None,
                 floor_fraction: float = DEFAULT_FLOOR_FRACTION) -> np.ndarray:
    """Numeric minimizer of ``tree_objective`` on the floored share simplex (RQ2 default split)."""
    from scipy.optimize import minimize

    levels = len(tree.frontier)
    uniform = np.full(levels, 1.0 / levels)
    reference = tree_objective(tree, uniform, weights)

    def risk(s: np.ndarray) -> float:
        return tree_objective(tree, s, weights) / reference

    result = minimize(risk, uniform, method="SLSQP",
                      bounds=[(floor_fraction / levels, 1.0)] * levels,
                      constraints=[{"type": "eq", "fun": lambda s: s.sum() - 1.0}],
                      options={"ftol": 1e-12, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"public allocation optimisation failed: {result.message}")
    shares = np.clip(result.x, floor_fraction / levels, None)
    return shares / shares.sum()


def balanced_group_sizes(tree: Tree) -> list[float] | None:
    """m_ell per depth if every node on each frontier covers the same number of leaves."""
    m = tree.descendant_leaf_counts()
    sizes = []
    for frontier in tree.frontier:
        values = np.unique(m[frontier])
        if values.size != 1:
            return None
        sizes.append(float(values[0]))
    if any(a <= b for a, b in zip(sizes, sizes[1:])):
        return None
    return sizes


def allocation_variants(tree: Tree, default: np.ndarray,
                        leaf_shares: Sequence[float] = DEFAULT_LEAF_SHARES) -> dict[str, np.ndarray]:
    """RQ2 comparison set (Appendix B, "Mechanism controls")."""
    levels = len(default)
    uniform = np.full(levels, 1.0 / levels)
    variants = {"default": np.asarray(default, dtype=float), "uniform": uniform}
    sizes = balanced_group_sizes(tree)
    if sizes is not None:
        closed = balanced_split(sizes, np.ones(levels))
        variants["balanced_formula"] = (1 - BALANCED_UNIFORM_MIX) * closed + BALANCED_UNIFORM_MIX * uniform
    for fraction in leaf_shares:
        shares = np.full(levels, (1.0 - fraction) / (levels - 1))
        shares[-1] = fraction
        variants[f"leaf_{fraction:.2f}"] = shares
    return variants
