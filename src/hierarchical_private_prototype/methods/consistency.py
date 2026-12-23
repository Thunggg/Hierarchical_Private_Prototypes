"""Algorithm 1, line 3: weighted tree consistency (draft Eq. 2, Lemma 1).

``t_hat = A (A^T W A)^{-1} A^T W y`` with ``W = diag(rho_{ell(v)})``,
independently for counts and each sum coordinate (Hay et al. 2010).
``h_v = A_v B^{-1} A_v^T`` with ``B = A^T W A`` is the marginal variance
factor: marginal sum noise is ``a_S h_v`` per coordinate and count noise
``a_n h_v``.

``reconcile`` implements the two-pass recursion of Lemma 1 (Appendix C) in
O(|V|(d+1)); ``wls_dense`` is the literal Eq. (2) used as a test oracle.
Ported from the drafting scaffold ``reconcile``.
"""
from __future__ import annotations

import numpy as np

from ..data.schemas import ReconciledRelease, Release
from ..data.tree import Tree
from ..utils.validation import positive_shares


def reconcile(tree: Tree, precision_per_depth: np.ndarray,
              observed: np.ndarray | None = None) -> tuple[np.ndarray | None, np.ndarray]:
    """Lemma 1 (Recursive reconciliation).

    Parameters
    ----------
    precision_per_depth: ``rho_ell`` for each depth (any positive scale).
    observed: node observations (|V| x c) or ``None`` to compute only ``h``.

    Returns ``(t_hat, h)``; ``h`` is in units of 1/precision.
    """
    precision_per_depth = positive_shares(precision_per_depth, len(tree.frontier))
    precision = precision_per_depth[tree.depth]
    upward = 1.0 / precision  # r_v, then s_v^up
    centres = None if observed is None else np.array(observed, dtype=float, copy=True)
    # bottom-up pass (children have larger indices than parents)
    for v in range(tree.n_nodes - 1, -1, -1):
        ch = tree.children[v]
        if ch.size:
            s = upward[ch].sum()
            upward[v] = 1.0 / (precision[v] + 1.0 / s)  # (r_v^{-1} + s^{-1})^{-1}
            if centres is not None:
                b = centres[ch].sum(axis=0)  # type: ignore[index]
                centres[v] = upward[v] * (precision[v] * centres[v] + b / s)  # type: ignore[index]  # s^up (y/r + b/s)
    variance = upward.copy()  # h_root = s_root^up
    estimates = None if centres is None else centres.copy()
    # top-down pass
    for v, ch in enumerate(tree.children):
        if ch.size:
            s = upward[ch].sum()
            p = upward[ch] / s
            variance[ch] = upward[ch] - p**2 * s + p**2 * variance[v]
            if estimates is not None:
                residual = estimates[v] - centres[ch].sum(axis=0)  # type: ignore[index]
                estimates[ch] = centres[ch] + p[:, None] * residual  # type: ignore[index]
    return estimates, variance


def wls_dense(tree: Tree, precision_per_depth: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Literal Eq. (2): t_hat = A (A^T W A)^{-1} A^T W y and h = diag(A B^{-1} A^T)."""
    a = tree.incidence()
    w = np.asarray(precision_per_depth, dtype=float)[tree.depth]
    info = a.T @ (w[:, None] * a)
    estimate = a @ np.linalg.solve(info, a.T @ (w[:, None] * observed))
    h = np.einsum("ij,ji->i", a, np.linalg.solve(info, a.T))
    return estimate, h


def reconcile_release(tree: Tree, release: Release) -> ReconciledRelease:
    """Apply Eq. (2) to a hierarchical release; flat releases are already consistent."""
    if release.kind == "flat":
        return ReconciledRelease(release.values, release.raw_factor, release.rho, None, True)
    assert release.shares is not None
    estimates, h = reconcile(tree, release.shares, release.values)
    assert estimates is not None
    return ReconciledRelease(estimates, h, release.rho, release.shares, True)


def skip_consistency(release: Release) -> ReconciledRelease:
    """Ablation 'without consistency': raw per-level statistics and raw variances."""
    return ReconciledRelease(release.values, release.raw_factor, release.rho, release.shares, False)
