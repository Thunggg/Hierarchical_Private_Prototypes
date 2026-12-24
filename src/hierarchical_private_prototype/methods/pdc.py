"""Algorithm 1, line 4: projected distance correction with reconciled variance (Eq. 3).

    b_v     = max{1, n_hat_v, ||S_hat_v|| / R}
    mu_hat  = S_hat_v / b_v
    kappa_v = d a_S h_v / b_v^2
    g_v(x)  = -||x - mu_hat_v||^2 + kappa_v

This is PDC of anchor #23734 (Section 3.1, Eqs. 6-7: lambda_c =
max{n_hat_c, ||Y_c||/r}, correction d sigma_S^2 / lambda_c^2) with the
reconciled marginal variance ``a_S h_v`` in place of raw sum variance, and
with the count floor of one from the anchor's Eq. 5.

Variants used by baselines and ablations:
* ``corrected=False``  -> no kappa (hierarchical uncorrected baseline,
  correction ablation);
* ``projected=False``  -> denominator max{1, n_hat} only (flat noisy mean).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..data.schemas import ReconciledRelease
from ..data.tree import Tree
from .privacy import noise_constants


@dataclass
class PrototypeSet:
    means: np.ndarray  # mu_hat_v
    denominators: np.ndarray  # b_v
    correction: np.ndarray  # kappa_v (zero when uncorrected)
    counts: np.ndarray  # n_hat_v (signed)
    h: np.ndarray  # marginal factor h_v
    a_s: float
    a_n: float
    radius: float

    def scores(self, x: np.ndarray) -> np.ndarray:
        """g_v(x) for all nodes, *up to the per-query constant -||x||^2*.

        ``-||x - mu||^2 = -||x||^2 + 2 x.mu - ||mu||^2``; the first term is the
        same for every node so it cancels in every comparison of Algorithm 1
        and in |g - g_clean| (Prop. 4). ``full_scores`` returns the exact value.
        """
        return 2.0 * (x @ self.means.T) - np.einsum("ij,ij->i", self.means, self.means) + self.correction

    def full_scores(self, x: np.ndarray) -> np.ndarray:
        return self.scores(x) - np.einsum("ij,ij->i", x, x)[:, None]


def build_prototypes(release: ReconciledRelease, radius: float = 1.0, gamma: float | None = None,
                     corrected: bool = True, projected: bool = True) -> PrototypeSet:
    sums, counts = release.sums, release.counts
    dim = sums.shape[1]
    a_s, a_n = noise_constants(dim, radius, gamma)
    floored = np.maximum(1.0, counts)
    denom = np.maximum(floored, np.linalg.norm(sums, axis=1) / radius) if projected else floored
    means = sums / denom[:, None]
    correction = dim * a_s * release.h / denom**2 if corrected else np.zeros(len(counts))
    return PrototypeSet(means, denom, correction, counts, release.h, a_s, a_n, radius)


def clean_prototypes(truth: np.ndarray, radius: float = 1.0) -> PrototypeSet:
    """Clean empirical prototypes mu_v = S_v / n_v (zero for empty nodes), no correction."""
    zero = np.zeros(len(truth))
    rel = ReconciledRelease(truth, zero, 0.0, None, True)
    return build_prototypes(rel, radius=radius, corrected=False, projected=True)


def apply_parent_shrinkage(
    tree: Tree,
    protos: PrototypeSet,
    min_prior_var: float = 1e-6,
    skip_unary: bool = False,
) -> PrototypeSet:
    """Strictly post-processing Empirical-Bayes shrinkage of leaf prototypes toward DP parents.

    Uses only DP-released prototypes, denominators ``b_v``, and public variance
    factors ``a_s * h_v`` (zero extra privacy budget).

    To handle unbalanced padded trees (such as WordNet in ImageNet-LT, where
    short leaves end in unary ``~pad`` chains):
    * By default (``skip_unary=False``), each leaf walks up ``tree.parent`` to
      its nearest branching ancestor ``p`` with ``len(tree.children[p]) >= 2``.
      When ``skip_unary=True``, leaves whose immediate parent has ``< 2``
      children are left unshrunk.
    * Uses the Cauchy--Schwarz / correlation-safe upper bound
      ``v_eff = (w * sqrt(v_leaf) + (1 - w) * sqrt(v_par)) ** 2`` so positive
      WLS leaf-ancestor covariance never causes variance underestimation.
    * Never shrinks a leaf toward an ancestor whose variance ``v_par >= v_leaf``.
    """
    means = protos.means.copy()
    h = protos.h.copy()
    correction = protos.correction.copy()
    dim = means.shape[1]
    leaves = tree.leaf_nodes
    var_per_coord = protos.a_s * protos.h / (protos.denominators ** 2)

    parent_tau: dict[int, float] = {}
    multi_taus: list[float] = []
    for p_int in range(tree.n_nodes):
        children = tree.children[p_int]
        if len(children) >= 2:
            diffs = np.sum((means[children] - means[p_int][None, :]) ** 2, axis=1) / dim
            noise_floor = var_per_coord[children] + var_per_coord[p_int]
            tau_est = float(np.mean(diffs - noise_floor))
            parent_tau[p_int] = max(min_prior_var, tau_est)
            multi_taus.append(parent_tau[p_int])

    fallback_tau = float(np.median(multi_taus)) if multi_taus else max(min_prior_var, 1.0 / dim)
    has_corr = bool(np.any(correction > 0.0))

    for v in leaves:
        v_int = int(v)
        p_int = int(tree.parent[v_int])
        if p_int < 0:
            continue
        if skip_unary:
            if len(tree.children[p_int]) < 2:
                continue
        else:
            while p_int >= 0 and len(tree.children[p_int]) < 2:
                p_int = int(tree.parent[p_int])
            if p_int < 0:
                continue

        v_leaf = float(var_per_coord[v_int])
        v_par = float(var_per_coord[p_int])
        if v_leaf <= v_par or v_leaf <= 0.0:
            continue

        tau_p = parent_tau.get(p_int, fallback_tau)
        w = tau_p / (tau_p + v_leaf) if (tau_p + v_leaf) > 0.0 else 1.0
        means[v_int] = w * means[v_int] + (1.0 - w) * means[p_int]
        # Correlation-safe Cauchy-Schwarz upper bound on variance of w*mu_leaf + (1-w)*mu_par
        v_eff = (w * math.sqrt(v_leaf) + (1.0 - w) * math.sqrt(max(v_par, 0.0))) ** 2
        if protos.a_s > 0.0:
            h[v_int] = v_eff * (float(protos.denominators[v_int]) ** 2) / protos.a_s
        if has_corr:
            correction[v_int] = dim * v_eff

    return PrototypeSet(
        means=means,
        denominators=protos.denominators.copy(),
        correction=correction,
        counts=protos.counts.copy(),
        h=h,
        a_s=protos.a_s,
        a_n=protos.a_n,
        radius=protos.radius,
    )
