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

from dataclasses import dataclass

import numpy as np

from ..data.schemas import ReconciledRelease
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
