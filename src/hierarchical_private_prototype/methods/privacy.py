"""Privacy accounting for the one-shot release (draft Section 4 step 2, Prop. 1).

* Noise scales ``a_S = R^2/(2 gamma)`` and ``a_n = 1/(2(1-gamma))`` (Eq. 1).
* Sum share ``gamma = sqrt(d)/(1+sqrt(d))`` (Section 5.1, from anchor #23734 Eq. 4).
* zCDP cost of a Gaussian query with sensitivity Delta and per-coordinate
  variance sigma^2 is Delta^2/(2 sigma^2) (Bun & Steinke 2016, Prop. 1.6).
* Conversion used by the draft for matched (epsilon, delta):
  ``rho = (sqrt(log(1/delta)+eps) - sqrt(log(1/delta)))^2`` and its inverse
  ``eps = rho + 2 sqrt(rho log(1/delta))`` (Bun & Steinke 2016, Prop. 1.3).

The closed forms are cross-checked against Google's ``dp_accounting`` RDP
accountant in ``tests/test_theory_checks.py`` (a Gaussian mechanism with
zCDP rho has RDP curve alpha * rho).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def sum_share(dim: int) -> float:
    """gamma = sqrt(d)/(1+sqrt(d)) (draft Section 5.1; anchor #23734 Eq. 4)."""
    if dim < 1:
        raise ValueError("dimension must be positive")
    return math.sqrt(dim) / (1.0 + math.sqrt(dim))


def noise_constants(dim: int, radius: float = 1.0, gamma: float | None = None) -> tuple[float, float]:
    """Return ``(a_S, a_n)`` of Eq. (1)."""
    gamma = sum_share(dim) if gamma is None else gamma
    if not 0 < gamma < 1:
        raise ValueError("gamma must lie in (0, 1)")
    return radius**2 / (2.0 * gamma), 1.0 / (2.0 * (1.0 - gamma))


def rho_for_epsilon(epsilon: float, delta: float) -> float:
    """Sufficient zCDP budget for (epsilon, delta)-DP (draft Section 4, step 2)."""
    if epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("epsilon must be positive and delta in (0, 1)")
    log_inv = math.log(1.0 / delta)
    # numerically stable form of (sqrt(L+eps)-sqrt(L))^2
    return (epsilon / (math.sqrt(log_inv + epsilon) + math.sqrt(log_inv))) ** 2


def epsilon_for_rho(rho: float, delta: float) -> float:
    """Proposition 1: rho-zCDP implies (rho + 2 sqrt(rho log(1/delta)), delta)-DP."""
    if rho < 0 or not 0 < delta < 1:
        raise ValueError("rho must be nonnegative and delta in (0, 1)")
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def gaussian_zcdp(sensitivity: float, variance: float) -> float:
    """zCDP cost Delta^2 / (2 sigma^2) of one Gaussian query."""
    return sensitivity**2 / (2.0 * variance)


@dataclass(frozen=True)
class ReleaseAccount:
    """Per-block zCDP ledger of the hierarchical release (Proposition 1 proof)."""

    rho_sum_blocks: tuple[float, ...]
    rho_count_blocks: tuple[float, ...]

    @property
    def total(self) -> float:
        return float(sum(self.rho_sum_blocks) + sum(self.rho_count_blocks))


def account_release(shares: np.ndarray, dim: int, radius: float = 1.0,
                    gamma: float | None = None) -> ReleaseAccount:
    """Recompute the zCDP cost of every block from the noise variances actually used.

    At depth ell the sum block has sensitivity R and per-coordinate variance
    a_S/rho_ell, the count block sensitivity 1 and variance a_n/rho_ell. One
    record touches one node per depth (after padding), so costs add.
    """
    a_s, a_n = noise_constants(dim, radius, gamma)
    shares = np.asarray(shares, dtype=float)
    sums = tuple(gaussian_zcdp(radius, a_s / r) for r in shares)
    counts = tuple(gaussian_zcdp(1.0, a_n / r) for r in shares)
    return ReleaseAccount(sums, counts)


def accountant_epsilon(shares: np.ndarray, dim: int, delta: float, radius: float = 1.0,
                       gamma: float | None = None) -> float:
    """(epsilon, delta) of the release from Google's ``dp_accounting`` RDP accountant.

    Each Gaussian block is a ``GaussianDpEvent`` with noise multiplier
    sigma/Delta; the composition is converted with the accountant's own
    (tighter than closed-form) RDP-to-DP conversion.
    """
    import dp_accounting

    a_s, a_n = noise_constants(dim, radius, gamma)
    events = []
    for r in np.asarray(shares, dtype=float):
        events.append(dp_accounting.GaussianDpEvent(math.sqrt(a_s / r) / radius))
        events.append(dp_accounting.GaussianDpEvent(math.sqrt(a_n / r)))
    orders = [1 + x / 20.0 for x in range(1, 200)] + list(range(12, 2048))
    accountant = dp_accounting.rdp.RdpAccountant(orders)
    accountant.compose(dp_accounting.ComposedDpEvent(events))
    return float(accountant.get_epsilon(delta))
