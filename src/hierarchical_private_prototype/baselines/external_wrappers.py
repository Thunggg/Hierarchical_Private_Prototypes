"""Wrappers for external code that is not vendored here.

No external API is invented: each wrapper documents the expected inputs and
outputs and raises ``NotImplementedError`` with a TODO until the authors
connect the real code. Tests exercise them only through their documented
failure mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PRDCWrapper:
    """Anchor #23734 Section 3.2: public-regularized distance correction (PRDC).

    Out of scope for the draft's comparison ("The anchor includes a separate
    retrieval variant requiring a public bank. The comparison uses its no-bank
    method and matches information access."). Kept as an interface so that a
    future sensitivity run can plug in the anchor's official code.

    Expected inputs
    ---------------
    noisy_sums: (K, d) released class sums; noisy_counts: (K,);
    public_bank: (M, d) public features from the same encoder; rho_s: float.
    Expected output: (K, d) regularised prototypes and (K,) corrections.

    TODO(authors): obtain the anchor's reference implementation (if released)
    and wire it here; do not reimplement from the paper text without review.
    """

    top_k: int = 32

    def prototypes(self, noisy_sums: np.ndarray, noisy_counts: np.ndarray, public_bank: np.ndarray,
                   rho_s: float) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("PRDC needs the anchor's code and a public bank; intentionally out of scope.")


@dataclass
class OpacusAccountantCheck:
    """Optional cross-check of the DP-SGD noise multiplier with Opacus' RDP accountant.

    Requires ``pip install -e .[gpu]`` (Opacus). Uses the documented public
    function ``opacus.accountants.utils.get_noise_multiplier``.
    """

    def noise_multiplier(self, epsilon: float, delta: float, sample_rate: float, steps: int) -> float:
        try:
            from opacus.accountants.utils import get_noise_multiplier
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise NotImplementedError("Opacus not installed; install the [gpu] extra") from exc
        return float(get_noise_multiplier(target_epsilon=epsilon, target_delta=delta, sample_rate=sample_rate,
                                          steps=steps, accountant="rdp", epsilon_tolerance=1e-4))


def describe() -> dict[str, Any]:
    return {"PRDCWrapper": "interface only (intentionally_out_of_scope)",
            "OpacusAccountantCheck": "optional cross-check, needs opacus"}
