"""Flat noisy mean with a count floor (draft Section 5.1, first baseline).

Leaf-only Gaussian release at the full budget (same gamma and accountant as
HPP), prototype ``Y_c / max(1, N_c)``, no projection, no distance
correction, arg-max leaf prediction.
"""
from __future__ import annotations

from ..data.schemas import ReconciledRelease
from ._prototype_common import score_release
from .base import Mechanism, MechanismContext, MechanismOutput, register


@register("flat_noisy")
class FlatNoisy(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        assert ctx.flat_release is not None, "flat transcript required"
        rel = ctx.flat_release
        stat = ReconciledRelease(rel.values, rel.raw_factor, rel.rho, None, True)
        return score_release(ctx, stat, corrected=False, projected=False, backoff=False)
