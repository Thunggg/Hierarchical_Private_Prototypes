"""Hierarchical sufficient statistics without score correction (Section 5.1).

Same per-level release, WLS consistency, projection and back-off rule as
HPP, with kappa_v = 0. "Tests the contribution of correction." In the
calibration suite it doubles as the correction ablation. Its radii drop
kappa_v, which keeps Proposition 4 valid because the uncorrected score has no
plug-in term (see audits/math_to_code_audit.md, item E4).
"""
from __future__ import annotations

from ..methods.consistency import reconcile_release
from ._prototype_common import score_release
from .base import Mechanism, MechanismContext, MechanismOutput, register


@register("hier_uncorrected")
class HierUncorrected(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        assert ctx.hier_release is not None, "hierarchical transcript required"
        return score_release(ctx, reconcile_release(ctx.tree, ctx.hier_release), corrected=False,
                             projected=True, backoff=True)
