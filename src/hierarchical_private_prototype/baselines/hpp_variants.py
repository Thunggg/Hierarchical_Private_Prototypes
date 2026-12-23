"""HPP and its single-component ablations on the shared hierarchical transcript.

* ``hpp``: Algorithm 1.
* ``without_consistency``: raw per-level statistics; "recompute score
  uncertainty from the raw per-level variances" (RQ3).
* ``without_correction``: kappa = 0 (equivalent to ``hier_uncorrected``).
* ``without_backoff``: forced arg-max leaf of the corrected coherent model.
"""
from __future__ import annotations

from ..methods.consistency import reconcile_release, skip_consistency
from ._prototype_common import score_release
from .base import Mechanism, MechanismContext, MechanismOutput, register


def _hier(ctx: MechanismContext):  # type: ignore[no-untyped-def]
    assert ctx.hier_release is not None, "hierarchical transcript required"
    return ctx.hier_release


@register("hpp")
class HPP(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return score_release(ctx, reconcile_release(ctx.tree, _hier(ctx)), corrected=True, projected=True,
                             backoff=True, allow_parent_shrinkage=True)


@register("without_consistency")
class WithoutConsistency(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return score_release(ctx, skip_consistency(_hier(ctx)), corrected=True, projected=True, backoff=True)


@register("without_correction")
class WithoutCorrection(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return score_release(ctx, reconcile_release(ctx.tree, _hier(ctx)), corrected=False, projected=True,
                             backoff=True)


@register("without_backoff")
class WithoutBackoff(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return score_release(ctx, reconcile_release(ctx.tree, _hier(ctx)), corrected=True, projected=True,
                             backoff=False, allow_parent_shrinkage=True)
