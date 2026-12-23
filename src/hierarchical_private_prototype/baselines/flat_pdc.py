"""Flat PDC from anchor #23734 and its matched-back-off control.

``flat_pdc``: anchor #23734 Section 3.1 (Eqs. 5-7), the no-bank method:
leaf-only release with rho_S = gamma rho and rho_n = (1-gamma) rho (anchor
Eq. 4), projected noisy mean and correction d sigma_S^2 / lambda_c^2, where
sigma_S^2 = a_S / rho (= h_v for a flat leaf). Arg-max leaf prediction.

``flat_matched`` ("PDC + climb"): draft Section 5.1, "give flat PDC exactly the
same back-off policy and infer ancestors by summing flat leaf statistics";
internal factors are m_v / rho.

The anchor's retrieval variant (PRDC) needs a public feature bank and is not
part of the comparison (draft: "The comparison uses its no-bank method and
matches information access"); see ``external_wrappers.PRDCWrapper``.
"""
from __future__ import annotations

from ..data.schemas import ReconciledRelease
from ._prototype_common import score_release
from .base import Mechanism, MechanismContext, MechanismOutput, register


def _flat_stat(ctx: MechanismContext) -> ReconciledRelease:
    assert ctx.flat_release is not None, "flat transcript required"
    rel = ctx.flat_release
    return ReconciledRelease(rel.values, rel.raw_factor, rel.rho, None, True)


@register("flat_pdc")
class FlatPDC(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return score_release(ctx, _flat_stat(ctx), corrected=True, projected=True, backoff=False)


@register("flat_matched")
class FlatPDCWithBackoff(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return score_release(ctx, _flat_stat(ctx), corrected=True, projected=True, backoff=True)
