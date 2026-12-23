"""Shared helper: score a (reconciled) release with Eq. (3)/(4), Eq. (25), and Algorithm 1."""
from __future__ import annotations

from ..data.schemas import ReconciledRelease
from ..methods.backoff import blocked_frontiers, predict, release_radii, z_threshold_for_alpha
from ..methods.pdc import apply_parent_shrinkage, build_prototypes
from .base import MechanismContext, MechanismOutput


def score_release(ctx: MechanismContext, statistic: ReconciledRelease, *, corrected: bool, projected: bool,
                  backoff: bool, alpha: float | None = None,
                  allow_parent_shrinkage: bool = False) -> MechanismOutput:
    used_alpha = ctx.alpha if alpha is None else alpha
    backoff_mode = str(ctx.options.get("backoff_mode", "calibrated"))
    z_threshold_opt = ctx.options.get("z_threshold")
    z_threshold = float(z_threshold_opt) if z_threshold_opt is not None else None
    require_positive_count = bool(ctx.options.get("require_positive_count", False))
    parent_shrinkage = allow_parent_shrinkage and bool(ctx.options.get("parent_shrinkage", False))

    protos = build_prototypes(statistic, ctx.radius, ctx.gamma, corrected=corrected, projected=projected)
    if parent_shrinkage:
        protos = apply_parent_shrinkage(ctx.tree, protos)
    radii = release_radii(protos, used_alpha)
    cal = predict(
        ctx.tree,
        protos,
        radii,
        ctx.cache.x_cal,
        backoff=backoff,
        backoff_mode=backoff_mode,
        z_threshold=z_threshold,
        alpha=used_alpha,
        require_positive_count=require_positive_count,
    )
    test = predict(
        ctx.tree,
        protos,
        radii,
        ctx.cache.x_test,
        backoff=backoff,
        backoff_mode=backoff_mode,
        z_threshold=z_threshold,
        alpha=used_alpha,
        require_positive_count=require_positive_count,
    )
    blocked = blocked_frontiers(ctx.tree, protos, radii)
    leaves = ctx.tree.leaf_nodes
    unresolved_leaves = int((~radii.supported[leaves]).sum())
    used_tau = (
        z_threshold
        if z_threshold is not None
        else (z_threshold_for_alpha(used_alpha) if backoff_mode == "calibrated" else None)
    )
    info = {
        "backoff_mode": backoff_mode,
        "z_threshold": used_tau,
        "supported_nodes": int(radii.supported.sum()),
        "unresolved_nodes": int((~radii.supported).sum()),
        "unresolved_leaf_fraction": float(unresolved_leaves / max(1, len(leaves))),
        "positive_count_leaves": int((protos.counts[leaves] > 0).sum()),
        "blocked_levels": int(blocked.sum()),
        "leaf_frontier_blocked": bool(blocked[-1]),
        "parent_shrinkage": parent_shrinkage,
    }
    return MechanismOutput(cal, test, statistic, info)
