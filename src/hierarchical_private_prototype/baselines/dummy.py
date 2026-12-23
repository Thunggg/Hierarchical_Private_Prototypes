"""Dummy mechanisms FOR TESTS ONLY. Never reported as a baseline."""
from __future__ import annotations

import numpy as np

from ..data.schemas import Predictions
from .base import Mechanism, MechanismContext, MechanismOutput, register


def _constant(tree_leaf: int, n: int) -> Predictions:
    v = np.full(n, tree_leaf, dtype=np.int64)
    return Predictions(v, v.copy(), np.zeros(n), np.zeros(n))


@register("dummy_majority")
class DummyMajority(Mechanism):
    """Predicts the most frequent training class (non-private; test fixture)."""

    is_dummy = True

    def run(self, ctx: MechanismContext) -> MechanismOutput:
        top = int(np.bincount(np.asarray(ctx.cache.y_train), minlength=ctx.tree.n_leaves).argmax())
        leaf = int(ctx.tree.leaf_nodes[top])
        return MechanismOutput(_constant(leaf, len(ctx.cache.y_cal)), _constant(leaf, len(ctx.cache.y_test)))


@register("dummy_root")
class DummyRoot(Mechanism):
    """Always returns the root (checks root handling in metrics)."""

    is_dummy = True

    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return MechanismOutput(_constant(0, len(ctx.cache.y_cal)), _constant(0, len(ctx.cache.y_test)))
