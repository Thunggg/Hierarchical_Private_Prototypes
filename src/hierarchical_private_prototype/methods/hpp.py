"""Hierarchical Private Prototypes (Algorithm 1), end to end.

``HierarchicalPrivatePrototypes.fit`` performs lines 1-4 (bound features,
Gaussian release, reconciliation, prototypes and radii) and ``predict``
performs lines 5-13. The ablation switches reproduce the draft's
within-release ablations ("disable consistency, correction, and back-off
separately") on a shared transcript via ``from_release``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schemas import Predictions, ReconciledRelease, Release
from ..data.tree import Tree
from .allocation import public_split
from .backoff import BACKOFF_MODES, Radii, predict, release_radii
from .consistency import reconcile_release, skip_consistency
from .pdc import PrototypeSet, apply_parent_shrinkage, build_prototypes
from .privacy import rho_for_epsilon
from .release import hierarchical_release, sufficient_statistics


@dataclass
class HPPConfig:
    epsilon: float = 1.0
    delta: float = 1e-6
    alpha: float = 0.10  # Appendix B: fixed default of the alpha sweep
    radius: float = 1.0  # Section 5.1: R = 1
    gamma: float | None = None  # None -> sqrt(d)/(1+sqrt(d))
    shares: list[float] | None = None  # None -> public_split(tree)
    consistency: bool = True
    correction: bool = True
    backoff: bool = True
    backoff_mode: str = "calibrated"
    z_threshold: float | None = None
    projected: bool = True
    floor_fraction: float = 0.01
    parent_shrinkage: bool = False

    def __post_init__(self) -> None:
        if self.backoff_mode not in BACKOFF_MODES:
            raise ValueError(f"backoff_mode must be one of {BACKOFF_MODES}, got {self.backoff_mode!r}")

    @property
    def rho(self) -> float:
        return rho_for_epsilon(self.epsilon, self.delta)


@dataclass
class HierarchicalPrivatePrototypes:
    tree: Tree
    config: HPPConfig = field(default_factory=HPPConfig)
    release_: Release | None = None
    reconciled_: ReconciledRelease | None = None
    prototypes_: PrototypeSet | None = None
    radii_: Radii | None = None

    def resolve_shares(self) -> np.ndarray:
        if self.config.shares is not None:
            return np.asarray(self.config.shares, dtype=float)
        return public_split(self.tree, floor_fraction=self.config.floor_fraction)

    def fit(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> HierarchicalPrivatePrototypes:
        truth = sufficient_statistics(self.tree, x, y, self.config.radius)  # line 1
        release = hierarchical_release(self.tree, truth, self.config.rho, self.resolve_shares(), rng,
                                       self.config.radius, self.config.gamma)  # line 2
        return self.from_release(release)

    def from_release(self, release: Release) -> HierarchicalPrivatePrototypes:
        """Lines 3-4 on a given transcript (postprocessing, no extra privacy cost)."""
        self.release_ = release
        self.reconciled_ = (reconcile_release(self.tree, release) if self.config.consistency
                            else skip_consistency(release))  # line 3
        self.prototypes_ = build_prototypes(self.reconciled_, self.config.radius, self.config.gamma,
                                            corrected=self.config.correction,
                                            projected=self.config.projected)  # line 4
        if self.config.parent_shrinkage:
            self.prototypes_ = apply_parent_shrinkage(self.tree, self.prototypes_)
        self.radii_ = release_radii(self.prototypes_, self.config.alpha)
        return self

    def predict(self, x: np.ndarray) -> Predictions:
        if self.prototypes_ is None or self.radii_ is None:
            raise RuntimeError("call fit() or from_release() first")
        return predict(
            self.tree,
            self.prototypes_,
            self.radii_,
            x,
            backoff=self.config.backoff,
            backoff_mode=self.config.backoff_mode,
            z_threshold=self.config.z_threshold,
            alpha=self.config.alpha,
        )

    def canonical_labels(self, nodes: np.ndarray) -> list[tuple[str, ...]]:
        return [self.tree.canonical[int(v)] for v in nodes]
