"""Common interface for HPP, its ablations and the baselines.

A mechanism receives a ``MechanismContext`` (public tree, cache, true node
statistics, budget, shared transcripts) and returns calibration and test
``Predictions``. Within-release ablations share the hierarchical transcript;
flat baselines share the flat transcript, exactly as in the draft's
"paired" design (Appendix B: "Share the Gaussian transcript for
within-release ablations").
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..data.schemas import FeatureCache, Predictions, Release
from ..data.tree import Tree


@dataclass
class MechanismContext:
    tree: Tree
    cache: FeatureCache
    truth: np.ndarray
    epsilon: float
    delta: float
    rho: float
    shares: np.ndarray
    seed: int
    alpha: float
    radius: float = 1.0
    gamma: float | None = None
    hier_release: Release | None = None
    flat_release: Release | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class MechanismOutput:
    cal: Predictions
    test: Predictions
    statistic: Any = None  # reconciled release used (for MSE diagnostics), if any
    info: dict[str, Any] = field(default_factory=dict)


class Mechanism(ABC):
    name: str = "mechanism"
    is_dummy: bool = False

    @abstractmethod
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        ...


MECHANISMS: dict[str, Callable[[], Mechanism]] = {}


def register(name: str) -> Callable[[type[Mechanism]], type[Mechanism]]:
    def wrap(cls: type[Mechanism]) -> type[Mechanism]:
        cls.name = name
        MECHANISMS[name] = cls
        return cls
    return wrap


def get_mechanism(name: str) -> Mechanism:
    # import modules for their registration side effects
    from . import (  # noqa: F401
        dp_sgd_probe,
        dummy,
        flat_noisy,
        flat_pdc,
        hier_uncorrected,
        hpp_variants,  # noqa: F401
    )

    if name not in MECHANISMS:
        raise KeyError(f"unknown mechanism {name!r}; known: {sorted(MECHANISMS)}")
    return MECHANISMS[name]()
