"""Shared fixtures. No network, GPU or external data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hierarchical_private_prototype.data.synthetic import SyntheticSpec, generate  # noqa: E402
from hierarchical_private_prototype.data.tree import Tree  # noqa: E402


@pytest.fixture
def root_dir() -> Path:
    return ROOT


@pytest.fixture
def small_tree() -> Tree:
    """Unbalanced tree with a short leaf ['b'] that needs padding."""
    return Tree.from_paths([["a", "one"], ["a", "two"], ["b"], ["c", "d", "three"]])


@pytest.fixture
def synthetic():
    return generate(SyntheticSpec(branching=(3, 2), dim=8, head_count=200, tail_count=5, seed=3))


@pytest.fixture
def well_separated():
    """High-count, well-separated balanced data: leaf emissions are possible at large budgets."""
    return generate(SyntheticSpec(branching=(2, 2), dim=4, head_count=3000, tail_count=2500, leaf_scale=3.0,
                                  level_scale=3.0, noise_scale=0.1, cal_per_class=20, test_per_class=30, seed=5))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def tiny_config(**over):
    cfg = {"suite": "main", "datasets": ["synthetic"], "epsilons": [8], "seeds": [11, 29, 47], "delta": 1e-6,
           "alpha": 0.1, "radius": 1.0, "floor_fraction": 0.01, "shares": None, "gap_diagnostics": True,
           "resume": False, "record_timing": False, "probe_sample_rate": 0.05, "probe_steps": 3, "probe_lr": 0.5,
           "probe_clip": 1.0, "probe_nominal_sizes": {},
           "methods": ["hpp", "flat_noisy", "flat_pdc", "flat_matched", "hier_uncorrected", "dp_sgd"],
           "data": {"synthetic": True, "root": None,
                    "synthetic_spec": {"branching": [3, 2], "dim": 8, "head_count": 300, "seed": 3,
                                       "unbalanced": True}},
           "threat_model": {"delta": 1e-6}}
    cfg.update(over)
    return cfg
