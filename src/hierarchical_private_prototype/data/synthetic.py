"""Synthetic hierarchical long-tailed features with known ground truth.

For tests and smoke runs only; never a substitute for a benchmark. Class
means follow the tree: each node adds a Gaussian offset to its parent's
centre, so siblings are closer than cousins. Training counts follow a
geometric tail spanning the many / medium / few shot bins used by the draft.
Features are scaled to norm ``R`` (draft: "normalized to norm R").
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .schemas import FeatureCache
from .tree import Tree, balanced_paths


@dataclass
class SyntheticSpec:
    branching: Sequence[int] = (4, 4)
    dim: int = 24
    head_count: int = 130
    tail_count: int = 5
    cal_per_class: int = 8
    test_per_class: int = 12
    level_scale: float = 1.0
    leaf_scale: float = 0.45
    noise_scale: float = 1.0
    radius: float = 1.0
    unbalanced: bool = False
    seed: int = 1503


@dataclass
class SyntheticTruth:
    tree: Tree
    class_means: np.ndarray  # pre-normalisation centres
    train_counts: np.ndarray


def _class_paths(spec: SyntheticSpec) -> list[list[str]]:
    paths = balanced_paths(spec.branching, prefix="s")
    if spec.unbalanced:
        # deepen every third top-level branch by one extra level, keeping classes terminal
        out = []
        for path in paths:
            if int(path[0].split("_")[-1]) % 3 == 0:
                out.append(path[:-1] + [path[-2] + "/extra"] + [path[-1] + "/leaf"])
            else:
                out.append(path)
        paths = out
    return paths


def generate(spec: SyntheticSpec | None = None) -> tuple[FeatureCache, SyntheticTruth]:
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    paths = _class_paths(spec)
    tree = Tree.from_paths(paths)
    k = tree.n_leaves
    centre: dict[tuple[str, ...], np.ndarray] = {(): np.zeros(spec.dim)}
    for node_path in tree.paths[1:]:
        scale = spec.leaf_scale if node_path in set(tree.original_paths) else spec.level_scale
        centre[node_path] = centre[node_path[:-1]] + scale * rng.normal(size=spec.dim)
    means = np.stack([centre[tuple(p)] for p in tree.original_paths])
    ratio = spec.tail_count / spec.head_count
    counts = np.maximum(1, np.floor(spec.head_count * ratio ** (np.arange(k) / max(1, k - 1)))).astype(int)
    counts = counts[rng.permutation(k)]

    def draw(per_class: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.repeat(np.arange(k), per_class)
        x = means[y] + spec.noise_scale * rng.normal(size=(len(y), spec.dim))
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        x = spec.radius * x / np.where(norm > 0, norm, 1.0)
        return x.astype(np.float32), y.astype(np.int64)

    x_train, y_train = draw(counts)
    x_cal, y_cal = draw(np.full(k, spec.cal_per_class))
    x_test, y_test = draw(np.full(k, spec.test_per_class))
    cache = FeatureCache(class_paths=[list(p) for p in tree.original_paths], x_train=x_train,
                         y_train=y_train, x_cal=x_cal, y_cal=y_cal, x_test=x_test, y_test=y_test,
                         encoder="synthetic", dataset="synthetic",
                         metadata={"synthetic": True, "label": "synthetic smoke-test output, not a paper result",
                                   "spec": {k_: (list(v) if isinstance(v, tuple) else v)
                                            for k_, v in spec.__dict__.items()}})
    return cache.validate(), SyntheticTruth(tree=tree, class_means=means, train_counts=counts)
