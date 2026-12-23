"""Public label tree with unary padding (draft Section 2, "Preliminaries").

The draft pads every short leaf with an evaluation-transparent unary chain so
that each record contributes to exactly one node per depth. Frontier
``V_ell`` is the set of nodes at depth ``ell`` (root depth 0, leaves depth L).
A padded node is identified with its original leaf for prediction semantics
(``canonical``) and tree distance.

Reused with restructuring from the drafting scaffold ``paper/code/hpp.py``
(``Tree``), see ``docs/implementation_notes.md``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PAD = "~pad"


@dataclass(frozen=True)
class Tree:
    """Padded rooted tree.

    Attributes
    ----------
    paths: node paths (tuples of names), node 0 is the root ``()``; sorted by
        (depth, path) so that parents precede children.
    canonical: path of each node with padding removed (prediction label).
    original_paths: unpadded class paths, index = class id.
    parent: parent index per node (-1 for root).
    children: child index arrays per node.
    frontier: node indices per depth, ``frontier[ell]`` is ``V_ell``.
    leaf_nodes: node index (depth L) of each class id.
    depth: depth per node.
    """

    paths: tuple[tuple[str, ...], ...]
    canonical: tuple[tuple[str, ...], ...]
    original_paths: tuple[tuple[str, ...], ...]
    parent: np.ndarray
    children: tuple[np.ndarray, ...]
    frontier: tuple[np.ndarray, ...]
    leaf_nodes: np.ndarray
    depth: np.ndarray

    @classmethod
    def from_paths(cls, class_paths: Sequence[Sequence[str]]) -> Tree:
        original = [tuple(str(part) for part in path) for path in class_paths]
        if len(original) < 2 or any(not path or PAD in path for path in original):
            raise ValueError("expected at least two nonempty class paths; '~pad' is reserved")
        if len(set(original)) != len(original):
            raise ValueError("duplicate class paths")
        leaves = set(original)
        if any(path[:i] in leaves for path in original for i in range(1, len(path))):
            raise ValueError("each class must be terminal (add a distinct class terminal)")
        height = max(map(len, original))
        padded = [path + (PAD,) * (height - len(path)) for path in original]
        paths = tuple(sorted({p[:i] for p in padded for i in range(height + 1)},
                             key=lambda path: (len(path), path)))
        index = {p: i for i, p in enumerate(paths)}
        parent = np.array([-1] + [index[p[:-1]] for p in paths[1:]], dtype=np.int64)
        children: list[list[int]] = [[] for _ in paths]
        for i in range(1, len(paths)):
            children[parent[i]].append(i)
        depth = np.array([len(p) for p in paths], dtype=np.int64)
        canonical = tuple(p[:p.index(PAD)] if PAD in p else p for p in paths)
        return cls(paths=paths, canonical=canonical, original_paths=tuple(original),
                   parent=parent, children=tuple(np.asarray(c, dtype=np.int64) for c in children),
                   frontier=tuple(np.flatnonzero(depth == level) for level in range(height + 1)),
                   leaf_nodes=np.array([index[p] for p in padded], dtype=np.int64), depth=depth)

    # ------------------------------------------------------------------ sizes
    @property
    def n_nodes(self) -> int:
        return len(self.paths)

    @property
    def n_leaves(self) -> int:
        return len(self.leaf_nodes)

    @property
    def height(self) -> int:
        """L, the depth of the leaf frontier."""
        return len(self.frontier) - 1

    # ------------------------------------------------------------- operators
    def aggregate(self, leaf_values: np.ndarray) -> np.ndarray:
        """Return ``A @ leaf_values``: every node gets the sum over descendant leaves."""
        leaf_values = np.asarray(leaf_values, dtype=np.float64)
        values = np.zeros((self.n_nodes, *leaf_values.shape[1:]), dtype=np.float64)
        values[self.leaf_nodes] = leaf_values
        for v in range(self.n_nodes - 1, 0, -1):
            values[self.parent[v]] += values[v]
        return values

    def incidence(self) -> np.ndarray:
        """Dense descendant incidence matrix ``A`` (|V| x K), rows ``A_v``."""
        return self.aggregate(np.eye(self.n_leaves))

    def descendant_leaf_counts(self) -> np.ndarray:
        """``m_v``: number of descendant leaves of every node."""
        return self.aggregate(np.ones(self.n_leaves))

    def is_consistent(self, values: np.ndarray, atol: float = 1e-8) -> bool:
        """Definition 1 (Tree consistency): every parent equals the sum of its children."""
        values = np.asarray(values, dtype=np.float64)
        return bool(np.allclose(values, self.aggregate(values[self.leaf_nodes]), atol=atol))

    def leaf_alias_mask(self) -> np.ndarray:
        """True for internal padded representatives whose canonical label is a class."""
        labels = set(self.original_paths)
        return np.array([p in labels for p in self.canonical]) & (self.depth < self.height)

    def ancestors(self, node: int) -> list[int]:
        out = [node]
        while self.parent[out[-1]] >= 0:
            out.append(int(self.parent[out[-1]]))
        return out


def tree_distance(reported: tuple[str, ...], target: tuple[str, ...]) -> int:
    """Edges between two nodes of the original (unpadded) tree."""
    common = 0
    for left, right in zip(reported, target):
        if left != right:
            break
        common += 1
    return len(reported) + len(target) - 2 * common


def contains(reported: tuple[str, ...], target: tuple[str, ...]) -> bool:
    """Hierarchical correctness: ``reported`` is an ancestor of (or equal to) ``target``."""
    return len(reported) <= len(target) and target[:len(reported)] == reported


def balanced_paths(branching: Sequence[int], prefix: str = "n") -> list[list[str]]:
    """Class paths of a balanced tree with the given branching factor per depth."""
    paths: list[list[str]] = [[]]
    for level, factor in enumerate(branching):
        paths = [p + [f"{prefix}{level}_{i}"] for p in paths for i in range(factor)]
    # make names unique along the path by qualifying with the parent path
    return [["/".join(p[:i + 1]) for i in range(len(p))] for p in paths]
