"""Typed schemas for the objects the draft manipulates.

* ``FeatureCache``: frozen-encoder features for train / calibration / test,
  the public class paths and encoder provenance (draft Section 5.1,
  "Datasets and encoders").
* ``Release``: a Gaussian transcript of node sums and counts together with
  its per-node raw variance factors (Eq. 1).
* ``ReconciledRelease``: the coherent WLS release with marginal factors
  ``h_v`` (Eq. 2, Lemma 1).
* ``Predictions``: emitted nodes, forced leaves and margins (Algorithm 1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..utils.validation import finite_matrix, labels_in_range, require

SPLITS = ("train", "cal", "test")


@dataclass
class FeatureCache:
    class_paths: list[list[str]]
    x_train: np.ndarray
    y_train: np.ndarray
    x_cal: np.ndarray
    y_cal: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    encoder: str
    dataset: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> FeatureCache:
        k = len(self.class_paths)
        require(k >= 2, "need at least two classes")
        dims = set()
        for split in SPLITS:
            x = finite_matrix(getattr(self, f"x_{split}"), f"x_{split}")
            y = labels_in_range(getattr(self, f"y_{split}"), k)
            require(len(x) == len(y) and len(y) > 0, f"empty or misaligned split {split}")
            dims.add(x.shape[1])
        require(len(dims) == 1, f"feature dimension differs across splits: {dims}")
        return self

    @property
    def dim(self) -> int:
        return int(self.x_train.shape[1])

    @classmethod
    def load(cls, directory: str | Path, mmap: bool = True) -> FeatureCache:
        """Load the on-disk cache format documented in ``docs/data_format.md``."""
        directory = Path(directory)
        meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        mode: Literal["r"] | None = "r" if mmap else None
        arrays = {f"{axis}_{split}": np.load(directory / f"{axis}_{split}.npy", mmap_mode=mode)
                  for split in SPLITS for axis in ("x", "y")}
        cache = cls(class_paths=meta["class_paths"], encoder=meta.get("encoder", "unknown"),
                    dataset=meta.get("dataset", directory.name), metadata=meta, **arrays)
        return cache.validate()

    def save(self, directory: str | Path, extra_meta: dict[str, Any] | None = None) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            np.save(directory / f"x_{split}.npy", np.asarray(getattr(self, f"x_{split}"), dtype=np.float32))
            np.save(directory / f"y_{split}.npy", np.asarray(getattr(self, f"y_{split}"), dtype=np.int64))
        meta = {"dataset": self.dataset, "class_paths": self.class_paths, "encoder": self.encoder,
                "counts": {s: int(len(getattr(self, f"y_{s}"))) for s in SPLITS}}
        meta.update(self.metadata)
        meta.update(extra_meta or {})
        (directory / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return directory


@dataclass
class Release:
    """Raw Gaussian transcript: rows are nodes, columns are d sum coordinates + count."""

    values: np.ndarray
    raw_factor: np.ndarray  # per-node variance factor before the a_S / a_n scale
    rho: float
    shares: np.ndarray | None  # per-depth rho_ell (None for the flat comparator)
    kind: str  # "hierarchical" or "flat"

    @property
    def sums(self) -> np.ndarray:
        return self.values[:, :-1]

    @property
    def counts(self) -> np.ndarray:
        return self.values[:, -1]


@dataclass
class ReconciledRelease:
    values: np.ndarray  # coherent sums and counts
    h: np.ndarray  # marginal factors h_v = A_v B^{-1} A_v^T
    rho: float
    shares: np.ndarray | None
    consistent: bool

    @property
    def sums(self) -> np.ndarray:
        return self.values[:, :-1]

    @property
    def counts(self) -> np.ndarray:
        return self.values[:, -1]


@dataclass
class Predictions:
    emitted: np.ndarray  # node index returned (0 = root)
    forced_leaf: np.ndarray  # arg-max leaf node before back-off
    margin: np.ndarray  # emitted-node lower margin (confidence input for isotonic calibration)
    leaf_slack: np.ndarray  # leaf interval slack used by the adaptive observer

    def subset(self, idx: np.ndarray) -> Predictions:
        return Predictions(self.emitted[idx], self.forced_leaf[idx], self.margin[idx], self.leaf_slack[idx])
