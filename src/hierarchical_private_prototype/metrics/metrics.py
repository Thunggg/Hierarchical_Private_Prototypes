"""Every metric of the draft (Section 5.1 "Metrics" and Appendix B).

* Exact leaf accuracy over all queries, by shot bin many (n > 100), medium
  (20 <= n <= 100), few (n < 20); an ancestor prediction counts as a miss.
* Forced-leaf accuracy (arg-max leaf before back-off) and macro accuracy
  within each shot bin.
* Hierarchical accuracy: credit ``v`` if it contains the target leaf.
* Mean tree distance (edges, original unpadded tree).
* Leaf coverage, mean depth, root frequency, conditional leaf accuracy.
* Label calibration: isotonic map from emitted-node margin to ancestor
  correctness fitted on the calibration split (Zadrozny & Elkan 2002), ten-bin
  ECE on test (Guo et al. 2017), with and without root outputs; root outputs
  get confidence one.

All functions are safe for empty groups (return ``None``) and ties.
Ported and refactored from the drafting scaffold ``run.py`` (``summarize``).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..data.schemas import Predictions
from ..data.splits import FEW_THRESHOLD, MANY_THRESHOLD
from ..data.tree import contains, tree_distance

ECE_BINS = 10


def mean_or_none(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else None


def node_geometry(reported: np.ndarray, labels: np.ndarray, node_paths: Sequence[tuple[str, ...]],
                  class_paths: Sequence[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per query: hierarchical correctness, tree distance, reported depth, exact-leaf flag."""
    leaf_set = set(class_paths)
    n = len(labels)
    correct = np.zeros(n, dtype=bool)
    distance = np.zeros(n, dtype=np.int64)
    depth = np.zeros(n, dtype=np.int64)
    is_leaf = np.zeros(n, dtype=bool)
    for i, (v, y) in enumerate(zip(reported, labels)):
        p, q = node_paths[int(v)], class_paths[int(y)]
        correct[i] = contains(p, q)
        distance[i] = tree_distance(p, q)
        depth[i] = len(p)
        is_leaf[i] = p in leaf_set
    return correct, distance, depth, is_leaf


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float | None:
    """Ten-bin expected calibration error with equal-width bins on [0, 1]."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidence.size == 0:
        return None
    if not np.all(np.isfinite(confidence)):
        return None
    index = np.minimum((np.clip(confidence, 0, 1) * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += abs(float((confidence[mask] - correct[mask]).sum()))
    return total / confidence.size


def isotonic_confidence(cal_margin: np.ndarray, cal_correct: np.ndarray, cal_emitted: np.ndarray,
                        test_margin: np.ndarray, test_emitted: np.ndarray) -> np.ndarray:
    """Calibrated confidence for test outputs; root outputs get 1.

    Fitted only on nonroot calibration outputs. If calibration never emits a
    nonroot node there is no calibrator and nonroot test confidences are NaN
    (ECE is then reported as missing rather than invented).
    """
    from sklearn.isotonic import IsotonicRegression

    conf = np.ones(len(test_margin))
    fit_mask = cal_emitted != 0
    need = test_emitted != 0
    if need.any():
        if fit_mask.any():
            model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            model.fit(cal_margin[fit_mask], cal_correct[fit_mask].astype(float))
            conf[need] = model.predict(test_margin[need])
        else:
            conf[need] = np.nan
    return conf


def shot_masks(train_count_per_query: np.ndarray) -> dict[str, np.ndarray]:
    c = np.asarray(train_count_per_query)
    return {"many": c > MANY_THRESHOLD, "medium": (c >= FEW_THRESHOLD) & (c <= MANY_THRESHOLD),
            "few": c < FEW_THRESHOLD}


def summarize(*, cal: Predictions, test: Predictions, y_cal: np.ndarray, y_test: np.ndarray,
              node_paths: Sequence[tuple[str, ...]], class_paths: Sequence[tuple[str, ...]],
              leaf_nodes: np.ndarray, train_counts: np.ndarray, subset: np.ndarray | None = None) -> dict[str, Any]:
    """All reported metrics for one mechanism, one seed, one query subset."""
    cal_correct, _, _, _ = node_geometry(cal.emitted, y_cal, node_paths, class_paths)
    confidence = isotonic_confidence(cal.margin, cal_correct, cal.emitted, test.margin, test.emitted)
    if subset is not None:
        test = test.subset(subset)
        y_test = np.asarray(y_test)[subset]
        confidence = confidence[subset]
    y_test = np.asarray(y_test)
    correct, distance, depth, is_leaf = node_geometry(test.emitted, y_test, node_paths, class_paths)
    exact = correct & is_leaf
    forced_exact = test.forced_leaf == leaf_nodes[y_test]
    nonroot = test.emitted != 0
    valid = bool(np.all(np.isfinite(confidence)))
    out: dict[str, Any] = {
        "queries": int(len(y_test)),
        "leaf": mean_or_none(exact),
        "forced_leaf": mean_or_none(forced_exact),
        "hier": mean_or_none(correct),
        "distance": mean_or_none(distance),
        "coverage": mean_or_none(is_leaf),
        "depth": mean_or_none(depth),
        "root": mean_or_none(~nonroot),
        "conditional_leaf": mean_or_none(exact[is_leaf]),
        "ece": ece(confidence, correct) if valid else None,
        "ece_nonroot": ece(confidence[nonroot], correct[nonroot]) if valid else None,
    }
    counts = np.asarray(train_counts)[y_test]
    for name, mask in shot_masks(counts).items():
        out[name] = mean_or_none(exact[mask])
        out[f"forced_{name}"] = mean_or_none(forced_exact[mask])
        out[f"hier_{name}"] = mean_or_none(correct[mask])
        out[f"distance_{name}"] = mean_or_none(distance[mask])
        out[f"depth_{name}"] = mean_or_none(depth[mask])
        out[f"root_{name}"] = mean_or_none(~nonroot[mask])
        classes, inverse = np.unique(y_test[mask], return_inverse=True)
        out[f"macro_{name}"] = (float(np.mean(np.bincount(inverse, weights=exact[mask]) / np.bincount(inverse)))
                                if classes.size else None)
        out[f"n_{name}"] = int(mask.sum())
    return out
