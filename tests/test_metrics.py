import numpy as np
import pytest

from hierarchical_private_prototype.data.schemas import Predictions
from hierarchical_private_prototype.data.tree import Tree
from hierarchical_private_prototype.metrics.metrics import (
    ece,
    isotonic_confidence,
    node_geometry,
    shot_masks,
    summarize,
)
from hierarchical_private_prototype.metrics.statistics import clopper_pearson, mean_sd, paired_differences, t_interval

TREE = Tree.from_paths([["g1", "a"], ["g1", "b"], ["g2", "c"]])


def node(path):
    return TREE.paths.index(tuple(path))


def preds(nodes, forced=None, margin=None):
    nodes = np.array(nodes)
    forced = nodes if forced is None else np.array(forced)
    margin = np.zeros(len(nodes)) if margin is None else np.array(margin, dtype=float)
    return Predictions(nodes, forced, margin, margin.copy())


def test_node_geometry_hand_computed():
    reported = np.array([node(["g1", "a"]), node(["g1"]), node(["g2", "c"]), 0])
    labels = np.array([0, 1, 0, 2])
    correct, dist, depth, leaf = node_geometry(reported, labels, TREE.canonical, TREE.original_paths)
    np.testing.assert_array_equal(correct, [True, True, False, True])
    np.testing.assert_array_equal(dist, [0, 1, 4, 2])
    np.testing.assert_array_equal(depth, [2, 1, 2, 0])
    np.testing.assert_array_equal(leaf, [True, False, True, False])


def test_ece_hand_computed():
    conf = np.array([0.95, 0.95, 0.15, 0.15])
    correct = np.array([1, 0, 0, 0])
    # bin 9: |1.9 - 1| = 0.9 ; bin 1: |0.3 - 0| = 0.3 ; total 1.2 / 4
    assert ece(conf, correct) == pytest.approx(0.3)
    assert ece(np.array([]), np.array([])) is None
    assert ece(np.array([np.nan]), np.array([1])) is None
    assert ece(np.array([1.0, 0.0]), np.array([1, 0])) == pytest.approx(0.0)


def test_isotonic_root_confidence_one_and_missing_calibrator():
    cal_m = np.array([0.1, 0.2, 0.3, 0.4])
    cal_c = np.array([0, 0, 1, 1])
    cal_e = np.array([5, 5, 5, 5])
    conf = isotonic_confidence(cal_m, cal_c, cal_e, np.array([0.05, 0.5, 0.0]), np.array([5, 5, 0]))
    np.testing.assert_allclose(conf, [0.0, 1.0, 1.0])
    conf2 = isotonic_confidence(cal_m, cal_c, np.zeros(4, dtype=int), np.array([0.2]), np.array([5]))
    assert np.isnan(conf2[0])


def test_summarize_all_fields_and_shot_bins():
    leaf = TREE.leaf_nodes
    train_counts = np.array([150, 50, 5])  # many, medium, few
    y_test = np.array([0, 1, 2, 2])
    test = preds([leaf[0], node(["g1"]), leaf[2], 0], forced=[leaf[0], leaf[0], leaf[2], leaf[1]], margin=[1, .5, 1, 0])
    cal = preds([leaf[0], leaf[1], leaf[2]], margin=[1, .5, 1])
    m = summarize(cal=cal, test=test, y_cal=np.array([0, 1, 2]), y_test=y_test, node_paths=TREE.canonical,
                  class_paths=TREE.original_paths, leaf_nodes=leaf, train_counts=train_counts)
    assert m["leaf"] == pytest.approx(0.5)  # ancestor and root count as misses
    assert m["forced_leaf"] == pytest.approx(0.5)
    assert m["hier"] == pytest.approx(1.0)
    assert m["coverage"] == pytest.approx(0.5) and m["root"] == pytest.approx(0.25)
    assert m["conditional_leaf"] == pytest.approx(1.0)
    assert m["distance"] == pytest.approx((0 + 1 + 0 + 2) / 4)
    assert m["many"] == 1.0 and m["medium"] == 0.0 and m["few"] == pytest.approx(0.5)
    assert m["n_few"] == 2 and m["macro_few"] == pytest.approx(0.5)
    assert m["ece"] is not None and m["ece_nonroot"] is not None


def test_summarize_empty_bins_are_none():
    leaf = TREE.leaf_nodes
    test = preds([leaf[0]])
    m = summarize(cal=preds([leaf[0]], margin=[1.0]), test=test, y_cal=np.array([0]), y_test=np.array([0]),
                  node_paths=TREE.canonical, class_paths=TREE.original_paths, leaf_nodes=leaf,
                  train_counts=np.array([500, 500, 500]))
    assert m["few"] is None and m["medium"] is None and m["macro_few"] is None and m["many"] == 1.0


def test_shot_masks_boundaries():
    masks = shot_masks(np.array([101, 100, 20, 19]))
    np.testing.assert_array_equal(masks["many"], [1, 0, 0, 0])
    np.testing.assert_array_equal(masks["medium"], [0, 1, 1, 0])
    np.testing.assert_array_equal(masks["few"], [0, 0, 0, 1])


def test_statistics():
    assert mean_sd([1.0, 2.0, 3.0]) == pytest.approx((2.0, 1.0))
    assert mean_sd([1.0]) is None
    lo, hi = t_interval([1.0, 2.0, 3.0])
    assert lo < 2 < hi
    assert paired_differences({11: 0.5, 29: 0.4}, {11: 0.3, 47: 0.1}) == [pytest.approx(0.2)]
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    assert clopper_pearson(0, 0) is None
