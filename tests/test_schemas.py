import numpy as np
import pytest

from hierarchical_private_prototype.data.schemas import FeatureCache
from hierarchical_private_prototype.data.tree import PAD, Tree, balanced_paths, contains, tree_distance
from hierarchical_private_prototype.data.tree_stress import STRESS_MODES, stress_paths, strip_padding_control
from hierarchical_private_prototype.threat_model import ThreatModel


def test_tree_padding_and_frontiers(small_tree):
    t = small_tree
    assert t.height == 3
    assert all(t.depth[t.leaf_nodes] == 3)  # every class padded to depth L
    padded_b = t.paths[t.leaf_nodes[2]]
    assert padded_b == ("b", PAD, PAD) and t.canonical[t.leaf_nodes[2]] == ("b",)
    # each record touches exactly one node per depth
    for leaf in t.leaf_nodes:
        assert sorted(t.depth[t.ancestors(int(leaf))].tolist()) == [0, 1, 2, 3]
    # internal representatives of padded classes: ('b',), ('b','~pad'), ('a','one'), ('a','two')
    assert t.leaf_alias_mask().sum() == 4


def test_incidence_and_consistency(small_tree):
    a = small_tree.incidence()
    assert a.shape == (small_tree.n_nodes, 4)
    np.testing.assert_array_equal(a[0], np.ones(4))
    np.testing.assert_array_equal(a[small_tree.leaf_nodes], np.eye(4))
    v = small_tree.aggregate(np.array([1.0, 2.0, 3.0, 4.0]))
    assert small_tree.is_consistent(v)
    v[1] += 1
    assert not small_tree.is_consistent(v)


def test_tree_validation():
    with pytest.raises(ValueError):
        Tree.from_paths([["a"]])
    with pytest.raises(ValueError):
        Tree.from_paths([["a"], ["a", "b"]])  # non-terminal class
    with pytest.raises(ValueError):
        Tree.from_paths([["a", "x"], ["a", "x"]])
    with pytest.raises(ValueError):
        Tree.from_paths([["a", PAD], ["b"]])


def test_distance_and_containment():
    assert tree_distance(("a",), ("a", "b")) == 1
    assert tree_distance(("a", "c"), ("a", "b")) == 2
    assert tree_distance((), ("a", "b")) == 2
    assert contains(("a",), ("a", "b")) and not contains(("a", "c"), ("a", "b")) and contains((), ("x",))


def test_balanced_paths_unique():
    paths = balanced_paths((2, 3))
    assert len(paths) == 6 and len({tuple(p) for p in paths}) == 6


@pytest.mark.parametrize("mode", STRESS_MODES)
def test_stress_modes_keep_classes(mode):
    paths = balanced_paths((2, 2, 2))
    out = stress_paths(paths, mode)
    assert len(out) == len(paths)
    assert [p[-1] for p in out] == [p[-1] for p in paths]
    Tree.from_paths(out)
    if mode == "padding_control":
        assert [list(strip_padding_control(p)) for p in out] == paths
    if mode == "shallow":
        assert max(map(len, out)) == 2
    with pytest.raises(ValueError):
        stress_paths(paths, "bogus")


def test_feature_cache_roundtrip(tmp_path, synthetic):
    cache, _ = synthetic
    cache.save(tmp_path / "ds")
    loaded = FeatureCache.load(tmp_path / "ds")
    np.testing.assert_allclose(np.asarray(loaded.x_test), cache.x_test)
    assert loaded.class_paths == cache.class_paths and loaded.encoder == "synthetic"


def test_feature_cache_validation(synthetic):
    cache, _ = synthetic
    bad = FeatureCache(cache.class_paths, cache.x_train, cache.y_train + 100, cache.x_cal, cache.y_cal,
                       cache.x_test, cache.y_test, "x")
    with pytest.raises(ValueError):
        bad.validate()
    nan = cache.x_cal.copy()
    nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        FeatureCache(cache.class_paths, cache.x_train, cache.y_train, nan, cache.y_cal, cache.x_test,
                     cache.y_test, "x").validate()


def test_threat_model_config():
    tm = ThreatModel.from_config({"delta": 1e-5, "epsilons": [1, 2], "adaptive_fraction": 0.2})
    assert tm.delta == 1e-5 and tm.epsilons == (1, 2)
    g = tm.guarantee(1.0)
    assert abs(g["epsilon_from_rho"] - 1.0) < 1e-9
    with pytest.raises(ValueError):
        ThreatModel.from_config({"releases": 2})
    assert "add/remove" in tm.adjacency
