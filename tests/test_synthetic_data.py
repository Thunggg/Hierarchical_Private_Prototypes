import numpy as np

from hierarchical_private_prototype.data.splits import cifar_tail_targets, hash_select, shot_group, split_per_class
from hierarchical_private_prototype.data.synthetic import SyntheticSpec, generate


def test_synthetic_schema_and_ground_truth(synthetic):
    cache, truth = synthetic
    assert cache.validate() is cache
    assert truth.class_means.shape == (len(cache.class_paths), cache.dim)
    np.testing.assert_array_equal(np.bincount(cache.y_train, minlength=len(truth.train_counts)), truth.train_counts)
    norms = np.linalg.norm(cache.x_train, axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5)
    assert set(shot_group(truth.train_counts)) >= {"many", "few"}


def test_synthetic_deterministic():
    a, _ = generate(SyntheticSpec(seed=9))
    b, _ = generate(SyntheticSpec(seed=9))
    np.testing.assert_array_equal(a.x_train, b.x_train)
    c, _ = generate(SyntheticSpec(seed=10))
    assert not np.array_equal(a.x_train, c.x_train)


def test_unbalanced_synthetic_needs_padding():
    cache, truth = generate(SyntheticSpec(branching=(3, 2), unbalanced=True))
    lengths = {len(p) for p in cache.class_paths}
    assert len(lengths) > 1 and truth.tree.leaf_alias_mask().any()


def test_siblings_closer_than_cousins():
    _, truth = generate(SyntheticSpec(branching=(2, 2), level_scale=3.0, leaf_scale=0.5, seed=1))
    m = truth.class_means
    assert np.linalg.norm(m[0] - m[1]) < np.linalg.norm(m[0] - m[2])


def test_public_splits():
    rows = [{"label": c, "id": f"{c}-{i}"} for c in range(3) for i in range(4)]
    cal, test = split_per_class(rows, "ns")
    assert len(cal) == len(test) == 6 and not ({r["id"] for r in cal} & {r["id"] for r in test})
    assert hash_select(range(100), 10, "x") == hash_select(range(100), 10, "x")
    targets = cifar_tail_targets()
    assert max(targets.values()) == 500 and min(targets.values()) == 5 and sum(targets.values()) == 10847
