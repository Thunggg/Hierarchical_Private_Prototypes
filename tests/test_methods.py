import math

import numpy as np
import pytest

from hierarchical_private_prototype.data.schemas import ReconciledRelease
from hierarchical_private_prototype.data.tree import Tree, balanced_paths
from hierarchical_private_prototype.methods.allocation import (
    allocation_variants,
    balanced_group_sizes,
    balanced_objective,
    balanced_split,
    public_split,
    tree_objective,
)
from hierarchical_private_prototype.methods.backoff import (
    BACKOFF_MODES,
    NO_COMPETITOR_MARGIN,
    Radii,
    blocked_frontiers,
    blocking_nodes,
    candidate_margin,
    predict,
    release_radii,
    score_variances,
    z_score_margin,
    z_threshold_for_alpha,
)
from hierarchical_private_prototype.methods.consistency import reconcile, reconcile_release, skip_consistency, wls_dense
from hierarchical_private_prototype.methods.features import bound_features
from hierarchical_private_prototype.methods.hpp import HierarchicalPrivatePrototypes, HPPConfig
from hierarchical_private_prototype.methods.pdc import PrototypeSet, build_prototypes, clean_prototypes
from hierarchical_private_prototype.methods.privacy import (
    account_release,
    epsilon_for_rho,
    gaussian_zcdp,
    noise_constants,
    rho_for_epsilon,
    sum_share,
)
from hierarchical_private_prototype.methods.release import flat_release, hierarchical_release, sufficient_statistics


# ---------------------------------------------------------------- features / privacy
def test_bound_features_radius_and_zero_rows():
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    out = bound_features(x, radius=2.0)
    np.testing.assert_allclose(out[0], [1.2, 1.6])
    np.testing.assert_array_equal(out[1], [0, 0])
    with pytest.raises(ValueError):
        bound_features(np.array([[np.inf, 0.0]]))


def test_privacy_constants_and_conversion():
    assert sum_share(16) == pytest.approx(4 / 5)
    a_s, a_n = noise_constants(16, radius=2.0)
    assert a_s == pytest.approx(4 / (2 * 0.8)) and a_n == pytest.approx(1 / (2 * 0.2))
    for eps in (0.5, 1, 2, 4, 8):
        rho = rho_for_epsilon(eps, 1e-6)
        assert rho == pytest.approx((math.sqrt(math.log(1e6) + eps) - math.sqrt(math.log(1e6))) ** 2)
        assert epsilon_for_rho(rho, 1e-6) == pytest.approx(eps)
    shares = np.array([0.1, 0.3, 0.6])
    assert account_release(2.0 * shares, dim=16).total == pytest.approx(2.0)
    assert gaussian_zcdp(1.0, 0.5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        rho_for_epsilon(-1, 1e-6)


# ---------------------------------------------------------------- release (Eq. 1)
def test_sufficient_statistics(small_tree):
    x = np.array([[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]])
    y = np.array([0, 0, 3])
    truth = sufficient_statistics(small_tree, x, y)
    leaf0 = small_tree.leaf_nodes[0]
    np.testing.assert_allclose(truth[leaf0], [0.6 + 1.0, 0.8, 2.0])
    np.testing.assert_allclose(truth[0], [1.6, 1.8, 3.0])
    assert small_tree.is_consistent(truth)


def test_hierarchical_release_noise_law(small_tree, rng):
    truth = np.zeros((small_tree.n_nodes, 5))
    shares = np.array([0.1, 0.2, 0.3, 0.4])
    rho = 3.0
    draws = np.stack([hierarchical_release(small_tree, truth, rho, shares, rng).values for _ in range(4000)])
    a_s, a_n = noise_constants(4)
    for v in range(small_tree.n_nodes):
        var = 1 / (rho * shares[small_tree.depth[v]])
        assert draws[:, v, :-1].var() == pytest.approx(a_s * var, rel=0.08)
        assert draws[:, v, -1].var() == pytest.approx(a_n * var, rel=0.15)
        assert abs(draws[:, v, -1].mean()) < 5 * math.sqrt(a_n * var / 4000)
    with pytest.raises(ValueError):
        hierarchical_release(small_tree, truth, rho, np.array([0.5, 0.5, 0.5, 0.5]), rng)


def test_flat_release_factor(small_tree, rng):
    truth = np.zeros((small_tree.n_nodes, 3))
    rel = flat_release(small_tree, truth, 2.0, rng)
    np.testing.assert_allclose(rel.raw_factor, small_tree.descendant_leaf_counts() / 2.0)
    assert small_tree.is_consistent(rel.values)


# ---------------------------------------------------------------- consistency (Eq. 2, Lemma 1)
def test_recursive_equals_dense_and_consistent(small_tree, rng):
    shares = np.array([0.05, 0.2, 0.25, 0.5])
    y = rng.normal(size=(small_tree.n_nodes, 3))
    fast, h = reconcile(small_tree, shares, y)
    dense, hd = wls_dense(small_tree, shares, y)
    np.testing.assert_allclose(fast, dense, atol=1e-12)
    np.testing.assert_allclose(h, hd, atol=1e-12)
    assert small_tree.is_consistent(fast)
    assert np.all(h[small_tree.leaf_nodes] >= 1 / shares.sum() - 1e-12)  # Theorem 2 leaf bound


def test_reconcile_is_identity_on_consistent_input(small_tree, rng):
    leaf = rng.normal(size=(4, 2))
    y = small_tree.aggregate(leaf)
    fast, _ = reconcile(small_tree, np.array([0.3, 0.2, 0.1, 0.4]), y)
    np.testing.assert_allclose(fast, y, atol=1e-12)


def test_skip_consistency_keeps_raw(small_tree, rng):
    rel = hierarchical_release(small_tree, np.zeros((small_tree.n_nodes, 3)), 1.0, np.full(4, 0.25), rng)
    raw = skip_consistency(rel)
    assert not raw.consistent and np.array_equal(raw.values, rel.values)
    assert reconcile_release(small_tree, rel).consistent


# ---------------------------------------------------------------- PDC (Eq. 3)
def test_pdc_hand_example():
    values = np.array([[3.0, 4.0, 2.0], [0.2, 0.0, 4.0], [0.1, 0.1, -3.0]])
    rel = ReconciledRelease(values, np.array([0.5, 0.5, 0.5]), 1.0, None, True)
    p = build_prototypes(rel, radius=1.0, gamma=0.5)
    a_s = 1.0  # R^2/(2 gamma)
    np.testing.assert_allclose(p.denominators, [5.0, 4.0, 1.0])  # projection, count, floor
    np.testing.assert_allclose(p.means[0], [0.6, 0.8])
    np.testing.assert_allclose(p.correction, 2 * a_s * 0.5 / np.array([25.0, 16.0, 1.0]))
    x = np.array([[1.0, 0.0]])
    np.testing.assert_allclose(p.full_scores(x)[0], -np.sum((x - p.means) ** 2, axis=1) + p.correction)
    q = build_prototypes(rel, 1.0, 0.5, corrected=False, projected=False)
    np.testing.assert_allclose(q.denominators, [2.0, 4.0, 1.0])
    assert np.all(q.correction == 0)


def test_clean_prototypes_are_means(small_tree):
    x = bound_features(np.random.default_rng(0).normal(size=(10, 3)))
    y = np.array([0, 0, 1, 1, 1, 2, 3, 3, 3, 3])
    truth = sufficient_statistics(small_tree, x, y)
    clean = clean_prototypes(truth)
    np.testing.assert_allclose(clean.means[small_tree.leaf_nodes[1]], x[2:5].mean(axis=0))


# ---------------------------------------------------------------- radii (Eq. 4) and Algorithm 1
def _protos(means, counts, h, correction=None, radius=1.0):
    means = np.asarray(means, dtype=float)
    k = len(means)
    corr = np.zeros(k) if correction is None else np.asarray(correction, dtype=float)
    return PrototypeSet(means, np.ones(k), corr, np.asarray(counts, dtype=float), np.asarray(h, dtype=float),
                        1.0, 1.0, radius)


def _radii(E, supported=None):
    E = np.asarray(E, dtype=float)
    sup = np.ones(len(E), dtype=bool) if supported is None else np.asarray(supported)
    z = np.zeros(len(E))
    return Radii(1.0, z, z, z, E, sup)


def test_release_radii_formula():
    p = _protos([[0.0, 0.0], [0.5, 0.0]], counts=[10.0, 0.5], h=[0.2, 0.2], correction=[0.01, 0.0])
    alpha = 0.1
    r = release_radii(p, alpha)
    t = math.log(3 * 2 / alpha)
    s = math.sqrt(0.2) * (math.sqrt(2) + math.sqrt(2 * t))
    c = math.sqrt(2 * t * 0.2)
    assert r.t == pytest.approx(t)
    np.testing.assert_allclose(r.s, s)
    np.testing.assert_allclose(r.e, [min(2, (s + c) / 10), min(2, s + c)])
    np.testing.assert_allclose(r.E, 4 * r.e + [0.01, 0.0])
    np.testing.assert_array_equal(r.supported, [10 - c > 0, 0.5 - c > 0])


def test_candidate_margin():
    scores = np.array([[1.0, 0.5, 0.0]])
    m = candidate_margin(scores, np.array([0]), np.array([0.1, 0.1, 0.1]))
    assert m[0] == pytest.approx(1.0 - 0.1 - 0.6)
    assert candidate_margin(scores[:, :1], np.array([0]), np.array([0.1]))[0] == NO_COMPETITOR_MARGIN


GENUS_TREE = [["g1", "a"], ["g1", "b"], ["g2", "c"], ["g2", "d"]]


def _genus_setup(E_leaf, E_internal=0.01, supported=None):
    t = Tree.from_paths(GENUS_TREE)
    means = np.zeros((t.n_nodes, 2))
    pos = {("g1",): [0.9, 0.0], ("g2",): [-0.9, 0.0], ("g1", "a"): [0.95, 0.1], ("g1", "b"): [0.95, -0.1],
           ("g2", "c"): [-0.95, 0.1], ("g2", "d"): [-0.95, -0.1]}
    for i, p in enumerate(t.paths):
        if p in pos:
            means[i] = pos[p]
    E = np.where(t.depth == t.height, E_leaf, E_internal)
    return t, _protos(means, np.full(t.n_nodes, 100.0), np.full(t.n_nodes, 0.01)), _radii(E, supported)


def test_algorithm_emits_leaf_when_resolved():
    t, p, r = _genus_setup(E_leaf=0.001)
    out = predict(t, p, r, np.array([[0.95, 0.12]]))
    assert t.paths[out.emitted[0]] == ("g1", "a") and out.margin[0] > 0


def test_algorithm_backs_off_one_level():
    t, p, r = _genus_setup(E_leaf=0.5)  # leaves unresolved, genus resolved
    out = predict(t, p, r, np.array([[0.95, 0.12]]))
    assert t.paths[out.emitted[0]] == ("g1",)
    assert t.paths[out.forced_leaf[0]] == ("g1", "a")


def test_algorithm_root_fallback_and_support():
    t, p, r = _genus_setup(E_leaf=0.5, E_internal=5.0)
    assert predict(t, p, r, np.array([[0.95, 0.12]])).emitted[0] == 0
    sup = np.ones(t.n_nodes, dtype=bool)
    sup[[i for i, q in enumerate(t.paths) if q == ("g1",)][0]] = False
    t, p, r = _genus_setup(E_leaf=0.5, supported=sup)
    assert predict(t, p, r, np.array([[0.95, 0.12]])).emitted[0] == 0  # unsupported nodes cannot be emitted


def test_padding_alias_is_skipped(small_tree):
    t = small_tree
    means = np.zeros((t.n_nodes, 2))
    for i, path in enumerate(t.paths):
        if path and path[0] == "b":
            means[i] = [1.0, 0.0]
        elif path:
            means[i] = [-1.0, 0.0]
    E = np.where(t.depth == t.height, 10.0, 0.0)  # leaves unresolved, aliases would resolve
    out = predict(t, _protos(means, np.full(t.n_nodes, 50.0), np.full(t.n_nodes, 0.1)), _radii(E),
                  np.array([[1.0, 0.0]]))
    assert out.emitted[0] == 0  # the alias ('b',) is not emitted after its leaf failed


def test_ties_resolved_by_public_order_and_not_emitted():
    t = Tree.from_paths([["x"], ["y"]])
    means = np.zeros((t.n_nodes, 2))
    means[t.leaf_nodes] = [[1.0, 0.0], [1.0, 0.0]]
    out = predict(t, _protos(means, np.full(t.n_nodes, 10.0), np.full(t.n_nodes, 0.1)), _radii(np.zeros(t.n_nodes)),
                  np.array([[1.0, 0.0]]))
    assert out.forced_leaf[0] == t.leaf_nodes[0] and out.emitted[0] == 0


def test_blocking_lemma():
    """Finding B1: one saturated competitor blocks its whole frontier for every query."""
    t = Tree.from_paths(GENUS_TREE)
    rng = np.random.default_rng(0)
    means = bound_features(rng.normal(size=(t.n_nodes, 3))) * 0.9
    p = _protos(means, np.full(t.n_nodes, 1000.0), np.full(t.n_nodes, 1e-6))
    r = release_radii(p, 0.1)
    assert not blocking_nodes(p, r).any()
    rare = t.leaf_nodes[3]
    counts = p.counts.copy()
    counts[rare] = 1.0
    h = p.h.copy()
    h[rare] = 50.0
    p2 = _protos(means, counts, h)
    r2 = release_radii(p2, 0.1)
    assert blocking_nodes(p2, r2)[rare] and blocked_frontiers(t, p2, r2)[-1]
    out = predict(t, p2, r2, bound_features(rng.normal(size=(200, 3))))
    assert not np.isin(out.emitted, t.leaf_nodes).any()


def test_hpp_end_to_end_resolves_leaves_at_large_budget(well_separated):
    cache, truth = well_separated
    model = HierarchicalPrivatePrototypes(truth.tree, HPPConfig(epsilon=200.0)).fit(
        cache.x_train, cache.y_train, np.random.default_rng(0))
    out = model.predict(cache.x_test)
    leaves = np.isin(out.emitted, truth.tree.leaf_nodes)
    assert leaves.mean() > 0.5
    assert np.mean(out.emitted[leaves] == truth.tree.leaf_nodes[cache.y_test[leaves]]) > 0.95
    assert model.reconciled_ is not None and truth.tree.is_consistent(model.reconciled_.values)


def test_hpp_low_budget_backs_off(well_separated, synthetic):
    cache, truth = well_separated
    cert_model = HierarchicalPrivatePrototypes(truth.tree, HPPConfig(epsilon=0.5, backoff_mode="certified")).fit(
        cache.x_train, cache.y_train, np.random.default_rng(0))
    cert_out = cert_model.predict(cache.x_test)
    assert np.mean(np.isin(cert_out.emitted, truth.tree.leaf_nodes)) < np.mean(cert_out.forced_leaf == cert_out.forced_leaf)

    scache, struth = synthetic
    cal_model = HierarchicalPrivatePrototypes(struth.tree, HPPConfig(epsilon=0.5, backoff_mode="calibrated")).fit(
        scache.x_train, scache.y_train, np.random.default_rng(0))
    cal_out = cal_model.predict(scache.x_test)
    assert np.mean(np.isin(cal_out.emitted, struth.tree.leaf_nodes)) < 1.0


def test_calibrated_resolves_high_dim_long_tail_where_certified_blocks():
    """At d=512, R=1, eps=8 with a rare class (n < 20), certified blocks while calibrated emits leaves."""
    rng = np.random.default_rng(7)
    paths = [["g1", "a"], ["g1", "b"], ["g2", "c"], ["g2", "d"]]
    tree = Tree.from_paths(paths)
    dim = 512
    centers = bound_features(rng.normal(size=(4, dim)))
    counts = [120, 100, 90, 10]
    x_tr, y_tr, x_te, y_te = [], [], [], []
    for c, n_c in enumerate(counts):
        pts = bound_features(centers[c] + rng.normal(0.0, 0.01, size=(n_c, dim)))
        x_tr.append(pts)
        y_tr.append(np.full(n_c, c, dtype=int))
        pts_te = bound_features(centers[c] + rng.normal(0.0, 0.01, size=(20, dim)))
        x_te.append(pts_te)
        y_te.append(np.full(20, c, dtype=int))
    x_train, y_train = np.vstack(x_tr), np.concatenate(y_tr)
    x_test, y_test = np.vstack(x_te), np.concatenate(y_te)

    cert = HierarchicalPrivatePrototypes(tree, HPPConfig(epsilon=8.0, backoff_mode="certified")).fit(
        x_train, y_train, np.random.default_rng(11)
    )
    assert cert.prototypes_ is not None and cert.radii_ is not None
    assert blocked_frontiers(tree, cert.prototypes_, cert.radii_)[-1]
    cert_pred = cert.predict(x_test)
    assert np.mean(np.isin(cert_pred.emitted, tree.leaf_nodes)) == 0.0

    cal = HierarchicalPrivatePrototypes(tree, HPPConfig(epsilon=8.0, backoff_mode="calibrated")).from_release(
        cert.release_  # type: ignore[arg-type]
    )
    cal_pred = cal.predict(x_test)
    leaf_mask = np.isin(cal_pred.emitted, tree.leaf_nodes)
    assert leaf_mask.mean() > 0.0
    assert np.mean(cal_pred.emitted == tree.leaf_nodes[y_test]) > 0.0


def test_score_variances_and_z_threshold_properties():
    assert BACKOFF_MODES == ("certified", "calibrated", "certified_resolved")
    alphas = [0.01, 0.05, 0.10, 0.20, 0.40]
    taus = [z_threshold_for_alpha(a) for a in alphas]
    assert all(t1 > t2 for t1, t2 in zip(taus, taus[1:]))
    with pytest.raises(ValueError):
        z_threshold_for_alpha(1.0)

    rng = np.random.default_rng(9)
    dim = 16
    q = bound_features(rng.normal(size=(5, dim)))
    mu = bound_features(rng.normal(size=(4, dim)), radius=0.5)
    b = np.array([12.0, 20.0, 30.0, 15.0])
    h = np.array([0.4, 0.3, 0.2, 0.5])
    a_s = 1.0
    v = a_s * h / (b ** 2)
    p_corr = PrototypeSet(mu, b, dim * v, b, h, a_s, 1.0, 1.0)
    p_uncorr = PrototypeSet(mu, b, np.zeros(4), b, h, a_s, 1.0, 1.0)
    v_corr = score_variances(p_corr, q)
    v_uncorr = score_variances(p_uncorr, q)
    assert np.all(v_corr >= 0.0) and np.all(np.isfinite(v_corr))
    np.testing.assert_allclose(v_corr, v_uncorr)

    # Monte Carlo check at fixed denominator b
    draws = 4000
    z = rng.normal(0.0, 1.0, size=(draws, dim)) * math.sqrt(a_s * h[0])
    mu_hat = mu[0][None, :] + z / b[0]
    g = -np.sum((q[0][None, :] - mu_hat) ** 2, axis=1) + dim * v[0]
    exact = 4.0 * v[0] * np.sum((q[0] - mu[0]) ** 2) + 2.0 * dim * (v[0] ** 2)
    assert np.var(g, ddof=1) == pytest.approx(exact, rel=0.1)

    zm = z_score_margin(np.array([[1.0, 1.0, 0.0]]), np.array([[0.1, 0.1, 0.1]]), np.array([0]))
    assert zm[0] == pytest.approx(0.0)


def test_certified_resolved_ignores_unresolved_competitors():
    t = Tree.from_paths(GENUS_TREE)
    means = np.zeros((t.n_nodes, 2))
    pos = {("g1",): [0.9, 0.0], ("g2",): [-0.9, 0.0], ("g1", "a"): [0.95, 0.1], ("g1", "b"): [-0.9, 0.0],
           ("g2", "c"): [-0.95, 0.1], ("g2", "d"): [-0.95, -0.1]}
    for i, p in enumerate(t.paths):
        if p in pos:
            means[i] = pos[p]
    p = _protos(means, np.array([1000.0, 500.0, 500.0, 500.0, 1.0, 500.0, 500.0]), np.full(t.n_nodes, 0.01))
    E = np.array([0.05, 0.05, 0.05, 0.05, 10.0, 0.05, 0.05])  # leaf 4 ("g1", "b") is unresolved & saturated
    sup = np.array([True, True, True, True, False, True, True])
    r = _radii(E, supported=sup)
    q = np.array([[0.95, 0.1]])

    out_cert = predict(t, p, r, q, backoff_mode="certified")
    assert not np.isin(out_cert.emitted, t.leaf_nodes).any()  # blocked by leaf 4

    out_res = predict(t, p, r, q, backoff_mode="certified_resolved")
    assert out_res.emitted[0] == t.leaf_nodes[0]  # leaf ("g1", "a") succeeds once unresolved leaf 4 is excluded

    # An unsupported candidate itself must still never be emitted.
    q_unsup = np.array([[-0.9, 0.0]])
    p_unsup = _protos(
        [[0.0, 0.0], [0.9, 0.0], [-0.9, 0.0], [0.95, 0.1], [-0.9, 0.0], [-0.95, 0.3], [-0.95, -0.3]],
        np.array([1000.0, 500.0, 500.0, 500.0, 1.0, 500.0, 500.0]),
        np.full(t.n_nodes, 0.01),
    )
    out_unsup = predict(t, p_unsup, r, q_unsup, backoff_mode="certified_resolved")
    assert out_unsup.emitted[0] != t.leaf_nodes[1]


def test_hpp_ablation_switches(well_separated, rng):
    cache, truth = well_separated
    base = HierarchicalPrivatePrototypes(truth.tree, HPPConfig(epsilon=2.0)).fit(cache.x_train, cache.y_train, rng)
    rel = base.release_
    assert rel is not None
    nb = HierarchicalPrivatePrototypes(truth.tree, HPPConfig(epsilon=2.0, backoff=False)).from_release(rel)
    assert np.isin(nb.predict(cache.x_test).emitted, truth.tree.leaf_nodes).all()
    nc = HierarchicalPrivatePrototypes(truth.tree, HPPConfig(epsilon=2.0, correction=False)).from_release(rel)
    assert nc.prototypes_ is not None and np.all(nc.prototypes_.correction == 0)
    ns = HierarchicalPrivatePrototypes(truth.tree, HPPConfig(epsilon=2.0, consistency=False)).from_release(rel)
    assert ns.reconciled_ is not None and np.array_equal(ns.reconciled_.h, rel.raw_factor)
    with pytest.raises(RuntimeError):
        HierarchicalPrivatePrototypes(truth.tree).predict(cache.x_test)


# ---------------------------------------------------------------- allocation (Theorem 3)
def test_balanced_split_properties():
    shares = balanced_split([8, 4, 2, 1], [1, 1, 1, 1])
    assert shares.sum() == pytest.approx(1.0) and np.all(shares > 0)
    rho2 = balanced_split([8, 4, 2, 1], [1, 1, 1, 1], rho=2.0)
    np.testing.assert_allclose(rho2, 2 * shares)  # common scaling does not change the split
    with pytest.raises(ValueError):
        balanced_split([4, 4, 1], [1, 1, 1])


def test_public_split_matches_closed_form_on_balanced_tree():
    t = Tree.from_paths(balanced_paths((3, 2, 2)))
    sizes = balanced_group_sizes(t)
    assert sizes == [12.0, 4.0, 2.0, 1.0]
    closed = balanced_split(sizes, np.ones(4))
    numeric = public_split(t)
    assert tree_objective(t, numeric) == pytest.approx(tree_objective(t, closed), rel=1e-5)
    assert balanced_objective(sizes, np.ones(4), closed) == pytest.approx(tree_objective(t, closed), rel=1e-10)
    assert np.all(numeric >= 0.01 / 4 - 1e-12)


def test_allocation_variants(small_tree):
    v = allocation_variants(small_tree, np.full(4, 0.25))
    assert {"default", "uniform", "leaf_0.20", "leaf_0.80"} <= set(v)
    assert "balanced_formula" not in v  # unbalanced tree
    assert v["leaf_0.60"][-1] == pytest.approx(0.6) and v["leaf_0.60"].sum() == pytest.approx(1.0)
    bal = Tree.from_paths(balanced_paths((2, 2)))
    vb = allocation_variants(bal, np.full(3, 1 / 3))
    assert "balanced_formula" in vb and vb["balanced_formula"].sum() == pytest.approx(1.0)
