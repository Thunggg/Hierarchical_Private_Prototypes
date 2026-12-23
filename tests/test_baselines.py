import numpy as np
import pytest

from hierarchical_private_prototype.baselines.base import MECHANISMS, MechanismContext, get_mechanism
from hierarchical_private_prototype.baselines.dp_sgd_probe import dpsgd_epsilon, noise_multiplier, train_probe
from hierarchical_private_prototype.baselines.external_wrappers import OpacusAccountantCheck, PRDCWrapper
from hierarchical_private_prototype.methods.allocation import public_split
from hierarchical_private_prototype.methods.privacy import noise_constants, rho_for_epsilon
from hierarchical_private_prototype.methods.release import flat_release, hierarchical_release, sufficient_statistics
from hierarchical_private_prototype.utils.seeding import derived_rng


def make_ctx(cache, tree, epsilon=8.0, seed=11):
    truth = sufficient_statistics(tree, cache.x_train, cache.y_train)
    rho = rho_for_epsilon(epsilon, 1e-6)
    shares = public_split(tree)
    return MechanismContext(tree=tree, cache=cache, truth=truth, epsilon=epsilon, delta=1e-6, rho=rho, shares=shares,
                            seed=seed, alpha=0.1, hier_release=hierarchical_release(tree, truth, rho, shares,
                                                                                    derived_rng(seed, "h")),
                            flat_release=flat_release(tree, truth, rho, derived_rng(seed, "f")),
                            options={"probe_steps": 3, "probe_sample_rate": 0.1})


@pytest.mark.parametrize("name", ["hpp", "flat_noisy", "flat_pdc", "flat_matched", "hier_uncorrected",
                                  "without_consistency", "without_correction", "without_backoff", "dp_sgd",
                                  "dummy_majority", "dummy_root"])
def test_every_mechanism_runs(name, synthetic):
    cache, truth = synthetic
    out = get_mechanism(name).run(make_ctx(cache, truth.tree))
    assert len(out.test.emitted) == len(cache.y_test) and len(out.cal.emitted) == len(cache.y_cal)
    assert np.all((out.test.emitted >= 0) & (out.test.emitted < truth.tree.n_nodes))


def test_flat_baselines_never_back_off(synthetic):
    cache, truth = synthetic
    ctx = make_ctx(cache, truth.tree)
    for name in ("flat_noisy", "flat_pdc", "dp_sgd", "without_backoff"):
        assert np.isin(get_mechanism(name).run(ctx).test.emitted, truth.tree.leaf_nodes).all()


def test_flat_pdc_matches_anchor_formula(synthetic):
    """Anchor #23734 Eqs. 5-7: lambda = max(n_hat floored, ||Y||/r), correction d sigma_S^2 / lambda^2."""
    from hierarchical_private_prototype.baselines.flat_pdc import _flat_stat
    from hierarchical_private_prototype.methods.pdc import build_prototypes

    cache, truth = synthetic
    ctx = make_ctx(cache, truth.tree, epsilon=1.0)
    p = build_prototypes(_flat_stat(ctx))
    leaves = truth.tree.leaf_nodes
    y = ctx.flat_release.sums[leaves]
    n_hat = np.maximum(1.0, ctx.flat_release.counts[leaves])
    lam = np.maximum(n_hat, np.linalg.norm(y, axis=1))
    a_s, _ = noise_constants(cache.dim)
    sigma_s2 = a_s / ctx.rho  # = R^2 / (2 rho_S) with rho_S = gamma rho
    np.testing.assert_allclose(p.means[leaves], y / lam[:, None])
    np.testing.assert_allclose(p.correction[leaves], cache.dim * sigma_s2 / lam**2)


def test_hier_uncorrected_shares_transcript_with_hpp(synthetic):
    cache, truth = synthetic
    ctx = make_ctx(cache, truth.tree)
    a = get_mechanism("hier_uncorrected").run(ctx)
    b = get_mechanism("without_correction").run(ctx)
    np.testing.assert_array_equal(a.test.emitted, b.test.emitted)
    assert a.info["backoff_mode"] == "calibrated"
    assert 0.0 <= a.info["unresolved_leaf_fraction"] <= 1.0
    assert "leaf_frontier_blocked" in a.info

    ctx_res = make_ctx(cache, truth.tree)
    ctx_res.options["backoff_mode"] = "certified_resolved"
    res = get_mechanism("hpp").run(ctx_res)
    assert res.info["backoff_mode"] == "certified_resolved"
    assert 0.0 <= res.info["unresolved_leaf_fraction"] <= 1.0


def test_dummies_are_flagged():
    for name, cls in MECHANISMS.items():
        assert cls.is_dummy == name.startswith("dummy_")
    with pytest.raises(KeyError):
        get_mechanism("nope")


def test_dpsgd_noise_multiplier_calibration():
    sigma = noise_multiplier(1.0, 1e-6, 0.01, 300)
    assert dpsgd_epsilon(sigma, 0.01, 300, 1e-6) <= 1.0 + 1e-6
    assert dpsgd_epsilon(sigma * 0.98, 0.01, 300, 1e-6) > 1.0  # tight to within the search tolerance
    assert noise_multiplier(8.0, 1e-6, 0.01, 300) < sigma


def test_dpsgd_probe_learns_without_noise(synthetic):
    cache, truth = synthetic
    w = train_probe(cache.x_train, cache.y_train, truth.tree.n_leaves, sigma=0.0, rng=np.random.default_rng(0),
                    sample_rate=0.5, steps=200, lr=0.5)
    acc = np.mean((cache.x_test @ w[:-1] + w[-1]).argmax(1) == cache.y_test)
    assert acc > 1.5 / truth.tree.n_leaves


def test_external_wrappers_are_explicit_stubs():
    with pytest.raises(NotImplementedError):
        PRDCWrapper().prototypes(np.zeros((2, 2)), np.ones(2), np.zeros((3, 2)), 1.0)
    try:
        import opacus  # noqa: F401
    except ImportError:
        with pytest.raises(NotImplementedError):
            OpacusAccountantCheck().noise_multiplier(1.0, 1e-6, 0.01, 300)
