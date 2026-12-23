"""Unit tests for ICML reviewer fixes (Tasks 1-4)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hierarchical_private_prototype.baselines.base import get_mechanism
from hierarchical_private_prototype.baselines.dp_sgd_probe import (
    DEFAULT_SAMPLE_RATE,
    DEFAULT_STEPS,
    analytical_clipped_grad_numpy,
    analytical_clipped_grad_torch,
    dp_class_priors,
    dpsgd_epsilon,
    noise_multiplier,
)
from hierarchical_private_prototype.experiments.alpha_pareto import (
    build_matched_operating_table,
    interpolate_curve_at,
    run_alpha_pareto,
)
from hierarchical_private_prototype.methods.allocation import public_split
from hierarchical_private_prototype.methods.backoff import predict, predict_calibrated_sweep, release_radii
from hierarchical_private_prototype.methods.consistency import reconcile_release
from hierarchical_private_prototype.methods.hpp import HPPConfig, HierarchicalPrivatePrototypes
from hierarchical_private_prototype.methods.pdc import apply_parent_shrinkage, build_prototypes
from hierarchical_private_prototype.methods.privacy import accountant_epsilon, rho_for_epsilon
from hierarchical_private_prototype.methods.release import hierarchical_release, sufficient_statistics
from hierarchical_private_prototype.utils.seeding import derived_rng
from tests.test_baselines import make_ctx


def test_analytical_per_sample_clipping_matches_autograd():
    rng = np.random.default_rng(123)
    batch_size, dim, n_classes = 32, 24, 15
    x_np = rng.normal(size=(batch_size, dim))
    x_np = x_np / np.maximum(np.linalg.norm(x_np, axis=1, keepdims=True), 1e-12)
    y_np = rng.integers(0, n_classes, size=batch_size)
    w_np = rng.normal(scale=0.3, size=(n_classes, dim))
    b_np = rng.normal(scale=0.1, size=(n_classes,))
    prior_np = rng.normal(scale=0.2, size=(n_classes,))
    clip = 0.75

    # Naive exact per-sample autograd clipping reference
    x_t = torch.tensor(x_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.long)
    w_ref = torch.tensor(w_np, dtype=torch.float64)
    b_ref = torch.tensor(b_np, dtype=torch.float64)
    prior_t = torch.tensor(prior_np, dtype=torch.float64)

    gw_ref = torch.zeros_like(w_ref)
    gb_ref = torch.zeros_like(b_ref)
    for i in range(batch_size):
        w_i = w_ref.clone().detach().requires_grad_(True)
        b_i = b_ref.clone().detach().requires_grad_(True)
        logits_i = x_t[i : i + 1] @ w_i.T + b_i[None, :] + prior_t[None, :]
        loss_i = F.cross_entropy(logits_i, y_t[i : i + 1])
        loss_i.backward()
        assert w_i.grad is not None and b_i.grad is not None
        norm_i = torch.sqrt(w_i.grad.pow(2).sum() + b_i.grad.pow(2).sum())
        scale_i = min(1.0, clip / (float(norm_i) + 1e-12))
        gw_ref += w_i.grad * scale_i
        gb_ref += b_i.grad * scale_i

    gw_torch, gb_torch = analytical_clipped_grad_torch(
        x_t, y_t, w_ref, b_ref, clip, logit_prior_shift=prior_t
    )
    gw_np, gb_np = analytical_clipped_grad_numpy(
        x_np, y_np, w_np, b_np, clip, logit_prior_shift=prior_np
    )

    rel_w_torch = float(torch.linalg.vector_norm(gw_torch - gw_ref) / (torch.linalg.vector_norm(gw_ref) + 1e-12))
    rel_b_torch = float(torch.linalg.vector_norm(gb_torch - gb_ref) / (torch.linalg.vector_norm(gb_ref) + 1e-12))
    rel_w_np = float(np.linalg.norm(gw_np - gw_ref.numpy()) / (np.linalg.norm(gw_ref.numpy()) + 1e-12))
    rel_b_np = float(np.linalg.norm(gb_np - gb_ref.numpy()) / (np.linalg.vector_norm(gb_ref) if hasattr(np.linalg, "vector_norm") else np.linalg.norm(gb_ref.numpy()) + 1e-12))

    assert rel_w_torch < 1e-5
    assert rel_b_torch < 1e-5
    assert rel_w_np < 1e-5
    assert rel_b_np < 1e-5


def test_dpsgd_schedule_accounting_and_la_priors_valid(synthetic):
    sigma = noise_multiplier(1.0, 1e-6, DEFAULT_SAMPLE_RATE, DEFAULT_STEPS)
    eps_check = dpsgd_epsilon(sigma, DEFAULT_SAMPLE_RATE, DEFAULT_STEPS, 1e-6)
    assert eps_check <= 1.0 + 1e-6

    # Prior smoothing never produces NaN/inf even with zeros and high noise
    y_sparse = np.array([0] * 100 + [1] * 2)
    extra_rho = 0.05 * rho_for_epsilon(0.5, 1e-6)
    priors, log_priors = dp_class_priors(y_sparse, n_classes=16, extra_rho=extra_rho, rng=np.random.default_rng(7))
    assert np.all(np.isfinite(priors)) and np.all(priors > 0.0)
    assert np.isclose(priors.sum(), 1.0)
    assert np.all(np.isfinite(log_priors))

    cache, truth = synthetic
    for la_mode in ("posthoc", "train"):
        ctx = make_ctx(cache, truth.tree, epsilon=4.0)
        ctx.options["probe_la_mode"] = la_mode
        ctx.options["probe_steps"] = 20
        ctx.options["probe_sample_rate"] = 0.2
        out = get_mechanism("dp_sgd_la").run(ctx)
        assert out.info["probe_epsilon_accountant"] <= 4.0 + 1e-6
        assert out.info["probe_la_mode"] == la_mode
        assert np.isin(out.test.emitted, truth.tree.leaf_nodes).all()


def test_predict_calibrated_sweep_exact_equivalence(synthetic):
    cache, truth = synthetic
    tree = truth.tree
    stats = sufficient_statistics(tree, cache.x_train, cache.y_train)
    shares = public_split(tree)
    rho = rho_for_epsilon(2.0, 1e-6)
    rel = hierarchical_release(tree, stats, rho, shares, derived_rng(11, "h"))
    protos = build_prototypes(reconcile_release(tree, rel))
    alphas = [0.005, 0.01, 0.05, 0.10, 0.25, 0.50]

    swept = predict_calibrated_sweep(tree, protos, cache.x_test, alphas)
    for alpha in alphas:
        radii = release_radii(protos, alpha)
        ref = predict(tree, protos, radii, cache.x_test, backoff=True, backoff_mode="calibrated", alpha=alpha)
        np.testing.assert_array_equal(swept[alpha].emitted, ref.emitted)
        np.testing.assert_array_equal(swept[alpha].forced_leaf, ref.forced_leaf)
        np.testing.assert_allclose(swept[alpha].margin, ref.margin, atol=1e-12)
        np.testing.assert_allclose(swept[alpha].leaf_slack, ref.leaf_slack, atol=1e-12)


def test_parent_shrinkage_is_pure_postprocessing(synthetic):
    cache, truth = synthetic
    tree = truth.tree
    shares = public_split(tree)
    cfg_base = HPPConfig(epsilon=1.0, delta=1e-6, parent_shrinkage=False)
    cfg_shr = HPPConfig(epsilon=1.0, delta=1e-6, parent_shrinkage=True)

    m_base = HierarchicalPrivatePrototypes(tree, cfg_base).fit(cache.x_train, cache.y_train, derived_rng(11, "s"))
    m_shr = HierarchicalPrivatePrototypes(tree, cfg_shr).fit(cache.x_train, cache.y_train, derived_rng(11, "s"))

    assert m_base.release_ is not None and m_shr.release_ is not None
    assert m_base.prototypes_ is not None and m_shr.prototypes_ is not None
    # Identical transcript => zero extra privacy budget consumed
    np.testing.assert_array_equal(m_base.release_.values, m_shr.release_.values)
    eps_spent = accountant_epsilon(m_shr.config.rho * shares, cache.dim, m_shr.config.delta)
    assert eps_spent <= 1.0 + 1e-6

    # Re-applying shrinkage directly from the DP PrototypeSet matches identically without touching private data
    shr_direct = apply_parent_shrinkage(tree, m_base.prototypes_)
    np.testing.assert_allclose(shr_direct.means, m_shr.prototypes_.means)
    np.testing.assert_allclose(shr_direct.correction, m_shr.prototypes_.correction)
    # Shrunk prototypes remain bounded within R
    assert np.all(np.linalg.norm(shr_direct.means, axis=1) <= m_shr.config.radius + 1e-9)
    # Internal nodes are untouched
    internal = np.setdiff1d(np.arange(tree.n_nodes), tree.leaf_nodes)
    np.testing.assert_allclose(shr_direct.means[internal], m_base.prototypes_.means[internal])


def test_matched_operating_point_interpolation():
    agg = [
        {"encoder": "clip", "dataset": "inat2018", "epsilon": 1.0, "method": "flat_matched", "alpha": 0.10,
         "depth_mean": 2.9, "root_mean": 0.18, "hier_mean": 0.78, "distance_mean": 5.4, "distance_few_mean": 5.8,
         "leaf_mean": 0.03, "few_mean": 0.0},
        {"encoder": "clip", "dataset": "inat2018", "epsilon": 1.0, "method": "hpp", "alpha": 0.05,
         "depth_mean": 2.7, "root_mean": 0.22, "hier_mean": 0.82, "distance_mean": 5.3, "distance_few_mean": 5.7,
         "leaf_mean": 0.02, "few_mean": 0.0},
        {"encoder": "clip", "dataset": "inat2018", "epsilon": 1.0, "method": "hpp", "alpha": 0.10,
         "depth_mean": 3.1, "root_mean": 0.14, "hier_mean": 0.75, "distance_mean": 5.4, "distance_few_mean": 5.8,
         "leaf_mean": 0.03, "few_mean": 0.0},
    ]
    res = interpolate_curve_at([r for r in agg if r["method"] == "hpp"], "depth_mean", 2.9)
    assert res["status"] == "interpolated"
    assert pytest.approx(res["hier"], rel=1e-6) == 0.785
    table = build_matched_operating_table(agg, reference_alpha=0.10)
    assert len(table) >= 2
    row_depth = next(r for r in table if r["ref_method"] == "flat_matched" and r["matched_on"] == "depth")
    assert row_depth["match_status"] == "interpolated"
    assert pytest.approx(row_depth["delta_hier"], abs=1e-6) == 0.005


def test_run_alpha_pareto_end_to_end_on_cached_synthetic(tmp_path, synthetic):
    cache, _ = synthetic
    features_root = tmp_path / "features"
    cache.save(features_root / "clip" / "synthetic_ds")
    out_dir = tmp_path / "alpha_pareto"
    summary = run_alpha_pareto(
        features_root=features_root,
        out_dir=out_dir,
        datasets=("synthetic_ds",),
        encoders=("clip",),
        alphas=(0.01, 0.10, 0.30),
        epsilons=(1.0,),
        seeds=(11, 29),
        include_parent_shrinkage=True,
        plot_epsilon=1.0,
    )
    assert summary["n_rows"] == 18  # 3 methods x 3 alphas x 2 seeds
    assert (out_dir / "alpha_sweep.csv").is_file()
    assert (out_dir / "alpha_sweep_aggregate.csv").is_file()
    assert (out_dir / "matched_operating_points.csv").is_file()
    assert (out_dir / "run_record.json").is_file()
    assert (out_dir / "plots" / f"pareto_{cache.encoder}_synthetic_ds_eps1.png").is_file()
    assert (out_dir / "plots" / f"pareto_{cache.encoder}_synthetic_ds_eps1.pdf").is_file()
