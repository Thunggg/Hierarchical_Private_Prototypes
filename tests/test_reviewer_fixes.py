"""Unit tests for ICML reviewer fixes (Tasks 1-4)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hierarchical_private_prototype.baselines.base import get_mechanism
from hierarchical_private_prototype.baselines.dp_sgd_probe import (
    DEFAULT_OPTIMIZER,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_STEPS,
    analytical_clipped_grad_numpy,
    analytical_clipped_grad_torch,
    dp_class_priors,
    dpsgd_epsilon,
    noise_multiplier,
    train_probe,
    train_probe_torch,
)
from hierarchical_private_prototype.data.tree import Tree
from hierarchical_private_prototype.experiments.alpha_pareto import (
    build_matched_operating_table,
    interpolate_curve_at,
    run_alpha_pareto,
)
from hierarchical_private_prototype.experiments.integrity import audit_outputs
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


def test_dpadamw_postprocessing_and_numpy_torch_equivalence(synthetic):
    cache, truth = synthetic
    assert DEFAULT_OPTIMIZER == "adamw"

    w_np = train_probe(
        cache.x_train, cache.y_train, truth.tree.n_leaves, sigma=0.5,
        rng=np.random.default_rng(42), sample_rate=0.25, steps=30, lr=0.05,
        optimizer="adamw", weight_decay=1e-4,
    )
    w_th = train_probe_torch(
        cache.x_train, cache.y_train, truth.tree.n_leaves, sigma=0.5,
        rng=np.random.default_rng(42), sample_rate=0.25, steps=30, lr=0.05,
        optimizer="adamw", weight_decay=1e-4, device="cpu",
    )
    assert w_np.shape == (cache.dim + 1, truth.tree.n_leaves)
    np.testing.assert_allclose(w_np, w_th, atol=1e-4, rtol=1e-4)

    ctx = make_ctx(cache, truth.tree, epsilon=4.0)
    ctx.options.update({"probe_optimizer": "adamw", "probe_lr": 0.05, "probe_steps": 25, "probe_sample_rate": 0.25})
    out = get_mechanism("dp_sgd").run(ctx)
    assert out.info["probe_optimizer"] == "adamw"
    assert out.info["probe_epsilon_accountant"] <= 4.0 + 1e-6


def test_parent_shrinkage_unbalanced_padded_tree_correlation_safe():
    # Unbalanced tree: class 0 is shallow (depth 1 -> padded with unary ~pad chain),
    # classes 1 and 2 branch at depth 2 under "b".
    class_paths = [["a"], ["b", "b1"], ["b", "b2"]]
    tree = Tree.from_paths(class_paths)
    assert tree.height == 2
    rng = np.random.default_rng(99)
    x = rng.normal(size=(40, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.array([0] * 2 + [1] * 19 + [2] * 19)

    stats = sufficient_statistics(tree, x, y)
    shares = public_split(tree)
    rho = rho_for_epsilon(1.0, 1e-6)
    rel = hierarchical_release(tree, stats, rho, shares, derived_rng(11, "unbal"))
    protos_base = build_prototypes(reconcile_release(tree, rel))

    # Nearest-branching ancestor mode (skip_unary=False)
    protos_shr = apply_parent_shrinkage(tree, protos_base, skip_unary=False)
    v_base = protos_base.a_s * protos_base.h / (protos_base.denominators ** 2)
    v_shr = protos_shr.a_s * protos_shr.h / (protos_shr.denominators ** 2)
    leaves = tree.leaf_nodes
    # Correlation-safe bound never increases leaf variance and never underestimates below ancestor floor
    assert np.all(v_shr[leaves] <= v_base[leaves] + 1e-12)
    for v in leaves:
        p = int(tree.parent[v])
        while p >= 0 and len(tree.children[p]) < 2:
            p = int(tree.parent[p])
        if p >= 0:
            assert v_shr[v] >= min(v_base[v], v_base[p]) - 1e-12

    # Strict skip_unary=True leaves the unary-padded class 0 leaf untouched
    protos_skip = apply_parent_shrinkage(tree, protos_base, skip_unary=True)
    leaf0 = int(tree.leaf_nodes[0])
    np.testing.assert_allclose(protos_skip.means[leaf0], protos_base.means[leaf0])
    np.testing.assert_allclose(protos_skip.h[leaf0], protos_base.h[leaf0])


def test_merge_dpsgd_runs_updates_provenance_and_passes_audit(tmp_path):
    import csv
    import json
    from scripts.merge_dpsgd_runs import merge_dpsgd_runs

    out_root = tmp_path / "outputs"
    base_dir = out_root / "real_rq1"
    patch_dir = out_root / "real_dpsgd_v3"
    merged_dir = out_root / "real_rq1_merged_v3"
    for d, meths, lr_val in (
        (base_dir, ["hpp", "dp_sgd"], 0.5),
        (patch_dir, ["dp_sgd", "dp_sgd_la"], 0.05),
    ):
        d.mkdir(parents=True)
        rows = []
        for m in meths:
            for s in (11, 29, 47):
                rows.append({
                    "suite": "main", "dataset": "cifar100", "encoder": "clip", "tree": "original",
                    "variant": "original", "epsilon": 1.0, "method": m, "alpha": 0.1, "subset": "all",
                    "seed": s, "leaf": 0.25 if lr_val == 0.05 else 0.05, "hier": 0.25, "distance": 2.5,
                })
        with (d / "main.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (d / "run_record.json").write_text(json.dumps({
            "result_type": "real_experiment",
            "code_version": {"source_sha256": "abc"},
            "config": {"probe_optimizer": "adamw" if lr_val == 0.05 else "sgd", "probe_lr": lr_val, "probe_steps": 800},
            "seeds": [11, 29, 47],
            "start_time": "2026-12-23T00:00:00Z",
            "end_time": "2026-12-23T00:05:00Z",
            "datasets": {"cifar100": {"path_name": "cifar100", "files": {"manifest.json": "deadbeef"}}},
        }))

    merge_dpsgd_runs(base_dir=base_dir, patch_dirs=[patch_dir], out_dir=merged_dir)
    rec = json.loads((merged_dir / "run_record.json").read_text(encoding="utf-8"))
    assert rec["config"]["probe_optimizer"] == "adamw"
    assert rec["config"]["probe_lr"] == 0.05
    assert len(rec["merged_from"]) == 2
    assert rec["privacy"]["probe"]["probe_lr"] == 0.05
    assert audit_outputs(out_root) == []


def test_node_geometry_lookup_matches_naive_reference():
    from hierarchical_private_prototype.data.tree import contains, tree_distance
    from hierarchical_private_prototype.metrics.metrics import node_geometry

    class_paths = (("a",), ("b", "b1"), ("b", "b2", "c1"), ("b", "b2", "c2"))
    tree = Tree.from_paths(class_paths)
    rng = np.random.default_rng(7)
    rep = rng.integers(0, tree.n_nodes, size=200)
    lbl = rng.integers(0, tree.n_leaves, size=200)
    c_fast, d_fast, dep_fast, leaf_fast = node_geometry(rep, lbl, tree.canonical, tree.original_paths)
    leaf_set = set(tree.original_paths)
    for i, (v, y) in enumerate(zip(rep, lbl)):
        p, q = tree.canonical[int(v)], tree.original_paths[int(y)]
        assert c_fast[i] == contains(p, q)
        assert d_fast[i] == tree_distance(p, q)
        assert dep_fast[i] == len(p)
        assert leaf_fast[i] == (p in leaf_set)
