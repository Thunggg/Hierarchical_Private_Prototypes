"""Suite runner: one CSV row per (dataset, tree variant, allocation, epsilon, seed,
mechanism, alpha, query subset).

Suites (draft Section 5 and Appendix B):

* ``main`` (RQ1, Tables 1, 3-6, Fig. 5 left): HPP and the four baselines
  plus the matched-back-off flat control, gap diagnostics (Section 5.5).
* ``allocation`` (RQ2, Fig. 5 middle): HPP under the allocation variants with
  analytical and empirical scaled statistic MSE.
* ``calibration`` (RQ3, Fig. 5 right): alpha sweep, the three single-component
  ablations on the shared transcript, tree stress conditions and the
  adaptive-query stress with its random control.

Each (suite, dataset, stress mode) part is written atomically to
``<run_dir>/parts/`` so an interrupted EC2 campaign resumes where it stopped.
Ported from the drafting scaffold ``paper/code/run.py``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..attacks.adaptive_query import adaptive_selection, random_control
from ..baselines.base import MechanismContext, get_mechanism
from ..data.schemas import FeatureCache, ReconciledRelease
from ..data.tree import Tree
from ..data.tree_stress import stress_paths, strip_padding_control
from ..methods.allocation import allocation_variants, public_split
from ..methods.backoff import release_radii
from ..methods.features import bound_features
from ..methods.pdc import build_prototypes, clean_prototypes
from ..methods.privacy import noise_constants, rho_for_epsilon
from ..methods.release import flat_release, hierarchical_release, sufficient_statistics
from ..metrics.metrics import mean_or_none, summarize
from ..threat_model import ThreatModel
from ..utils.io import read_csv, write_csv
from ..utils.logging import get_logger
from ..utils.seeding import derived_rng

log = get_logger("experiments.runner")

MAIN_METHODS = ("hpp", "flat_noisy", "flat_pdc", "flat_matched", "hier_uncorrected", "dp_sgd")
CAL_ABLATIONS = ("without_consistency", "without_correction", "without_backoff")


@dataclass
class Geometry:
    tree: Tree
    node_paths: tuple[tuple[str, ...], ...]
    class_paths: tuple[tuple[str, ...], ...]


def build_geometry(class_paths: list[list[str]], mode: str) -> Geometry:
    """Tree for a stress mode; metrics use the original tree for padding_control."""
    paths = stress_paths(class_paths, mode)
    tree = Tree.from_paths(paths)
    if mode == "padding_control":
        nodes = tuple(strip_padding_control(p) for p in tree.canonical)
        return Geometry(tree, nodes, tuple(tuple(p) for p in class_paths))
    return Geometry(tree, tree.canonical, tree.original_paths)


def risk_details(estimates: np.ndarray, truth: np.ndarray, h: np.ndarray, tree: Tree, rho: float,
                 radius: float, alpha: float) -> dict[str, Any]:
    """Analytical and empirical statistic MSE (RQ2) in units scaled by rho."""
    dim = truth.shape[1] - 1
    a_s, a_n = noise_constants(dim, radius)
    diff = estimates - truth
    emp_sum = np.mean(diff[:, :-1] ** 2, axis=1) / a_s
    emp_count = diff[:, -1] ** 2 / a_n
    counts = truth[:, -1]
    clean_means = truth[:, :-1] / np.maximum(1.0, counts)[:, None]
    stat = ReconciledRelease(estimates, h, rho, None, True)
    means = build_prototypes(stat, radius).means
    pos = tree.leaf_nodes[counts[tree.leaf_nodes] > 0]
    return {"scaled_mse": float(rho * h.mean()),
            "empirical_scaled_mse": float(rho * np.mean((emp_sum + emp_count) / 2.0)),
            "stat_mse_leaf": float(emp_sum[tree.leaf_nodes].mean()),
            "mean_mse_leaf": mean_or_none(np.sum((means[pos] - clean_means[pos]) ** 2, axis=1))}


def gap_diagnostics(geo: Geometry, cache: FeatureCache, truth: np.ndarray, flat_ctx: MechanismContext,
                    dataset: str, epsilon: float, seed: int, radius: float) -> list[dict[str, Any]]:
    """Section 5.5 'Measuring the gap': flat-model errors by shot group versus clean prototypes.

    Uses benchmark truth inside the evaluation harness only.
    """
    tree = geo.tree
    clean = clean_prototypes(truth, radius)
    assert flat_ctx.flat_release is not None
    rel = flat_ctx.flat_release
    flat = build_prototypes(ReconciledRelease(rel.values, rel.raw_factor, rel.rho, None, True), radius,
                            corrected=False, projected=False)
    counts = truth[tree.leaf_nodes, -1]
    rows = []
    for start in range(0, len(cache.y_test), 256):
        q = bound_features(cache.x_test[start:start + 256], radius)
        labels = np.asarray(cache.y_test[start:start + len(q)])
        true_nodes = tree.leaf_nodes[labels]
        idx = np.arange(len(labels))
        cs, fs = clean.scores(q), flat.scores(q)
        clean_leaf = tree.leaf_nodes[cs[:, tree.leaf_nodes].argmax(axis=1)]
        flat_leaf = tree.leaf_nodes[fs[:, tree.leaf_nodes].argmax(axis=1)]
        cursor = true_nodes.copy()
        deepest = np.zeros(len(labels))
        for frontier in reversed(tree.frontier[1:-1]):
            cursor = tree.parent[cursor]
            best = frontier[cs[:, frontier].argmax(axis=1)]
            hit = (deepest == 0) & (cursor == best)
            deepest[hit] = [len(geo.node_paths[p]) for p in cursor[hit]]
        displacement = np.linalg.norm(flat.means[true_nodes] - clean.means[true_nodes], axis=1)
        shift = fs[idx, true_nodes] - cs[idx, true_nodes]
        rows.append(np.column_stack([counts[labels], clean_leaf == true_nodes, flat_leaf == true_nodes,
                                     deepest, shift, displacement]))
    value = np.vstack(rows)
    out = []
    for group, mask in (("many", value[:, 0] > 100), ("medium", (value[:, 0] >= 20) & (value[:, 0] <= 100)),
                        ("few", value[:, 0] < 20)):
        part = value[mask]
        missed = part[part[:, 2] == 0]
        out.append({"dataset": dataset, "epsilon": epsilon, "seed": seed, "shot_group": group,
                    "queries": int(len(part)), "clean_leaf_accuracy": mean_or_none(part[:, 1]),
                    "flat_leaf_accuracy": mean_or_none(part[:, 2]),
                    "flat_true_score_shift_sd": float(np.std(part[:, 4])) if len(part) else None,
                    "flat_prototype_displacement": mean_or_none(part[:, 5]),
                    "clean_correct_ancestor_depth_on_flat_miss": mean_or_none(missed[:, 3]),
                    "useful_ancestor_rate_on_flat_miss": mean_or_none(missed[:, 3] > 0)})
    return out


def _context(geo: Geometry, cache: FeatureCache, truth: np.ndarray, epsilon: float, cfg: dict[str, Any],
             shares: np.ndarray, seed: int, alpha: float) -> MechanismContext:
    delta = float(cfg["delta"])
    radius = float(cfg.get("radius", 1.0))
    rho = rho_for_epsilon(epsilon, delta)
    hier = hierarchical_release(geo.tree, truth, rho, shares, derived_rng(seed, "hier_release"), radius)
    flat = flat_release(geo.tree, truth, rho, derived_rng(seed, "flat_release"), radius)
    nominal = cfg.get("probe_nominal_sizes", {}).get(cache.dataset) or cache.metadata.get("counts", {}).get("train")
    options: dict[str, Any] = {
        k: cfg[k]
        for k in (
            "backoff_mode",
            "z_threshold",
            "require_positive_count",
            "parent_shrinkage",
            "probe_optimizer",
            "probe_sample_rate",
            "probe_steps",
            "probe_lr",
            "probe_clip",
            "probe_momentum",
            "probe_beta1",
            "probe_beta2",
            "probe_adam_eps",
            "probe_weight_decay",
            "probe_lr_schedule",
            "probe_device",
            "probe_logit_adjust_tau",
            "probe_la_mode",
            "probe_prior_rho_share",
        )
        if k in cfg
    }
    options["probe_nominal_size"] = int(nominal) if nominal else None
    return MechanismContext(tree=geo.tree, cache=cache, truth=truth, epsilon=epsilon, delta=delta, rho=rho,
                            shares=shares, seed=seed, alpha=alpha, radius=radius, hier_release=hier,
                            flat_release=flat, options=options)


def _evaluate(method: str, ctx: MechanismContext, geo: Geometry, cache: FeatureCache, base: dict[str, Any],
              rows: list[dict[str, Any]], cfg: dict[str, Any], threat: ThreatModel, alpha: float,
              adaptive: bool = False) -> None:
    mech = get_mechanism(method)
    ctx.alpha = alpha
    start = time.perf_counter()
    out = mech.run(ctx)
    seconds = time.perf_counter() - start
    counts = ctx.truth[geo.tree.leaf_nodes, -1]
    common = dict(cal=out.cal, test=out.test, y_cal=np.asarray(cache.y_cal), y_test=np.asarray(cache.y_test),
                  node_paths=geo.node_paths, class_paths=geo.class_paths, leaf_nodes=geo.tree.leaf_nodes,
                  train_counts=counts)
    row = base | {"method": method, "alpha": alpha, "fit_predict_seconds": seconds} | out.info
    if method == "without_consistency" and out.statistic is not None:
        row |= risk_details(out.statistic.values, ctx.truth, out.statistic.h, geo.tree, ctx.rho, ctx.radius, alpha)
    if method.startswith("flat") and ctx.flat_release is not None:
        row |= {"leaf_share": 1.0, "split": "[leaf only]"}
        row |= risk_details(ctx.flat_release.values, ctx.truth, ctx.flat_release.raw_factor, geo.tree, ctx.rho,
                            ctx.radius, alpha)
    if method.startswith("dp_sgd"):
        row |= {"leaf_share": None, "split": "[probe]"}
    rows.append(row | {"subset": "all"} | summarize(**common))
    if adaptive:
        chosen = adaptive_selection(out.test, threat)
        control = random_control(len(cache.y_test), len(chosen), ctx.seed)
        rows.append(row | {"subset": "adaptive"} | summarize(**common, subset=chosen))
        rows.append(row | {"subset": "random"} | summarize(**common, subset=control))


def run_part(cache: FeatureCache, dataset: str, mode: str, cfg: dict[str, Any],
             threat: ThreatModel) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    suite = cfg["suite"]
    radius = float(cfg.get("radius", 1.0))
    alpha0 = float(cfg.get("alpha", 0.10))
    geo = build_geometry(cache.class_paths, mode)
    t0 = time.perf_counter()
    truth = sufficient_statistics(geo.tree, np.asarray(cache.x_train), np.asarray(cache.y_train), radius)
    stats_seconds = time.perf_counter() - t0
    default = (np.asarray(cfg["shares"], dtype=float) if cfg.get("shares")
               else public_split(geo.tree, floor_fraction=float(cfg.get("floor_fraction", 0.01))))
    variants = (allocation_variants(geo.tree, default, cfg.get("leaf_shares", (0.2, 0.4, 0.6, 0.8)))
                if suite == "allocation" else {mode: default})
    methods = cfg.get("methods") or (MAIN_METHODS if suite == "main" else ("hpp",))
    rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    for variant, shares in variants.items():
        for epsilon in cfg["epsilons"]:
            for seed in cfg["seeds"]:
                ctx = _context(geo, cache, truth, float(epsilon), cfg, shares, int(seed), alpha0)
                assert ctx.hier_release is not None
                from ..methods.consistency import reconcile_release

                coherent = reconcile_release(geo.tree, ctx.hier_release)
                base = {"suite": suite, "dataset": dataset, "encoder": cache.encoder, "tree": mode,
                        "variant": variant, "backoff_mode": str(cfg.get("backoff_mode", "calibrated")),
                        "epsilon": float(epsilon), "delta": ctx.delta, "rho": ctx.rho,
                        "seed": int(seed), "leaf_share": float(shares[-1]), "split": json.dumps(list(map(float, shares))),
                        "levels": len(geo.tree.frontier), "nodes": geo.tree.n_nodes, "stats_seconds": stats_seconds}
                base |= risk_details(coherent.values, truth, coherent.h, geo.tree, ctx.rho, radius, alpha0)
                if suite == "main":
                    for method in methods:
                        if method.startswith("dp_sgd") and cfg.get("skip_probe", False):
                            continue
                        _evaluate(method, ctx, geo, cache, base, rows, cfg, threat, alpha0)
                    if cfg.get("gap_diagnostics", True):
                        gaps.extend(gap_diagnostics(geo, cache, truth, ctx, dataset, float(epsilon), int(seed), radius))
                elif suite == "allocation":
                    _evaluate("hpp", ctx, geo, cache, base, rows, cfg, threat, alpha0)
                elif suite == "calibration":
                    for alpha in cfg.get("alphas", [alpha0]):
                        adaptive = mode == "original" and float(alpha) == alpha0
                        _evaluate("hpp", ctx, geo, cache, base, rows, cfg, threat, float(alpha), adaptive)
                    for method in cfg.get("ablations", CAL_ABLATIONS):
                        _evaluate(method, ctx, geo, cache, base, rows, cfg, threat, alpha0)
                else:
                    raise ValueError(f"unknown suite {suite!r}")
    log.info("%s/%s/%s: %d rows", suite, dataset, mode, len(rows))
    return rows, gaps


def _strip_timing(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if not k.endswith("_seconds")} for r in rows]


def run_suite(caches: dict[str, FeatureCache], cfg: dict[str, Any], run_dir: Path,
              header_comment: str | None = None) -> list[Path]:
    """Run every (dataset, stress mode) part with resume support; return written files.

    With ``record_timing: false`` (synthetic configs) wall-clock columns are
    dropped so reruns are bit-for-bit identical; real runs keep them for the
    cost accounting of Appendix B.
    """
    threat = ThreatModel.from_config(cfg.get("threat_model"))
    parts = run_dir / "parts"
    suite = cfg["suite"]
    modes = cfg.get("tree_stress", ["original"]) if suite == "calibration" else ["original"]
    all_rows: list[dict[str, Any]] = []
    all_gaps: list[dict[str, Any]] = []
    for dataset, cache in caches.items():
        for mode in modes:
            part = parts / f"{suite}__{dataset}__{mode}.csv"
            gap_part = parts / f"gap__{dataset}__{mode}.csv"
            if part.is_file() and cfg.get("resume", True):
                log.info("resume: reusing %s", part.name)
                all_rows.extend(read_csv(part))
                all_gaps.extend(read_csv(gap_part))
                continue
            rows, gaps = run_part(cache, dataset, mode, cfg, threat)
            if not cfg.get("record_timing", True):
                rows = _strip_timing(rows)
            write_csv(part, rows, header_comment)
            if gaps:
                write_csv(gap_part, gaps, header_comment)
            all_rows.extend(rows)
            all_gaps.extend(gaps)
    written = []
    out = run_dir / f"{suite}.csv"
    write_csv(out, all_rows, header_comment)
    written.append(out)
    if all_gaps:
        gp = run_dir / "gap_diagnostics.csv"
        write_csv(gp, all_gaps, header_comment)
        written.append(gp)
    return written


def verify_clean_score_event(tree: Tree, truth: np.ndarray, protos_noisy: Any, protos_clean: Any,
                             radii: Any, queries: np.ndarray) -> bool:
    """True if |g_v - g_clean_v| <= E_v at every positive-support node for all queries."""
    noisy = protos_noisy.scores(queries)
    clean = protos_clean.scores(queries)
    pos = truth[:, -1] > 0
    return bool(np.all(np.abs(noisy - clean)[:, pos] <= radii.E[pos] + 1e-9))


__all__ = ["run_suite", "run_part", "build_geometry", "risk_details", "gap_diagnostics",
           "verify_clean_score_event", "release_radii"]
