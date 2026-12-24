"""Dense alpha-sweep Pareto evaluation and matched-operating-point comparison (Task 1).

Sweeps ``alpha`` on cached features (CPU-fast via ``predict_calibrated_sweep``)
for ``hpp`` vs. ``flat_matched`` (PDC + climb) and optional post-processing
``hpp_shrink`` (``--parent-shrinkage``), outputting:

* ``alpha_sweep.csv`` & ``alpha_sweep_aggregate.csv``
* ``matched_operating_points.csv`` (interpolated at equal ``depth`` and equal ``root``)
* Pareto plots (``depth`` vs ``hier``, ``root`` vs ``hier``, ``root`` vs ``distance`` / ``distance_few``)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..data.adapters import FeatureCacheAdapter
from ..data.schemas import FeatureCache, ReconciledRelease
from ..data.tree import Tree
from ..methods.allocation import public_split
from ..methods.backoff import predict_calibrated_sweep
from ..methods.consistency import reconcile_release
from ..methods.pdc import apply_parent_shrinkage, build_prototypes
from ..methods.privacy import rho_for_epsilon
from ..methods.release import flat_release, hierarchical_release, sufficient_statistics
from ..metrics.metrics import summarize
from ..metrics.statistics import mean_sd
from ..utils.io import write_csv, write_json
from ..utils.logging import configure, get_logger
from ..utils.provenance import code_version, dataset_identity, now
from ..utils.seeding import derived_rng

log = get_logger("experiments.alpha_pareto")

DEFAULT_ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
DEFAULT_EPSILONS = (0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_SEEDS = (11, 29, 47)
DEFAULT_DATASETS = ("inat2018", "imagenet_lt")
DEFAULT_ENCODERS = ("clip", "dinov2")

AGG_METRICS = (
    "leaf",
    "forced_leaf",
    "hier",
    "distance",
    "coverage",
    "depth",
    "root",
    "conditional_leaf",
    "ece",
    "ece_nonroot",
    "many",
    "medium",
    "few",
    "forced_many",
    "forced_medium",
    "forced_few",
    "distance_few",
    "root_few",
    "depth_few",
)

PARETO_METRICS = ("hier", "distance", "distance_few", "leaf", "few", "forced_leaf", "forced_few", "depth", "root")


def evaluate_cache_alpha_sweep(
    cache: FeatureCache,
    dataset: str,
    *,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    delta: float = 1e-6,
    radius: float = 1.0,
    floor_fraction: float = 0.01,
    include_parent_shrinkage: bool = False,
) -> list[dict[str, Any]]:
    """Run dense alpha-sweep on one cached dataset without modifying existing run logs."""
    tree = Tree.from_paths(cache.class_paths)
    x_train = np.asarray(cache.x_train)
    y_train = np.asarray(cache.y_train)
    y_cal = np.asarray(cache.y_cal)
    y_test = np.asarray(cache.y_test)
    truth = sufficient_statistics(tree, x_train, y_train, radius)
    shares = public_split(tree, floor_fraction=floor_fraction)
    counts = truth[tree.leaf_nodes, -1]
    rows: list[dict[str, Any]] = []

    for epsilon in epsilons:
        rho = rho_for_epsilon(float(epsilon), delta)
        for seed in seeds:
            hier = hierarchical_release(tree, truth, rho, shares, derived_rng(int(seed), "hier_release"), radius)
            flat = flat_release(tree, truth, rho, derived_rng(int(seed), "flat_release"), radius)
            coherent = reconcile_release(tree, hier)
            flat_stat = ReconciledRelease(flat.values, flat.raw_factor, flat.rho, None, True)

            method_protos: list[tuple[str, Any]] = [
                ("hpp", build_prototypes(coherent, radius, corrected=True, projected=True)),
                ("flat_matched", build_prototypes(flat_stat, radius, corrected=True, projected=True)),
            ]
            if include_parent_shrinkage:
                hpp_base = method_protos[0][1]
                method_protos.append(("hpp_shrink", apply_parent_shrinkage(tree, hpp_base)))

            for method_name, protos in method_protos:
                cal_preds = predict_calibrated_sweep(tree, protos, cache.x_cal, alphas)
                test_preds = predict_calibrated_sweep(tree, protos, cache.x_test, alphas)
                for alpha in alphas:
                    a_f = float(alpha)
                    summary = summarize(
                        cal=cal_preds[a_f],
                        test=test_preds[a_f],
                        y_cal=y_cal,
                        y_test=y_test,
                        node_paths=tree.canonical,
                        class_paths=tree.original_paths,
                        leaf_nodes=tree.leaf_nodes,
                        train_counts=counts,
                    )
                    rows.append(
                        {
                            "encoder": cache.encoder,
                            "dataset": dataset,
                            "epsilon": float(epsilon),
                            "seed": int(seed),
                            "method": method_name,
                            "alpha": a_f,
                        }
                        | summary
                    )
    return rows


def aggregate_alpha_sweep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-seed alpha sweep rows into mean and sample SD."""
    groups: dict[tuple[str, str, float, str, float], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(str(r["encoder"]), str(r["dataset"]), float(r["epsilon"]), str(r["method"]), float(r["alpha"]))].append(r)

    out: list[dict[str, Any]] = []
    for (enc, ds, eps, method, alpha), members in sorted(groups.items()):
        rec: dict[str, Any] = {
            "encoder": enc,
            "dataset": ds,
            "epsilon": eps,
            "method": method,
            "alpha": alpha,
            "n_seeds": len({int(m["seed"]) for m in members}),
        }
        for metric in AGG_METRICS:
            vals = [float(m[metric]) for m in members if m.get(metric) not in (None, "") and np.isfinite(float(m[metric]))]
            ms = mean_sd(vals)
            rec[f"{metric}_mean"] = ms[0] if ms else (vals[0] if len(vals) == 1 else None)
            rec[f"{metric}_sd"] = ms[1] if ms else None
        out.append(rec)
    return out


def interpolate_curve_at(
    curve_rows: list[dict[str, Any]],
    x_key: str,
    target_x: float,
    y_keys: tuple[str, ...] = PARETO_METRICS,
) -> dict[str, Any]:
    """Linearly interpolate a curve sorted by ``x_key`` at ``target_x``."""
    pts = sorted(
        [r for r in curve_rows if r.get(x_key) is not None],
        key=lambda r: float(r[x_key]),
    )
    if not pts:
        return {"status": "empty", "matched_alpha": None} | {k: None for k in y_keys}

    xs = [float(p[x_key]) for p in pts]
    if target_x <= xs[0]:
        chosen = pts[0]
        status = "interpolated" if abs(target_x - xs[0]) < 1e-12 else "boundary_clamped_low"
        return {"status": status, "matched_alpha": float(chosen["alpha"])} | {
            k: chosen.get(f"{k}_mean") for k in y_keys
        }
    if target_x >= xs[-1]:
        chosen = pts[-1]
        status = "interpolated" if abs(target_x - xs[-1]) < 1e-12 else "boundary_clamped_high"
        return {"status": status, "matched_alpha": float(chosen["alpha"])} | {
            k: chosen.get(f"{k}_mean") for k in y_keys
        }

    for i in range(len(pts) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x0 <= target_x <= x1:
            t = 0.0 if abs(x1 - x0) < 1e-12 else (target_x - x0) / (x1 - x0)
            out: dict[str, Any] = {
                "status": "interpolated",
                "matched_alpha": (1.0 - t) * float(pts[i]["alpha"]) + t * float(pts[i + 1]["alpha"]),
            }
            for k in y_keys:
                v0, v1 = pts[i].get(f"{k}_mean"), pts[i + 1].get(f"{k}_mean")
                if v0 is not None and v1 is not None:
                    out[k] = (1.0 - t) * float(v0) + t * float(v1)
                else:
                    out[k] = None
            return out
    raise RuntimeError("unreachable interpolation state")


def build_matched_operating_table(
    agg_rows: list[dict[str, Any]],
    reference_alpha: float = 0.10,
) -> list[dict[str, Any]]:
    """Build equal-depth and equal-root matched-operating-point comparison rows."""
    by_group: dict[tuple[str, str, float], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in agg_rows:
        by_group[(str(r["encoder"]), str(r["dataset"]), float(r["epsilon"]))][str(r["method"])].append(r)

    table: list[dict[str, Any]] = []
    for (enc, ds, eps), methods in sorted(by_group.items()):
        if "hpp" not in methods or "flat_matched" not in methods:
            continue
        for ref_method, eval_method in (("flat_matched", "hpp"), ("hpp", "flat_matched")):
            ref_row = min(
                methods[ref_method],
                key=lambda r: abs(float(r["alpha"]) - reference_alpha),
            )
            if abs(float(ref_row["alpha"]) - reference_alpha) > 1e-6:
                continue
            for match_axis in ("depth_mean", "root_mean"):
                target_val = ref_row.get(match_axis)
                if target_val is None:
                    continue
                interp = interpolate_curve_at(methods[eval_method], match_axis, float(target_val))
                axis_short = match_axis.removesuffix("_mean")
                table.append(
                    {
                        "encoder": enc,
                        "dataset": ds,
                        "epsilon": eps,
                        "matched_on": axis_short,
                        "ref_method": ref_method,
                        "ref_alpha": reference_alpha,
                        "target_value": float(target_val),
                        "eval_method": eval_method,
                        "eval_matched_alpha": interp["matched_alpha"],
                        "match_status": interp["status"],
                        "ref_hier": ref_row.get("hier_mean"),
                        "eval_hier": interp["hier"],
                        "delta_hier": (
                            None if interp["hier"] is None or ref_row.get("hier_mean") is None
                            else float(interp["hier"]) - float(ref_row["hier_mean"])
                        ),
                        "ref_distance": ref_row.get("distance_mean"),
                        "eval_distance": interp["distance"],
                        "delta_distance": (
                            None if interp["distance"] is None or ref_row.get("distance_mean") is None
                            else float(interp["distance"]) - float(ref_row["distance_mean"])
                        ),
                        "ref_distance_few": ref_row.get("distance_few_mean"),
                        "eval_distance_few": interp["distance_few"],
                        "delta_distance_few": (
                            None if interp["distance_few"] is None or ref_row.get("distance_few_mean") is None
                            else float(interp["distance_few"]) - float(ref_row["distance_few_mean"])
                        ),
                        "ref_depth": ref_row.get("depth_mean"),
                        "eval_depth": interp["depth"],
                        "ref_root": ref_row.get("root_mean"),
                        "eval_root": interp["root"],
                        "ref_leaf": ref_row.get("leaf_mean"),
                        "eval_leaf": interp["leaf"],
                        "ref_few": ref_row.get("few_mean"),
                        "eval_few": interp["few"],
                    }
                )
    return table


def plot_pareto_curves(agg_rows: list[dict[str, Any]], out_dir: Path, plot_epsilon: float = 1.0) -> list[Path]:
    """Generate Pareto plots: depth vs hier, root vs hier, root vs distance, root vs distance_few."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "hpp": {"label": "HPP (ours)", "color": "#1b7837", "marker": "o", "ls": "-"},
        "flat_matched": {"label": "PDC + climb", "color": "#2166ac", "marker": "s", "ls": "--"},
        "hpp_shrink": {"label": "HPP + parent shrinkage", "color": "#762a83", "marker": "^", "ls": "-."},
    }
    by_enc_ds: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in agg_rows:
        if abs(float(r["epsilon"]) - plot_epsilon) < 1e-9:
            by_enc_ds[(str(r["encoder"]), str(r["dataset"]))].append(r)

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for (enc, ds), sub in sorted(by_enc_ds.items()):
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
        panels = [
            (axes[0, 0], "depth_mean", "hier_mean", "Mean emitted depth", "Hierarchical accuracy", None),
            (axes[0, 1], "root_mean", "hier_mean", "Root backoff rate", "Hierarchical accuracy", None),
            (axes[1, 0], "root_mean", "distance_mean", "Root backoff rate", "Mean tree distance (lower better)", None),
            (axes[1, 1], "root_mean", "distance_few_mean", "Root backoff rate", "Few-shot tree distance (lower better)", None),
        ]
        for ax, xk, yk, xl, yl, _ in panels:
            for method_name in ("hpp", "flat_matched", "hpp_shrink"):
                mrows = sorted(
                    [r for r in sub if r["method"] == method_name and r.get(xk) is not None and r.get(yk) is not None],
                    key=lambda r: float(r["alpha"]),
                )
                if not mrows:
                    continue
                st = styles[method_name]
                xs = [float(r[xk]) for r in mrows]
                ys = [float(r[yk]) for r in mrows]
                ax.plot(xs, ys, marker=st["marker"], color=st["color"], linestyle=st["ls"], lw=1.8, ms=5, label=st["label"])
                for r in mrows:
                    if abs(float(r["alpha"]) - 0.10) < 1e-9:
                        ax.scatter([float(r[xk])], [float(r[yk])], s=110, facecolors="none", edgecolors=st["color"], linewidths=2.0, zorder=5)
                        ax.annotate(r"$\alpha=0.10$", (float(r[xk]), float(r[yk])), textcoords="offset points", xytext=(5, 4), fontsize=7, color=st["color"])
            ax.set_xlabel(xl, fontsize=9)
            ax.set_ylabel(yl, fontsize=9)
            ax.grid(alpha=0.25, linestyle=":")
            ax.legend(fontsize=8)

        fig.suptitle(f"Matched Operating-Point Pareto Curves ({enc.upper()}, {ds}, eps={plot_epsilon:g})", fontsize=11)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            path = plots_dir / f"pareto_{enc}_{ds}_eps{plot_epsilon:g}.{ext}"
            fig.savefig(path, dpi=180)
            written.append(path)
        plt.close(fig)
    return written


def run_alpha_pareto(
    *,
    features_root: Path,
    out_dir: Path,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    encoders: tuple[str, ...] = DEFAULT_ENCODERS,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    include_parent_shrinkage: bool = False,
    plot_epsilon: float = 1.0,
) -> dict[str, Any]:
    """Run the complete Task 1 alpha-sweep across cached encoders and datasets."""
    start = now()
    all_rows: list[dict[str, Any]] = []
    processed_caches: dict[str, Any] = {}

    for encoder in encoders:
        enc_dir = features_root / encoder
        if not enc_dir.is_dir():
            log.info("skipping encoder %s (missing directory %s)", encoder, enc_dir)
            continue
        adapter = FeatureCacheAdapter(enc_dir)
        for dataset in datasets:
            ds_dir = enc_dir / dataset
            if not (ds_dir / "manifest.json").is_file():
                log.info("skipping %s/%s (missing manifest.json)", encoder, dataset)
                continue
            log.info("running alpha-sweep for %s/%s across eps=%s", encoder, dataset, epsilons)
            cache = adapter.load(dataset)
            processed_caches[f"{encoder}/{dataset}"] = dataset_identity(ds_dir)
            all_rows.extend(
                evaluate_cache_alpha_sweep(
                    cache,
                    dataset,
                    alphas=alphas,
                    epsilons=epsilons,
                    seeds=seeds,
                    include_parent_shrinkage=include_parent_shrinkage,
                )
            )

    if not all_rows:
        raise FileNotFoundError(f"no cached datasets found under {features_root} for encoders={encoders}, datasets={datasets}")

    agg_rows = aggregate_alpha_sweep(all_rows)
    matched_rows = build_matched_operating_table(agg_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "alpha_sweep.csv", all_rows)
    write_csv(out_dir / "alpha_sweep_aggregate.csv", agg_rows)
    write_csv(out_dir / "matched_operating_points.csv", matched_rows)
    plots = plot_pareto_curves(agg_rows, out_dir, plot_epsilon=plot_epsilon)
    write_json(
        out_dir / "run_record.json",
        {
            "result_type": "real_experiment",
            "suite": "alpha_pareto",
            "code_version": code_version(Path(__file__).resolve().parents[1]),
            "start_time": start,
            "end_time": now(),
            "config": {
                "alphas": list(alphas),
                "epsilons": list(epsilons),
                "seeds": list(seeds),
                "datasets": list(datasets),
                "encoders": list(encoders),
                "include_parent_shrinkage": include_parent_shrinkage,
                "plot_epsilon": plot_epsilon,
            },
            "alphas": list(alphas),
            "epsilons": list(epsilons),
            "seeds": list(seeds),
            "include_parent_shrinkage": include_parent_shrinkage,
            "datasets": processed_caches,
            "outputs": ["alpha_sweep.csv", "alpha_sweep_aggregate.csv", "matched_operating_points.csv"]
            + [str(p.relative_to(out_dir)) for p in plots],
        },
    )
    return {
        "n_rows": len(all_rows),
        "n_agg_rows": len(agg_rows),
        "n_matched_rows": len(matched_rows),
        "plots": [str(p) for p in plots],
        "out_dir": str(out_dir),
    }


def _default_features_root() -> Path:
    local = Path("data/features")
    return local if local.is_dir() else Path("/data/hpp/features")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", type=Path, default=_default_features_root())
    parser.add_argument("--out", type=Path, default=Path("outputs/alpha_pareto"))
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--encoders", nargs="+", default=list(DEFAULT_ENCODERS))
    parser.add_argument("--alphas", nargs="+", type=float, default=list(DEFAULT_ALPHAS))
    parser.add_argument("--epsilons", nargs="+", type=float, default=list(DEFAULT_EPSILONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--parent-shrinkage", action="store_true", help="Include HPP + post-processing parent shrinkage ablation")
    parser.add_argument("--plot-epsilon", type=float, default=1.0)
    args = parser.parse_args(argv)
    configure("INFO")
    summary = run_alpha_pareto(
        features_root=args.features_root,
        out_dir=args.out,
        datasets=tuple(args.datasets),
        encoders=tuple(args.encoders),
        alphas=tuple(args.alphas),
        epsilons=tuple(args.epsilons),
        seeds=tuple(args.seeds),
        include_parent_shrinkage=bool(args.parent_shrinkage),
        plot_epsilon=float(args.plot_epsilon),
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
