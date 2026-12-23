"""Matplotlib previews of the Figure 5 panels and Figure 5a selective-prediction figure.

Previews from synthetic runs carry the label "synthetic smoke-test output,
not a paper result" in the title and file name. Paper figures themselves are
drawn by PGFPlots or exported via ``plot_figure5a_from_rq1``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import SYNTHETIC_LABEL
from ..utils.io import read_csv, read_json


def _series(rows: list[dict[str, str]], x: str, y: str, **filt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups: dict[float, list[float]] = {}
    for r in rows:
        if all(r.get(k) == v for k, v in filt.items()) and r.get(y) not in ("", None):
            val = float(r[y])
            if np.isfinite(val):
                groups.setdefault(float(r[x]), []).append(val)
    xs = np.array(sorted(groups))
    means = np.array([np.mean(groups[k]) for k in xs])
    sds = np.array([np.std(groups[k], ddof=1) if len(groups[k]) > 1 else 0.0 for k in xs])
    return xs, means, sds


def plot_figure5a_from_rq1(rq1_csv: Path, out_dir: Path) -> list[Path]:
    """Plot Figure 5a (primary CLIP distance_few & hier + secondary DINOv2 rare-leaf) from ``manuscript/rq1.csv``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(rq1_csv)
    if not rows:
        raise FileNotFoundError(f"no rows in {rq1_csv}")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    method_styles = {
        "hpp": {"label": "HPP (ours)", "color": "#1b7837", "marker": "o", "ls": "-"},
        "flat_pdc": {"label": "Flat PDC", "color": "#2166ac", "marker": "s", "ls": "--"},
        "flat_matched": {"label": "PDC + climb", "color": "#762a83", "marker": "^", "ls": ":"},
    }

    def _draw_panel(ax: "plt.Axes", enc: str, ds: str, y_col: str, ylabel: str, title: str) -> None:
        for meth, st in method_styles.items():
            sub = sorted(
                [r for r in rows if r.get("encoder") == enc and r.get("dataset") == ds and r.get("method") == meth and r.get(y_col) not in ("", None)],
                key=lambda r: float(r["epsilon"]),
            )
            if not sub:
                continue
            xs = [float(r["epsilon"]) for r in sub]
            ys = [float(r[y_col]) for r in sub]
            sd_col = f"{y_col}_sd"
            es = [float(r[sd_col]) if r.get(sd_col) not in ("", None) else 0.0 for r in sub]
            ax.errorbar(xs, ys, yerr=es, marker=st["marker"], color=st["color"], linestyle=st["ls"], lw=1.8, ms=5, capsize=2.5, label=st["label"])
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2, 4, 8])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=8)

    # Primary Figure 5a: CLIP distance_few (lower better) & hier (higher better) on iNat2018 & ImageNet-LT
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))
    _draw_panel(axes[0, 0], "clip", "inat2018", "distance_few", "Few-shot tree distance (lower better)", "CLIP iNat-2018: Few-shot Distance")
    _draw_panel(axes[0, 1], "clip", "imagenet_lt", "distance_few", "Few-shot tree distance (lower better)", "CLIP ImageNet-LT: Few-shot Distance")
    _draw_panel(axes[1, 0], "clip", "inat2018", "hier", "Hierarchical accuracy (higher better)", "CLIP iNat-2018: Hierarchical Accuracy")
    _draw_panel(axes[1, 1], "clip", "imagenet_lt", "hier", "Hierarchical accuracy (higher better)", "CLIP ImageNet-LT: Hierarchical Accuracy")
    fig.suptitle("Figure 5a: Selective-Prediction Utility and Few-Shot Error Reduction (CLIP)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out_dir / f"fig5a_primary_clip.{ext}"
        fig.savefig(p, dpi=180)
        written.append(p)
    plt.close(fig)

    # Secondary / Companion Figure 5a-DINOv2: forced_few & few on DINOv2 (iNat-2018 & ImageNet-LT)
    if any(r.get("encoder") == "dinov2" for r in rows):
        fig2, axes2 = plt.subplots(2, 2, figsize=(9.6, 7.2))
        _draw_panel(axes2[0, 0], "dinov2", "inat2018", "forced_few", "Forced few-shot accuracy", "DINOv2 iNat-2018: Forced Few-Shot")
        _draw_panel(axes2[0, 1], "dinov2", "imagenet_lt", "forced_few", "Forced few-shot accuracy", "DINOv2 ImageNet-LT: Forced Few-Shot")
        _draw_panel(axes2[1, 0], "dinov2", "inat2018", "few", "All-query few-shot leaf accuracy", "DINOv2 iNat-2018: Few-Shot Leaf")
        _draw_panel(axes2[1, 1], "dinov2", "imagenet_lt", "few", "All-query few-shot leaf accuracy", "DINOv2 ImageNet-LT: Few-Shot Leaf")
        fig2.suptitle("Figure 5a Companion: DINOv2 Rare-Leaf Separability (forced_few & few)", fontsize=11)
        fig2.tight_layout()
        for ext in ("png", "pdf"):
            p = out_dir / f"fig5a_dinov2_rare_leaf.{ext}"
            fig2.savefig(p, dpi=180)
            written.append(p)
        plt.close(fig2)

    return written


def plot_run(run_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record = read_json(run_dir / "run_record.json")
    synthetic = record["result_type"] == "synthetic_smoke_test"
    tag = f" [{SYNTHETIC_LABEL}]" if synthetic else ""
    prefix = "synthetic_smoke_test__" if synthetic else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    main = read_csv(run_dir / "main.csv")
    if main:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
        for ax, metric, ylabel in (
            (axes[0], "distance_few", "few-shot tree distance (lower better)"),
            (axes[1], "hier", "hierarchical accuracy"),
        ):
            for method in ("hpp", "flat_pdc", "flat_matched"):
                xs, m, s = _series(main, "epsilon", metric, method=method, subset="all")
                if xs.size:
                    ax.errorbar(xs, m, yerr=s, marker="o", label=method)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("privacy budget epsilon")
            ax.set_ylabel(ylabel)
            ax.legend()
        fig.suptitle("RQ1 preview (distance_few & hier)" + tag, fontsize=8)
        path = out_dir / f"{prefix}rq1_preview.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    alloc = read_csv(run_dir / "allocation.csv")
    if alloc:
        rows = [r for r in alloc if r.get("variant", "").startswith("leaf_")]
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        for key, label in (("scaled_mse", "analytical"), ("empirical_scaled_mse", "observed")):
            xs, m, s = _series(rows, "leaf_share", key, subset="all")
            if xs.size:
                ax.errorbar(xs, m, yerr=s, marker="s", label=label)
        ax.set_xlabel("leaf budget share")
        ax.set_ylabel("scaled linear MSE")
        ax.set_title("RQ2 preview" + tag, fontsize=7)
        ax.legend()
        path = out_dir / f"{prefix}rq2_preview.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    cal = read_csv(run_dir / "calibration.csv")
    if cal:
        rows = [r for r in cal if r.get("method") == "hpp" and r.get("tree") == "original" and r.get("subset") == "all"]
        xs, cov, _ = _series(rows, "alpha", "coverage")
        _, acc, acc_sd = _series(rows, "alpha", "hier")
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        if xs.size:
            ax.errorbar(cov, acc, yerr=acc_sd, marker="D")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("leaf coverage")
        ax.set_ylabel("hierarchical accuracy")
        ax.set_title("RQ3 preview" + tag, fontsize=7)
        path = out_dir / f"{prefix}rq3_preview.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    return written
