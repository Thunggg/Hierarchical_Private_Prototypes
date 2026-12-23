"""Matplotlib previews of the three Figure 5 panels from a run directory.

Previews from synthetic runs carry the label "synthetic smoke-test output,
not a paper result" in the title and file name. Paper figures themselves are
drawn by PGFPlots from the exported CSVs, never from these images.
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
            groups.setdefault(float(r[x]), []).append(float(r[y]))
    xs = np.array(sorted(groups))
    means = np.array([np.mean(groups[k]) for k in xs])
    sds = np.array([np.std(groups[k], ddof=1) if len(groups[k]) > 1 else 0.0 for k in xs])
    return xs, means, sds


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
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        for method in ("hpp", "flat_pdc"):
            xs, m, s = _series(main, "epsilon", "few", method=method, subset="all")
            if xs.size:
                ax.errorbar(xs, m, yerr=s, marker="o", label=method)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("privacy budget epsilon")
        ax.set_ylabel("few-shot leaf accuracy")
        ax.set_title("RQ1 preview" + tag, fontsize=7)
        ax.legend()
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
