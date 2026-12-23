"""Convert finished ``real_experiment`` runs into the CSV files the paper reads.

The draft's LaTeX reads (relative to the paper directory):

=====================================  ===============================================  =================
File                                   Columns                                          Draft object
=====================================  ===============================================  =================
code/results/manuscript/main_table.csv method,many,medium,few,hier,distance,ece          Table 1
code/results/manuscript/grid_table.csv data,e05,e1,e2,e4,e8                             Table 3
code/results/manuscript/full_inat2018.csv  budget,method,many,medium,few,hier,distance,ece  Table 4
code/results/manuscript/full_imagenet_lt.csv  (same)                                     Table 5
code/results/manuscript/full_cifar100.csv  (same)                                        Table 6
code/results/manuscript/full_fgvc_aircraft.csv  (same, optional control table)          Control table
code/results/manuscript/rq1.csv        dataset,encoder,epsilon,method,hier,hier_sd,...  Fig. 5a raw data
code/results/manuscript/rq1_fig5a_*.csv  wide per-(encoder,dataset) plot tables         Fig. 5a PGFPlots
code/results/manuscript/rq2.csv        leaf_share,scaled_mse,empirical,empirical_sd     Fig. 5 middle
code/results/manuscript/rq3.csv        alpha,coverage,accuracy,accuracy_sd,depth        Fig. 5 right
=====================================  ===============================================  =================

A file is written only when its group is complete (all declared seeds for
every method); otherwise the draft keeps its visible placeholder. The
exporter refuses any run whose ``run_record.json`` is missing or whose
``result_type`` is not ``real_experiment``. Ported from the drafting scaffold
``paper/code/report.py``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from ..utils.io import read_csv, read_json, write_csv

DATASETS = {"inat2018": "iNaturalist 2018 subset", "imagenet_lt": "ImageNet-LT", "cifar100": "CIFAR-100"}
EXTRA_DATASETS = {"fgvc_aircraft": "FGVC-Aircraft"}
EPSILONS = (0.5, 1.0, 2.0, 4.0, 8.0)
SEEDS = (11, 29, 47)
METHODS = {"flat_noisy": "Flat noisy", "flat_pdc": "Flat PDC", "dp_sgd": "DP-SGD probe",
           "hier_uncorrected": "Hier. uncorrected", "flat_matched": "PDC + climb", "hpp": "HPP"}
MAIN_TABLE_METHODS = tuple(k for k in METHODS if k != "flat_matched")
RQ1_PLOT_METHODS = ("hpp", "flat_pdc", "flat_matched")
RQ1_METRICS = ("hier", "distance", "distance_few", "depth", "root", "forced_leaf", "forced_few", "few")
TABLE_METRICS = ("many", "medium", "few", "hier", "distance", "ece")
HIGHER_IS_BETTER = {"many", "medium", "few", "hier"}
LEAF_SHARES = (0.2, 0.4, 0.6, 0.8)
ALPHAS = (0.01, 0.05, 0.10, 0.20, 0.40)
MANUSCRIPT_SUBDIR = Path("code") / "results" / "manuscript"
RQ1_COLUMNS = [
    "dataset",
    "encoder",
    "epsilon",
    "method",
    *[col for m in RQ1_METRICS for col in (m, f"{m}_sd")],
]
RQ1_WIDE_COLUMNS = [
    "epsilon",
    *[f"{meth}_{col}" for meth in RQ1_PLOT_METHODS for m in RQ1_METRICS for col in (m, f"{m}_sd")],
]
COLUMNS = {
    "main_table.csv": ["method", *TABLE_METRICS],
    "grid_table.csv": ["data", "e05", "e1", "e2", "e4", "e8"],
    "full": ["budget", "method", *TABLE_METRICS],
    "rq1.csv": RQ1_COLUMNS,
    "rq1_wide": RQ1_WIDE_COLUMNS,
    "rq2.csv": ["leaf_share", "scaled_mse", "empirical", "empirical_sd"],
    "rq3.csv": ["alpha", "coverage", "accuracy", "accuracy_sd", "depth"],
}


class ExportRefused(RuntimeError):
    pass


def _f(x: Any) -> float:
    return float(x)


def _finite(x: Any) -> float | None:
    if x in (None, ""):
        return None
    try:
        val = float(x)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def select(rows: Iterable[dict[str, Any]], *, dataset: str, epsilon: float, method: str = "hpp",
           variant: str = "original", alpha: float | None = None, tree: str = "original",
           encoder: str | None = None, backoff_mode: str | None = None) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if (r.get("dataset") == dataset and abs(_f(r["epsilon"]) - epsilon) < 1e-12 and r.get("method") == method
                and r.get("variant") == variant and r.get("subset", "all") == "all"
                and r.get("tree", "original") == tree
                and (alpha is None or abs(_f(r["alpha"]) - alpha) < 1e-12)
                and (encoder is None or r.get("encoder") == encoder)
                and (backoff_mode is None or r.get("backoff_mode") == backoff_mode)):
            out.append(r)
    return out


def complete(rows: list[dict[str, Any]], seeds: tuple[int, ...] = SEEDS) -> bool:
    return len(rows) == len(seeds) and {int(r["seed"]) for r in rows} == set(seeds)


def stats(rows: list[dict[str, Any]], key: str, seeds: tuple[int, ...] = SEEDS) -> tuple[float, float] | None:
    values = [v for v in (_finite(r.get(key)) for r in rows) if v is not None]
    if not complete(rows, seeds) or len(values) != len(seeds):
        return None
    return mean(values), stdev(values)


def latex_cell(value: tuple[float, float] | None, metric: str, best: bool) -> str:
    if value is None or not (math.isfinite(value[0]) and math.isfinite(value[1])):
        return "--"
    scale, digits = (1, 2) if metric == "distance" else (100, 1)
    text = rf"\({scale * value[0]:.{digits}f}\mathbin{{\pm}}{scale * value[1]:.{digits}f}\)"
    return rf"{{\boldmath {text}}}" if best else text


def metric_rows(rows: list[dict[str, Any]], dataset: str, eps: float, include: Iterable[str],
                encoder: str | None) -> list[dict[str, Any]]:
    include = list(include)
    computed = {m: {k: stats(select(rows, dataset=dataset, epsilon=eps, method=m, encoder=encoder), k)
                    for k in TABLE_METRICS} for m in include}
    top: dict[str, float | None] = {}
    for k in TABLE_METRICS:
        vals = [v[0] for v in (c[k] for c in computed.values()) if v is not None]
        top[k] = (max if k in HIGHER_IS_BETTER else min)(vals) if vals else None
    budget = f"{eps:g}"
    return [{"budget": budget, "method": METHODS[m]}
            | {k: latex_cell(v, k, v is not None and v[0] == top[k]) for k, v in computed[m].items()}
            for m in include]


def _build_rq1_tables(main: list[dict[str, Any]], primary_encoder: str | None) -> dict[str, list[dict[str, Any]]]:
    """Build ``rq1.csv`` (all metrics) and wide per-(encoder, dataset) Fig. 5a tables."""
    out: dict[str, list[dict[str, Any]]] = {}
    encoders_seen: list[str] = []
    if primary_encoder is not None:
        encoders_seen.append(primary_encoder)
    for r in main:
        enc = r.get("encoder")
        if enc and enc not in encoders_seen:
            encoders_seen.append(str(enc))

    all_datasets = list(DATASETS) + [d for d in EXTRA_DATASETS if any(r.get("dataset") == d for r in main)]
    rq1_rows: list[dict[str, Any]] = []
    for enc in encoders_seen:
        for ds in all_datasets:
            ds_long_rows: list[dict[str, Any]] = []
            wide_rows: list[dict[str, Any]] = []
            complete_group = True
            for e in EPSILONS:
                wide_row: dict[str, Any] = {"epsilon": e}
                for meth in RQ1_PLOT_METHODS:
                    m_rows = select(main, dataset=ds, epsilon=e, method=meth, encoder=enc)
                    if not complete(m_rows):
                        complete_group = False
                        break
                    long_row: dict[str, Any] = {
                        "dataset": ds,
                        "encoder": enc,
                        "epsilon": e,
                        "method": meth,
                    }
                    for metric in RQ1_METRICS:
                        st = stats(m_rows, metric)
                        long_row[metric] = st[0] if st else None
                        long_row[f"{metric}_sd"] = st[1] if st else None
                        wide_row[f"{meth}_{metric}"] = st[0] if st else ""
                        wide_row[f"{meth}_{metric}_sd"] = st[1] if st else ""
                    ds_long_rows.append(long_row)
                if not complete_group:
                    break
                wide_rows.append(wide_row)
            if complete_group:
                rq1_rows.extend(ds_long_rows)
                if ds in ("inat2018", "imagenet_lt") and enc in ("clip", "dinov2"):
                    out[f"rq1_fig5a_{enc}_{ds}.csv"] = wide_rows

    if rq1_rows:
        out["rq1.csv"] = rq1_rows
    return out


def build_paper_tables(main: list[dict[str, Any]], allocation: list[dict[str, Any]],
                       calibration: list[dict[str, Any]], encoder: str | None = "clip",
                       lead_dataset: str = "inat2018", lead_epsilon: float = 1.0) -> dict[str, list[dict[str, Any]]]:
    """Pure function: rows in, {filename: rows} out (only complete groups)."""
    files: dict[str, list[dict[str, Any]]] = {}

    def complete_cell(dataset: str, eps: float) -> int:
        seeds = [{int(r["seed"]) for r in select(main, dataset=dataset, epsilon=eps, method=m, encoder=encoder)}
                 for m in METHODS]
        common = set.intersection(*seeds) & set(SEEDS) if seeds else set()
        return len(common)

    if complete_cell(lead_dataset, lead_epsilon) == len(SEEDS):
        files["main_table.csv"] = [{k: v for k, v in r.items() if k != "budget"}
                                   for r in metric_rows(main, lead_dataset, lead_epsilon, MAIN_TABLE_METHODS, encoder)]
    grid = []
    for dataset, label in DATASETS.items():
        counts = [complete_cell(dataset, e) for e in EPSILONS]
        grid.append(dict(zip(COLUMNS["grid_table.csv"], [label, *counts])))
        if all(c == len(SEEDS) for c in counts):
            files[f"full_{dataset}.csv"] = [row for e in EPSILONS for row in metric_rows(main, dataset, e, METHODS, encoder)]
    for dataset in EXTRA_DATASETS:
        if any(r.get("dataset") == dataset and (encoder is None or r.get("encoder") == encoder) for r in main):
            counts = [complete_cell(dataset, e) for e in EPSILONS]
            if all(c == len(SEEDS) for c in counts):
                files[f"full_{dataset}.csv"] = [
                    row for e in EPSILONS for row in metric_rows(main, dataset, e, METHODS, encoder)
                ]
    if any(any(v for k, v in g.items() if k != "data") for g in grid):
        files["grid_table.csv"] = grid

    files.update(_build_rq1_tables(main, encoder))

    rq2 = []
    for share in LEAF_SHARES:
        rows = select(allocation, dataset=lead_dataset, epsilon=lead_epsilon, variant=f"leaf_{share:.2f}",
                      encoder=encoder)
        lin, emp = stats(rows, "scaled_mse"), stats(rows, "empirical_scaled_mse")
        if lin and emp:
            rq2.append({"leaf_share": share, "scaled_mse": lin[0], "empirical": emp[0], "empirical_sd": emp[1]})
    if len(rq2) == len(LEAF_SHARES):
        files["rq2.csv"] = rq2
    rq3 = []
    for a in ALPHAS:
        rows = select(calibration, dataset=lead_dataset, epsilon=lead_epsilon, alpha=a, encoder=encoder)
        acc, cov, dep = (stats(rows, k) for k in ("hier", "coverage", "depth"))
        if acc and cov and dep:
            rq3.append({"alpha": a, "coverage": cov[0], "accuracy": acc[0], "accuracy_sd": acc[1], "depth": dep[0]})
    if len(rq3) == len(ALPHAS):
        files["rq3.csv"] = rq3
    return files


def load_real_rows(run_dirs: Iterable[Path]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {"main": [], "allocation": [], "calibration": []}
    for run_dir in run_dirs:
        record_path = run_dir / "run_record.json"
        if not record_path.is_file():
            raise ExportRefused(f"{run_dir}: no run_record.json; refusing to export unprovenanced results")
        record = read_json(record_path)
        if record.get("result_type") != "real_experiment":
            raise ExportRefused(f"{run_dir}: result_type={record.get('result_type')!r}; only real_experiment "
                                "outputs can be exported to the paper")
        for name in rows:
            rows[name].extend(read_csv(run_dir / f"{name}.csv"))
    return rows


def export(run_dirs: list[Path], paper_dir: Path, encoder: str = "clip") -> list[Path]:
    data = load_real_rows(run_dirs)
    files = build_paper_tables(data["main"], data["allocation"], data["calibration"], encoder)
    out_dir = paper_dir / MANUSCRIPT_SUBDIR
    written = []
    for name, rows in files.items():
        if name.startswith("full_"):
            columns = COLUMNS["full"]
        elif name.startswith("rq1_fig5a_"):
            columns = COLUMNS["rq1_wide"]
        else:
            columns = COLUMNS[name]
        path = out_dir / name
        write_csv(path, rows, columns=columns)
        written.append(path)
    return written
