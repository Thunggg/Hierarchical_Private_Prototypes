"""Seed aggregation: mean and sample SD per (dataset, tree, variant, epsilon, method, alpha, subset)."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .. import SYNTHETIC_LABEL
from ..metrics.statistics import mean_sd
from ..utils.io import read_csv, read_json, write_csv

KEYS = ("suite", "dataset", "encoder", "tree", "variant", "epsilon", "method", "alpha", "subset")
METRICS = ("leaf", "forced_leaf", "hier", "distance", "coverage", "depth", "root", "conditional_leaf", "ece",
           "ece_nonroot", "many", "medium", "few", "forced_many", "forced_medium", "forced_few", "macro_many",
           "macro_medium", "macro_few", "distance_few", "root_few", "depth_few", "scaled_mse",
           "empirical_scaled_mse", "stat_mse_leaf", "mean_mse_leaf")


def _num(value: Any) -> float | None:
    try:
        if value in ("", None):
            return None
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k, "") for k in KEYS)].append(row)
    out = []
    for key, members in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        record: dict[str, Any] = dict(zip(KEYS, key))
        record["n_seeds"] = len({m.get("seed") for m in members})
        record["seeds"] = " ".join(sorted({str(m.get("seed")) for m in members}))
        for metric in METRICS:
            values = [v for v in (_num(m.get(metric)) for m in members) if v is not None]
            stats = mean_sd(values)
            record[f"{metric}_mean"] = stats[0] if stats else (values[0] if len(values) == 1 else None)
            record[f"{metric}_sd"] = stats[1] if stats else None
        out.append(record)
    return out


def aggregate_run(run_dir: Path) -> list[Path]:
    record = read_json(run_dir / "run_record.json")
    header = SYNTHETIC_LABEL if record["result_type"] == "synthetic_smoke_test" else None
    written = []
    for name in ("main", "allocation", "calibration"):
        rows = read_csv(run_dir / f"{name}.csv")
        if rows:
            path = run_dir / f"{name}_aggregate.csv"
            write_csv(path, aggregate_rows(rows), header)
            written.append(path)
    return written
