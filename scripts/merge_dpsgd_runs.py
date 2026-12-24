#!/usr/bin/env python
"""Merge updated DP-SGD / DP-SGD-LA runs into a base suite directory with full provenance.

Preserves all original base run directories intact while writing a clean merged
directory whose ``main.csv``, ``main_aggregate.csv``, plots, and ``run_record.json``
reflect the updated v3 probe hyperparameters, source ``merged_from`` provenance,
updated ``end_time``, and ``privacy.probe`` summary, passing ``audit_outputs``.
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hierarchical_private_prototype.experiments.aggregate import aggregate_run  # noqa: E402
from hierarchical_private_prototype.experiments.plot_previews import plot_run  # noqa: E402
from hierarchical_private_prototype.utils.io import read_json, write_json  # noqa: E402
from hierarchical_private_prototype.utils.provenance import code_version, now  # noqa: E402

PROBE_CONFIG_KEYS = (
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
    "probe_la_mode",
    "probe_prior_rho_share",
)


def merge_dpsgd_runs(
    *,
    base_dir: Path,
    patch_dirs: list[Path],
    out_dir: Path,
    replace_methods: tuple[str, ...] = ("dp_sgd", "dp_sgd_la"),
) -> Path:
    """Merge ``replace_methods`` rows from ``patch_dirs`` onto ``base_dir`` into ``out_dir``."""
    base_record = read_json(base_dir / "run_record.json")
    with (base_dir / "main.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        base_rows = [row for row in reader if row.get("method") not in replace_methods]

    patch_rows: list[dict[str, Any]] = []
    patch_records: list[tuple[Path, dict[str, Any]]] = []
    for pdir in patch_dirs:
        prec = read_json(pdir / "run_record.json")
        patch_records.append((pdir, prec))
        with (pdir / "main.csv").open(newline="", encoding="utf-8") as stream:
            preader = csv.DictReader(stream)
            for col in preader.fieldnames or []:
                if col not in fieldnames:
                    fieldnames.append(col)
            for row in preader:
                if row.get("method") in replace_methods:
                    patch_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = base_rows + patch_rows
    with (out_dir / "main.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    merged_record = copy.deepcopy(base_record)
    merged_config = dict(merged_record.get("config") or {})
    latest_patch_cfg = dict(patch_records[-1][1].get("config") or {}) if patch_records else {}
    for key in PROBE_CONFIG_KEYS:
        if key in latest_patch_cfg:
            merged_config[key] = latest_patch_cfg[key]
    merged_record["config"] = merged_config
    merged_record["code_version"] = code_version()
    merged_record["end_time"] = now()
    merged_record["merged_from"] = [
        {
            "run_dir": str(base_dir),
            "start_time": base_record.get("start_time"),
            "end_time": base_record.get("end_time"),
            "code_version": base_record.get("code_version"),
        }
    ] + [
        {
            "run_dir": str(pdir),
            "start_time": prec.get("start_time"),
            "end_time": prec.get("end_time"),
            "code_version": prec.get("code_version"),
        }
        for pdir, prec in patch_records
    ]

    privacy = dict(merged_record.get("privacy") or {})
    privacy["probe"] = {
        k: merged_config.get(k)
        for k in (
            "probe_optimizer",
            "probe_sample_rate",
            "probe_steps",
            "probe_lr",
            "probe_clip",
            "probe_weight_decay",
            "probe_lr_schedule",
        )
        if k in merged_config
    }
    merged_record["privacy"] = privacy
    merged_record["outputs"] = ["main.csv"]
    write_json(out_dir / "run_record.json", merged_record)

    derived = aggregate_run(out_dir)
    derived += plot_run(out_dir, out_dir / "plots")
    merged_record["derived_outputs"] = sorted(str(p.relative_to(out_dir).as_posix()) for p in derived)
    write_json(out_dir / "run_record.json", merged_record)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--patches", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = merge_dpsgd_runs(base_dir=args.base, patch_dirs=list(args.patches), out_dir=args.out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
