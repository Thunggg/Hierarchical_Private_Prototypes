"""Integrity audit of an ``outputs/`` tree (used by tests/test_no_fake_results.py).

Rules
-----
1. Every file under ``outputs/`` (except ``.gitkeep``) lives in a run directory
   holding ``run_record.json``.
2. ``result_type`` is exactly ``synthetic_smoke_test`` or ``real_experiment``.
3. A ``real_experiment`` record must carry provenance: dataset checksums for
   every dataset, a code version, seeds and timing, and must not use the
   synthetic dataset.
4. Every CSV of a ``synthetic_smoke_test`` run starts with the synthetic label
   comment and every PNG file name carries the synthetic prefix.
"""
from __future__ import annotations

from pathlib import Path

from .. import SYNTHETIC_LABEL
from ..utils.io import read_json
from ..utils.provenance import RESULT_TYPES

RECORD = "run_record.json"


def real_provenance_problems(record: dict) -> list[str]:
    problems = []
    datasets = record.get("datasets") or {}
    if not datasets:
        problems.append("no dataset identities")
    for name, ident in datasets.items():
        if name == "synthetic" or (isinstance(ident, dict) and ident.get("synthetic")):
            problems.append("real_experiment uses synthetic data")
        elif not (isinstance(ident, dict) and ident.get("files")):
            problems.append(f"dataset {name} has no checksums")
    code = record.get("code_version") or {}
    if not (code.get("git_commit") or code.get("source_sha256")):
        problems.append("no code version")
    for key in ("seeds", "start_time", "end_time", "config"):
        if not record.get(key):
            problems.append(f"missing {key}")
    return problems


def audit_outputs(outputs_dir: Path) -> list[str]:
    outputs_dir = Path(outputs_dir)
    problems: list[str] = []
    if not outputs_dir.is_dir():
        return problems
    for entry in sorted(outputs_dir.iterdir()):
        if entry.name == ".gitkeep":
            continue
        if entry.is_file():
            problems.append(f"{entry.name}: file directly under outputs/ without a run record")
            continue
        record_path = entry / RECORD
        files = [p for p in entry.rglob("*") if p.is_file()]
        if not record_path.is_file():
            problems += [f"{p.relative_to(outputs_dir).as_posix()}: no run record" for p in files]
            continue
        record = read_json(record_path)
        kind = record.get("result_type")
        if kind not in RESULT_TYPES:
            problems.append(f"{entry.name}: invalid result_type {kind!r}")
            continue
        if kind == "real_experiment":
            problems += [f"{entry.name}: {p}" for p in real_provenance_problems(record)]
            continue
        for p in files:
            if p.suffix == ".csv":
                with p.open(encoding="utf-8") as stream:
                    first = stream.readline()
                if SYNTHETIC_LABEL not in first:
                    problems.append(f"{p.relative_to(outputs_dir).as_posix()}: synthetic CSV without the synthetic label")
            elif p.suffix == ".png" and not p.name.startswith("synthetic_smoke_test__"):
                problems.append(f"{p.relative_to(outputs_dir).as_posix()}: synthetic plot without the synthetic prefix")
            elif p.suffix == ".json" and p.name != RECORD:
                data = read_json(p)
                if isinstance(data, dict) and "label" not in data and p.name != "summary.json":
                    problems.append(f"{p.relative_to(outputs_dir).as_posix()}: synthetic JSON without label")
    return problems
