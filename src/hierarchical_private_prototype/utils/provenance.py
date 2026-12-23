"""Run records (Section 10 of the implementation brief).

Every run directory ``outputs/<run_id>/`` holds ``run_record.json`` with the
resolved config, seeds, package versions, hardware, timing, dataset and model
identifiers with checksums, and ``result_type`` which is exactly one of
``synthetic_smoke_test`` or ``real_experiment``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

from .io import file_sha256, write_json

RESULT_TYPES = ("synthetic_smoke_test", "real_experiment")
TRACKED_PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "PyYAML", "matplotlib",
                    "dp-accounting", "opacus", "torch", "transformers")


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_version(root: Path | None = None) -> dict[str, str | None]:
    """Git commit if available, otherwise a content hash of the package sources."""
    root = root or Path(__file__).resolve().parents[1]
    commit = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, timeout=5, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*.py")):
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(file.read_bytes())
    return {"git_commit": commit, "source_sha256": digest.hexdigest()}


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"machine": platform.machine(), "processor": platform.processor(),
                            "python": platform.python_version(), "system": platform.system()}
    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:  # pragma: no cover
        pass
    try:
        import torch

        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name()
    except ImportError:
        info["cuda"] = None
    return info


def dataset_identity(cache_dir: Path) -> dict[str, Any]:
    """Checksums of a feature cache directory (manifest plus arrays)."""
    files = sorted(p for p in cache_dir.glob("*") if p.suffix in {".npy", ".json"})
    return {"path_name": cache_dir.name,
            "files": {p.name: file_sha256(p) for p in files}}


def now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


def make_run_id(config_name: str, result_type: str) -> str:
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "synthetic" if result_type == "synthetic_smoke_test" else "real"
    return f"{prefix}_{config_name}_{stamp}"


def write_run_record(run_dir: Path, *, config: dict[str, Any], result_type: str, seeds: list[int],
                     start_time: str, end_time: str, datasets: dict[str, Any] | None = None,
                     models: dict[str, Any] | None = None, outputs: list[str] | None = None,
                     extra: dict[str, Any] | None = None) -> Path:
    if result_type not in RESULT_TYPES:
        raise ValueError(f"result_type must be one of {RESULT_TYPES}")
    record = {
        "result_type": result_type,
        "label": ("synthetic smoke-test output, not a paper result"
                  if result_type == "synthetic_smoke_test" else "real benchmark run"),
        "code_version": code_version(),
        "config": json.loads(json.dumps(config, default=str)),
        "seeds": seeds,
        "package_versions": package_versions(),
        "hardware": hardware(),
        "start_time": start_time,
        "end_time": end_time,
        "datasets": datasets or {},
        "models": models or {},
        "api_models": {},
        "outputs": outputs or [],
    }
    if extra:
        record.update(extra)
    path = run_dir / "run_record.json"
    write_json(path, record)
    return path
