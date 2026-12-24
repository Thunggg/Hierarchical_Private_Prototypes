"""Generic experiment entry point with ``prepare`` / ``run`` / ``evaluate`` stages.

* ``prepare``: synthetic mode writes the synthetic feature cache; real mode
  checks that every feature cache named in the config is present (manifest
  building and GPU extraction are separate CLI commands: ``hpp prepare-data``
  and ``hpp extract``) and records checksums.
* ``run``: runs the suite and writes ``outputs/<run_id>/<suite>.csv`` plus
  ``run_record.json``.
* ``evaluate``: aggregates mean/SD over seeds and renders preview plots.

``result_type`` is ``synthetic_smoke_test`` when ``data.synthetic`` is true and
``real_experiment`` otherwise; real runs refuse the synthetic dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import SYNTHETIC_LABEL
from ..data.adapters import FeatureCacheAdapter
from ..data.schemas import FeatureCache
from ..data.synthetic import SyntheticSpec, generate
from ..utils.io import read_json, write_json
from ..utils.logging import get_logger
from ..utils.provenance import dataset_identity, make_run_id, now, write_run_record
from ..utils.seeding import seed_everything
from .runner import run_suite

log = get_logger("experiments.run_experiment")


def is_synthetic(cfg: dict[str, Any]) -> bool:
    return bool(cfg.get("data", {}).get("synthetic", False))


def result_type(cfg: dict[str, Any]) -> str:
    return "synthetic_smoke_test" if is_synthetic(cfg) else "real_experiment"


def synthetic_caches(cfg: dict[str, Any]) -> dict[str, FeatureCache]:
    spec_cfg = dict(cfg.get("data", {}).get("synthetic_spec", {}))
    if "branching" in spec_cfg:
        spec_cfg["branching"] = tuple(spec_cfg["branching"])
    cache, _ = generate(SyntheticSpec(**spec_cfg))
    return {"synthetic": cache}


def load_caches(cfg: dict[str, Any]) -> dict[str, FeatureCache]:
    if is_synthetic(cfg):
        return synthetic_caches(cfg)
    datasets = cfg["datasets"]
    if "synthetic" in datasets:
        raise ValueError("the synthetic dataset is reserved for synthetic_smoke_test configs")
    adapter = FeatureCacheAdapter(cfg["data"]["root"])
    return {name: adapter.load(name) for name in datasets}


def stage_prepare(cfg: dict[str, Any], out_root: Path) -> dict[str, Any]:
    if is_synthetic(cfg):
        caches = synthetic_caches(cfg)
        target = out_root / "synthetic_cache"
        start = now()
        for name, cache in caches.items():
            cache.save(target / name, {"label": SYNTHETIC_LABEL})
        write_run_record(target, config=cfg, result_type="synthetic_smoke_test", seeds=[int(s) for s in cfg["seeds"]],
                         start_time=start, end_time=now(),
                         datasets={n: {"synthetic": True, "spec": c.metadata.get("spec")} for n, c in caches.items()},
                         outputs=[f"{n}/" for n in caches], extra={"suite": "prepare"})
        return {"synthetic_cache": str(target)}
    root = Path(cfg["data"]["root"])
    report = {}
    for name in cfg["datasets"]:
        directory = root / name
        if not (directory / "manifest.json").is_file():
            raise FileNotFoundError(f"{directory} missing: run `hpp prepare-data` and `hpp extract` on EC2 first")
        report[name] = dataset_identity(directory)
    return report


def stage_run(cfg: dict[str, Any], config_name: str, out_root: Path, run_id: str | None = None) -> Path:
    rtype = result_type(cfg)
    run_id = run_id or cfg.get("run_id") or make_run_id(config_name, rtype)
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(cfg.get("global_seed", 0)))
    start = now()
    caches = load_caches(cfg)
    header = SYNTHETIC_LABEL if rtype == "synthetic_smoke_test" else None
    written = run_suite(caches, cfg, run_dir, header)
    datasets = ({n: {"synthetic": True, "spec": c.metadata.get("spec")} for n, c in caches.items()}
                if rtype == "synthetic_smoke_test"
                else {n: dataset_identity(Path(cfg["data"]["root"]) / n) for n in caches})
    models = {n: {k: c.metadata.get(k) for k in ("encoder", "checkpoint", "revision")} for n, c in caches.items()}
    write_run_record(run_dir, config=cfg, result_type=rtype, seeds=[int(s) for s in cfg["seeds"]],
                     start_time=start, end_time=now(), datasets=datasets, models=models,
                     outputs=[p.name for p in written],
                     extra={"suite": cfg["suite"], "config_name": config_name,
                            "privacy": {"epsilons": cfg["epsilons"], "delta": cfg["delta"],
                                        "accountant": "zCDP closed form (Bun & Steinke 2016), cross-checked "
                                                      "with dp_accounting RDP",
                                        "probe": {k: cfg.get(k) for k in ("probe_optimizer", "probe_sample_rate",
                                                                         "probe_steps", "probe_lr", "probe_clip",
                                                                         "probe_weight_decay", "probe_lr_schedule")}}})
    log.info("run written to %s", run_dir)
    return run_dir


def stage_evaluate(run_dir: Path) -> list[Path]:
    from .aggregate import aggregate_run
    from .plot_previews import plot_run

    record = read_json(run_dir / "run_record.json")
    written = aggregate_run(run_dir)
    written += plot_run(run_dir, run_dir / "plots")
    record.setdefault("derived_outputs", [])
    record["derived_outputs"] = sorted(set(record["derived_outputs"]) |
                                       {str(p.relative_to(run_dir)) for p in written})
    write_json(run_dir / "run_record.json", record)
    return written
