"""Run every theory check and store results under ``outputs/theory_checks/``.

These are numerical checks of the draft's formal statements on small
synthetic instances; they carry ``result_type = synthetic_smoke_test`` and
have no benchmark meaning.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..theory.checks import run_all
from ..utils.io import write_json
from ..utils.provenance import now, write_run_record


def verify(out_dir: Path, quick: bool = False) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    start = now()
    results = run_all(quick=quick)
    for name, result in results.items():
        write_json(out_dir / f"{name}.json", result | {"label": "synthetic smoke-test output, not a paper result"})
    summary = {name: r["passed"] for name, r in results.items()}
    write_json(out_dir / "summary.json", summary)
    write_run_record(out_dir, config={"quick": quick, "checks": sorted(results)}, result_type="synthetic_smoke_test",
                     seeds=[1, 2, 3, 4, 5, 6], start_time=start, end_time=now(),
                     outputs=[f"{n}.json" for n in results] + ["summary.json"],
                     extra={"suite": "theory_checks"})
    return results
