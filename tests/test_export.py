"""Paper export: exact file names / columns the LaTeX reads, completeness rule, provenance refusal.

The rows below are *test fixtures* with arbitrary values, used only to check
the table schema; they never leave the temporary directory.
"""
import json

import pytest

from hierarchical_private_prototype.experiments.export_paper_data import (
    COLUMNS,
    DATASETS,
    EPSILONS,
    METHODS,
    SEEDS,
    ExportRefused,
    build_paper_tables,
    export,
)
from hierarchical_private_prototype.utils.io import read_csv, write_csv


def fixture_rows():
    main, alloc, cal = [], [], []
    for d in DATASETS:
        for e in EPSILONS:
            for s in SEEDS:
                for m in METHODS:
                    main.append({"dataset": d, "epsilon": e, "seed": s, "method": m, "variant": "original",
                                 "subset": "all", "tree": "original", "encoder": "clip", "alpha": 0.1,
                                 "many": 0.1, "medium": 0.2, "few": 0.3 + s / 1000, "hier": 0.4, "distance": 1.0,
                                 "distance_few": 1.2, "depth": 3.0, "root": 0.1, "forced_leaf": 0.25,
                                 "forced_few": 0.35, "ece": 0.05})
                for share in (0.2, 0.4, 0.6, 0.8):
                    alloc.append({"dataset": d, "epsilon": e, "seed": s, "method": "hpp", "variant": f"leaf_{share:.2f}",
                                  "subset": "all", "tree": "original", "encoder": "clip", "alpha": 0.1,
                                  "scaled_mse": 1.0, "empirical_scaled_mse": 1.0 + s / 1000})
                for a in (0.01, 0.05, 0.1, 0.2, 0.4):
                    cal.append({"dataset": d, "epsilon": e, "seed": s, "method": "hpp", "variant": "original",
                                "subset": "all", "tree": "original", "encoder": "clip", "alpha": a,
                                "hier": 0.5, "coverage": 0.2, "depth": 2.0})
    return main, alloc, cal


def test_complete_fixture_produces_every_paper_file_with_exact_columns():
    files = build_paper_tables(*fixture_rows())
    expected = {"main_table.csv", "grid_table.csv", "rq1.csv", "rq2.csv", "rq3.csv",
                "rq1_fig5a_clip_inat2018.csv", "rq1_fig5a_clip_imagenet_lt.csv",
                "full_inat2018.csv", "full_imagenet_lt.csv", "full_cifar100.csv"}
    assert set(files) == expected
    for name, rows in files.items():
        if name.startswith("full_"):
            cols = COLUMNS["full"]
        elif name.startswith("rq1_fig5a_"):
            cols = COLUMNS["rq1_wide"]
        else:
            cols = COLUMNS[name]
        assert list(rows[0].keys()) == cols, name
    assert [r["method"] for r in files["main_table.csv"]] == ["Flat noisy", "Flat PDC", "DP-SGD probe",
                                                              "Hier. uncorrected", "HPP"]
    assert len(files["full_inat2018.csv"]) == len(EPSILONS) * len(METHODS)
    assert files["grid_table.csv"][0]["e1"] == 3


def test_nan_strata_render_as_em_dash_for_aircraft():
    main, alloc, cal = fixture_rows()
    for e in EPSILONS:
        for s in SEEDS:
            for m in METHODS:
                main.append({"dataset": "fgvc_aircraft", "epsilon": e, "seed": s, "method": m, "variant": "original",
                             "subset": "all", "tree": "original", "encoder": "clip", "alpha": 0.1,
                             "many": float("nan"), "medium": 0.45, "few": "nan", "hier": 0.85, "distance": 2.3,
                             "distance_few": "", "depth": 1.3, "root": 0.4, "forced_leaf": 0.45,
                             "forced_few": float("nan"), "ece": 0.02})
    files = build_paper_tables(main, alloc, cal)
    assert "full_fgvc_aircraft.csv" in files
    for row in files["full_fgvc_aircraft.csv"]:
        assert row["many"] == "--"
        assert row["few"] == "--"
        assert "nan" not in row["medium"].lower()


def test_incomplete_groups_keep_placeholders():
    main, alloc, cal = fixture_rows()
    main = [r for r in main if not (r["dataset"] == "inat2018" and r["epsilon"] == 1.0 and r["seed"] == 47)]
    files = build_paper_tables(main, alloc, cal)
    assert "main_table.csv" not in files and "full_inat2018.csv" not in files
    assert "rq1_fig5a_clip_inat2018.csv" not in files
    assert "inat2018" not in {r["dataset"] for r in files.get("rq1.csv", [])}
    assert "full_cifar100.csv" in files
    inat = next(g for g in files["grid_table.csv"] if g["data"].startswith("iNat"))
    assert inat["e1"] == 2


def _run_dir(tmp_path, result_type, datasets):
    d = tmp_path / result_type
    d.mkdir()
    main, alloc, cal = fixture_rows()
    write_csv(d / "main.csv", main)
    record = {"result_type": result_type, "datasets": datasets, "code_version": {"source_sha256": "x"},
              "seeds": list(SEEDS), "start_time": "t0", "end_time": "t1", "config": {"x": 1}}
    (d / "run_record.json").write_text(json.dumps(record))
    return d


def test_export_writes_into_paper_layout(tmp_path):
    d = _run_dir(tmp_path, "real_experiment", {"inat2018": {"files": {"a": "b"}}})
    written = export([d], tmp_path / "paper")
    names = {p.name for p in written}
    assert "main_table.csv" in names
    path = tmp_path / "paper" / "code" / "results" / "manuscript" / "main_table.csv"
    assert path.read_text().splitlines()[0] == ",".join(COLUMNS["main_table.csv"])
    assert len(read_csv(path)) == 5


def test_export_refuses_synthetic_or_unprovenanced(tmp_path):
    d = _run_dir(tmp_path, "synthetic_smoke_test", {"synthetic": {"synthetic": True}})
    with pytest.raises(ExportRefused):
        export([d], tmp_path / "paper")
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(ExportRefused):
        export([bare], tmp_path / "paper")
