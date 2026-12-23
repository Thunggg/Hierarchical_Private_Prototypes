import json
import subprocess
import sys

import yaml

from hierarchical_private_prototype.cli import build_parser, main
from hierarchical_private_prototype.utils.io import load_config, read_csv, read_json

from .conftest import tiny_config


def test_help_runs(root_dir):
    out = subprocess.run([sys.executable, "-m", "hierarchical_private_prototype.cli", "--help"], capture_output=True,
                         text=True, cwd=root_dir, check=True)
    for cmd in ("demo", "run", "verify-theory", "export", "prepare-data", "extract", "plots"):
        assert cmd in out.stdout


def test_parser_subcommands():
    args = build_parser().parse_args(["run", "--config", "x.yaml", "--stage", "evaluate", "--run-dir", "d"])
    assert args.stage == "evaluate"


def test_demo_on_tiny_config(tmp_path):
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_config()))
    assert main(["demo", "--config", str(cfg_path), "--out", str(tmp_path / "out"), "--run-id", "t1"]) == 0
    run = tmp_path / "out" / "t1"
    record = read_json(run / "run_record.json")
    assert record["result_type"] == "synthetic_smoke_test"
    rows = read_csv(run / "main.csv")
    assert {r["method"] for r in rows} == {"hpp", "flat_noisy", "flat_pdc", "flat_matched", "hier_uncorrected", "dp_sgd"}
    assert (run / "main.csv").read_text().startswith("# synthetic smoke-test output, not a paper result")
    assert any(p.name.startswith("synthetic_smoke_test__") for p in (run / "plots").iterdir())


def test_runner_shares_backoff_mode_between_hpp_and_flat_matched(tmp_path):
    cfg_path = tmp_path / "modes.yaml"
    for mode in ("calibrated", "certified"):
        cfg = tiny_config(seeds=[11], methods=["hpp", "flat_matched"], backoff_mode=mode, gap_diagnostics=False)
        cfg_path.write_text(yaml.safe_dump(cfg))
        assert main(["run", "--config", str(cfg_path), "--stage", "run", "--out", str(tmp_path),
                     "--run-id", f"m_{mode}"]) == 0
        rows = read_csv(tmp_path / f"m_{mode}" / "main.csv")
        assert {r["backoff_mode"] for r in rows} == {mode}
        assert len(rows) == 2
        if mode == "certified":
            assert all(str(r["leaf_frontier_blocked"]) == "True" for r in rows)
            assert all(float(r["coverage"]) == 0.0 for r in rows)
        else:
            assert any(float(r["coverage"]) > 0.0 for r in rows)
            assert any("unresolved_leaf_fraction" in r for r in rows)


def test_run_stages_and_suites(tmp_path):
    for suite, extra in (("allocation", {"leaf_shares": [0.4, 0.8]}),
                         ("calibration", {"alphas": [0.1, 0.4], "tree_stress": ["original", "padding_control"]})):
        cfg_path = tmp_path / f"{suite}.yaml"
        cfg_path.write_text(yaml.safe_dump(tiny_config(suite=suite, seeds=[11], gap_diagnostics=False, **extra)))
        assert main(["run", "--config", str(cfg_path), "--stage", "prepare", "--out", str(tmp_path / "o")]) == 0
        assert main(["run", "--config", str(cfg_path), "--stage", "run", "--out", str(tmp_path / "o"),
                     "--run-id", suite]) == 0
        assert main(["run", "--config", str(cfg_path), "--stage", "evaluate", "--out", str(tmp_path / "o"),
                     "--run-dir", str(tmp_path / "o" / suite)]) == 0
        rows = read_csv(tmp_path / "o" / suite / f"{suite}.csv")
        assert rows
        if suite == "calibration":
            assert {r["subset"] for r in rows} == {"all", "adaptive", "random"}
            assert {r["method"] for r in rows} >= {"hpp", "without_consistency", "without_correction", "without_backoff"}
            assert {r["tree"] for r in rows} == {"original", "padding_control"}
        else:
            assert {"leaf_0.40", "leaf_0.80", "default", "uniform"} <= {r["variant"] for r in rows}


def test_export_refuses_synthetic(tmp_path, capsys):
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_config(methods=["hpp"], seeds=[11])))
    main(["run", "--config", str(cfg_path), "--out", str(tmp_path / "o"), "--run-id", "s"])
    code = main(["export", "--input", str(tmp_path / "o" / "s"), "--paper-dir", str(tmp_path / "paper")])
    assert code == 2 and not (tmp_path / "paper").exists()


def test_real_config_refuses_synthetic_dataset(tmp_path):
    from hierarchical_private_prototype.experiments.run_experiment import load_caches

    cfg = tiny_config()
    cfg["data"] = {"synthetic": False, "root": str(tmp_path)}
    try:
        load_caches(cfg)
    except ValueError as exc:
        assert "reserved" in str(exc)
    else:
        raise AssertionError("expected refusal")


def test_shipped_configs_resolve(root_dir):
    for path in sorted((root_dir / "configs").rglob("*.yaml")):
        cfg = load_config(path)
        if path.parent.name == "ec2":
            continue
        assert cfg["suite"] in {"main", "allocation", "calibration"}, path
        assert cfg["seeds"] and cfg["epsilons"], path
        json.dumps(cfg)
        if "smoke" in path.name or path.name == "synthetic_demo.yaml":
            assert cfg["data"]["synthetic"] is True
        else:
            assert cfg["data"]["synthetic"] is False and cfg["epsilons"] == [0.5, 1, 2, 4, 8], path
