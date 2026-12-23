"""Fails if any file under outputs/ lacks a run record, if a real_experiment lacks provenance, or if
paper-facing code/configs hard-code result values."""
import json
import re

from hierarchical_private_prototype.experiments.integrity import audit_outputs


def test_repository_outputs_are_clean(root_dir):
    problems = audit_outputs(root_dir / "outputs")
    assert problems == [], problems


def test_audit_flags_missing_record_and_fake_real(tmp_path):
    (tmp_path / "loose.csv").write_text("a\n1\n")
    run = tmp_path / "run1"
    run.mkdir()
    (run / "main.csv").write_text("x\n1\n")
    fake = tmp_path / "run2"
    fake.mkdir()
    (fake / "run_record.json").write_text(json.dumps({"result_type": "real_experiment", "datasets": {}}))
    syn = tmp_path / "run3"
    syn.mkdir()
    (syn / "run_record.json").write_text(json.dumps({"result_type": "synthetic_smoke_test"}))
    (syn / "main.csv").write_text("method,leaf\nhpp,0.9\n")
    (syn / "plot.png").write_bytes(b"\x89PNG")
    problems = "\n".join(audit_outputs(tmp_path))
    assert "loose.csv" in problems and "run1/main.csv: no run record" in problems
    assert "claims" in problems or "no dataset identities" in problems
    assert "run3/main.csv: synthetic CSV without the synthetic label" in problems
    assert "run3/plot.png" in problems


def test_demo_outputs_pass_audit(tmp_path):
    import yaml

    from hierarchical_private_prototype.cli import main

    from .conftest import tiny_config

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(tiny_config(seeds=[11], methods=["hpp", "flat_pdc"])))
    main(["demo", "--config", str(cfg), "--out", str(tmp_path / "out")])
    main(["verify-theory", "--quick", "--out", str(tmp_path / "out" / "theory_checks")])
    assert audit_outputs(tmp_path / "out") == []


RESULT_KEYS = re.compile(r"^\s*(accuracy|leaf_accuracy|few_shot|ece|hier_accuracy|tpr|auc)\s*:\s*[0-9.]+", re.M)


def test_configs_contain_no_result_values(root_dir):
    for path in (root_dir / "configs").rglob("*.yaml"):
        assert not RESULT_KEYS.search(path.read_text()), path


def test_exporter_has_no_hardcoded_numbers(root_dir):
    text = (root_dir / "src/hierarchical_private_prototype/experiments/export_paper_data.py").read_text()
    # numbers allowed: design constants (epsilons, seeds, alphas, shares, formatting digits)
    assert "0.0" not in re.sub(r"(0\.01|0\.05|0\.10|0\.20|0\.40|0\.5|0\.2|0\.4|0\.6|0\.8|1\.0|2\.0|4\.0|8\.0)", "", text)
