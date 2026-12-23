import yaml

from hierarchical_private_prototype.cli import main

from .conftest import tiny_config


def test_same_config_and_seed_is_bit_identical(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_config(seeds=[11, 29])))
    for rid in ("a", "b"):
        assert main(["run", "--config", str(cfg_path), "--out", str(tmp_path), "--run-id", rid]) == 0
    for name in ("main.csv", "gap_diagnostics.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_different_seed_changes_release(tmp_path):
    for rid, seeds in (("a", [11]), ("b", [29])):
        p = tmp_path / f"{rid}.yaml"
        p.write_text(yaml.safe_dump(tiny_config(seeds=seeds, methods=["hpp"])))
        main(["run", "--config", str(p), "--out", str(tmp_path), "--run-id", rid])
    a = (tmp_path / "a" / "main.csv").read_text().splitlines()[2:]
    b = (tmp_path / "b" / "main.csv").read_text().splitlines()[2:]
    assert a != b


def test_resume_reuses_parts(tmp_path):
    cfg = tiny_config(seeds=[11], methods=["hpp"], resume=True)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    main(["run", "--config", str(p), "--out", str(tmp_path), "--run-id", "r"])
    part = tmp_path / "r" / "parts" / "main__synthetic__original.csv"
    stamp = part.stat().st_mtime_ns
    main(["run", "--config", str(p), "--out", str(tmp_path), "--run-id", "r"])
    assert part.stat().st_mtime_ns == stamp
