#!/usr/bin/env python
"""Verify downloaded data_cache_ready.tar.gz integrity BEFORE terminating EC2.

Usage on local Windows/Linux PC:
    python scripts/verify_local_archive.py --archive data_cache_ready.tar.gz --extract_dir .
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hierarchical_private_prototype.data.schemas import FeatureCache  # noqa: E402
from hierarchical_private_prototype.data.tree import Tree  # noqa: E402
from hierarchical_private_prototype.experiments.integrity import audit_outputs  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify EC2 archive checksum, FeatureCache arrays, and run records.")
    parser.add_argument("--archive", type=str, default="data_cache_ready.tar.gz")
    parser.add_argument("--sha_file", type=str, default="", help="Optional .sha256 file path (auto-detected if omitted)")
    parser.add_argument("--extract_dir", type=str, default=".")
    parser.add_argument("--skip_extract", action="store_true")
    args = parser.parse_args(argv)

    arch = Path(args.archive)
    if not arch.exists():
        print(f"[FAIL] Archive not found: {arch}")
        return 1

    sha_path = Path(args.sha_file) if args.sha_file else Path(f"{arch}.sha256")
    actual_sha = sha256_file(arch)
    print(f"[INFO] Computed SHA-256: {actual_sha}")
    if sha_path.exists():
        expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
        if actual_sha.lower() != expected_sha.lower():
            print(f"[FAIL] SHA-256 MISMATCH! Expected {expected_sha}, got {actual_sha}")
            print("       DO NOT TERMINATE EC2 YET -- re-download the archive!")
            return 1
        print("[PASS] SHA-256 checksum matches EC2 archive 100%.")
    else:
        print("[WARN] No .sha256 file found alongside archive; verifying tar contents directly.")

    out_dir = Path(args.extract_dir)
    if not args.skip_extract:
        print(f"[INFO] Extracting {arch} into {out_dir.resolve()} ...")
        with tarfile.open(arch, "r:gz") as tf:
            tf.extractall(out_dir, filter="data")
        print("[PASS] Archive extracted cleanly.")

    feature_root = out_dir / "data" / "features"
    if not feature_root.exists():
        print(f"[FAIL] Missing {feature_root}")
        return 1

    cache_dirs = sorted(p.parent for p in feature_root.rglob("manifest.json"))
    if not cache_dirs:
        print(f"[FAIL] No FeatureCache directories (with manifest.json) found under {feature_root}!")
        return 1

    print(f"\n=== Verifying {len(cache_dirs)} cached feature sets ===")
    for cdir in cache_dirs:
        cache = FeatureCache.load(cdir, mmap=True)
        tree = Tree.from_paths(cache.class_paths)
        rel = cdir.relative_to(feature_root).as_posix()
        print(
            f"  [OK] {rel:30s} | enc={cache.encoder:12s} | "
            f"train={cache.x_train.shape} | cal={cache.x_cal.shape} | test={cache.x_test.shape} | "
            f"leaves={tree.n_leaves} | depth={tree.height}"
        )

    outputs_dir = out_dir / "outputs"
    if outputs_dir.exists():
        problems = audit_outputs(outputs_dir)
        if problems:
            print("\n[FAIL] Output provenance audit found problems:")
            for prob in problems:
                print(f"  - {prob}")
            return 1
        runs = sorted(p.parent.name for p in outputs_dir.rglob("run_record.json"))
        print(f"\n=== Verified {len(runs)} run directories ===")
        for r in runs:
            rec = json.loads((outputs_dir / r / "run_record.json").read_text(encoding="utf-8"))
            print(f"  [OK] {r:32s} | result_type={rec.get('result_type')}")

    print("\n============================================================")
    print("ALL CHECKS PASSED! SAFE TO BACKUP TO GOOGLE DRIVE & TERMINATE EC2.")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
