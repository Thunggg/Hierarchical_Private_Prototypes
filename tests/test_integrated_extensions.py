"""Tests for features integrated from icml2027_m3_hpp into hierarchical_private_prototype."""
from __future__ import annotations

import hashlib
import importlib.util
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from hierarchical_private_prototype.baselines.base import get_mechanism
from hierarchical_private_prototype.baselines.dp_sgd_probe import dpsgd_epsilon, noise_multiplier, train_probe
from hierarchical_private_prototype.cli import main
from hierarchical_private_prototype.data.adapters import FGVCAircraftAdapter
from hierarchical_private_prototype.data.imagenet_lt_staging import (
    build_needed_by_basename,
    canonical_imagenet_basename,
    stage_archive_into_root,
    verify_splits_resolved,
)
from hierarchical_private_prototype.data.tree import Tree
from hierarchical_private_prototype.methods.feature_extraction import CHECKPOINTS, canonical_encoder

from .conftest import tiny_config
from .test_baselines import make_ctx


def test_fgvc_aircraft_adapter_builds_three_level_manifest(tmp_path):
    data_dir = tmp_path / "fgvc-aircraft-2013b" / "data"
    data_dir.mkdir(parents=True)
    variants = ["707-320", "737-200", "A320"]
    (data_dir / "variants.txt").write_text("\n".join(variants) + "\n", encoding="utf-8")
    (data_dir / "images_variant_trainval.txt").write_text(
        "img01 707-320\nimg02 737-200\nimg03 A320\n", encoding="utf-8"
    )
    (data_dir / "images_family_trainval.txt").write_text(
        "img01 707\nimg02 737\nimg03 A320\n", encoding="utf-8"
    )
    (data_dir / "images_manufacturer_trainval.txt").write_text(
        "img01 Boeing\nimg02 Boeing\nimg03 Airbus\n", encoding="utf-8"
    )
    (data_dir / "images_variant_test.txt").write_text(
        "t01 707-320\nt02 707-320\nt03 737-200\nt04 737-200\nt05 A320\nt06 A320\n",
        encoding="utf-8",
    )

    manifest = FGVCAircraftAdapter(tmp_path).build_manifest()
    assert manifest.dataset == "fgvc_aircraft"
    assert manifest.counts == {"train": 3, "cal": 3, "test": 3}
    assert manifest.class_paths[0] == ["manufacturer:Boeing", "family:707", "variant:707-320"]
    tree = Tree.from_paths(manifest.class_paths)
    assert tree.height == 3 and tree.n_leaves == 3


def test_encoder_aliases_and_checkpoints():
    assert canonical_encoder("clip") == "clip"
    assert canonical_encoder("clip_vit_b16") == "clip_laion2b"
    assert canonical_encoder("clip_openai_vit_b16") == "clip_openai"
    assert canonical_encoder("dinov2_vit_b14") == "dinov2"
    assert canonical_encoder("swag_vit_b16") == "swag"
    assert set(CHECKPOINTS) == {"clip", "clip_laion2b", "clip_openai", "dinov2", "swag"}
    with pytest.raises(ValueError):
        canonical_encoder("unknown_encoder")


def test_dp_sgd_la_runs_and_composes_extra_rho(synthetic):
    cache, truth = synthetic
    ctx = make_ctx(cache, truth.tree, epsilon=8.0)
    out = get_mechanism("dp_sgd_la").run(ctx)
    assert len(out.test.emitted) == len(cache.y_test)
    assert np.isin(out.test.emitted, truth.tree.leaf_nodes).all()
    assert out.info["probe_extra_rho"] > 0.0
    assert out.info["probe_epsilon_accountant"] <= ctx.epsilon + 1e-6

    sigma = noise_multiplier(4.0, 1e-6, 0.05, 10, extra_rho=0.1)
    assert dpsgd_epsilon(sigma, 0.05, 10, 1e-6, extra_rho=0.1) <= 4.0 + 1e-6
    w = train_probe(cache.x_train, cache.y_train, truth.tree.n_leaves, sigma=0.0,
                    rng=np.random.default_rng(1), sample_rate=0.5, steps=50, momentum=0.9)
    assert w.shape == (cache.dim + 1, truth.tree.n_leaves)


def test_verify_local_archive_roundtrip(tmp_path, root_dir, synthetic):
    cache, _ = synthetic
    stage = tmp_path / "stage"
    cache_dir = stage / "data" / "features" / "clip" / "synthetic_ds"
    cache.save(cache_dir)

    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_config(seeds=[11], methods=["hpp"])))
    assert main(["demo", "--config", str(cfg_path), "--out", str(stage / "outputs"), "--run-id", "syn1"]) == 0

    archive = tmp_path / "data_cache_ready.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(stage / "data", arcname="data")
        tf.add(stage / "outputs", arcname="outputs")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(f"{archive}.sha256").write_text(f"{digest}  data_cache_ready.tar.gz\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("verify_local_archive", root_dir / "scripts" / "verify_local_archive.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    extract_dir = tmp_path / "extracted"
    assert mod.main(["--archive", str(archive), "--extract_dir", str(extract_dir)]) == 0

    Path(f"{archive}.sha256").write_text("0" * 64 + "  data_cache_ready.tar.gz\n", encoding="utf-8")
    assert mod.main(["--archive", str(archive), "--extract_dir", str(extract_dir), "--skip_extract"]) == 1


def _make_tar_gz(archive_path: Path, entries: dict[str, bytes]) -> None:
    import io

    with tarfile.open(archive_path, "w:gz") as tf:
        for rel_name, payload in entries.items():
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))


def test_imagenet_lt_staging_handles_hf_val_suffixes_and_cross_split_paths(tmp_path):
    assert canonical_imagenet_basename("ILSVRC2012_val_00009379_n01440764.JPEG") == "ILSVRC2012_val_00009379.JPEG"
    assert canonical_imagenet_basename("n01440764_10026_n01440764.JPEG") == "n01440764_10026.JPEG"
    assert canonical_imagenet_basename("n01440764_10026.JPEG") == "n01440764_10026.JPEG"

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "ImageNet_LT_train.txt").write_text(
        "train/n01440764/n01440764_10026.JPEG 0\n"
        "train/n01440764/n01440764_10029.JPEG 0\n",
        encoding="utf-8",
    )
    (splits_dir / "ImageNet_LT_val.txt").write_text(
        "val/n01440764/n01440764_10029.JPEG 0\n"
        "val/n01440764/ILSVRC2012_val_00009379.JPEG 0\n",
        encoding="utf-8",
    )
    (splits_dir / "ImageNet_LT_test.txt").write_text(
        "test/n01440764/ILSVRC2012_val_00009380.JPEG 0\n",
        encoding="utf-8",
    )

    train_tar = tmp_path / "train_images_0.tar.gz"
    val_tar = tmp_path / "val_images.tar.gz"
    _make_tar_gz(
        train_tar,
        {
            "n01440764_10026_n01440764.JPEG": b"train-10026",
            "n01440764_10029_n01440764.JPEG": b"train-10029",
            "n99999999_unused_n99999999.JPEG": b"unused-train",
        },
    )
    _make_tar_gz(
        val_tar,
        {
            "ILSVRC2012_val_00009379_n01440764.JPEG": b"val-9379",
            "ILSVRC2012_val_00009380_n01440764.JPEG": b"val-9380",
            "ILSVRC2012_val_00009999_n99999999.JPEG": b"unused-val",
        },
    )

    imagenet_root = tmp_path / "imagenet"
    staging_dir = imagenet_root / ".staging_tmp"
    needed, total = build_needed_by_basename(splits_dir)
    assert total == 5

    stage_archive_into_root(train_tar, staging_dir, imagenet_root, needed)
    assert not staging_dir.exists()
    stage_archive_into_root(val_tar, staging_dir, imagenet_root, needed)
    assert not staging_dir.exists()

    resolved, verified_total = verify_splits_resolved(imagenet_root, splits_dir)
    assert resolved == 5 and verified_total == 5
    assert (imagenet_root / "val" / "n01440764" / "n01440764_10029.JPEG").read_bytes() == b"train-10029"
    assert (imagenet_root / "val" / "n01440764" / "ILSVRC2012_val_00009379.JPEG").read_bytes() == b"val-9379"
    assert (imagenet_root / "test" / "n01440764" / "ILSVRC2012_val_00009380.JPEG").read_bytes() == b"val-9380"
    assert not list(imagenet_root.rglob("*unused*"))
