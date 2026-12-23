"""Staging, basename normalization, and verification helpers for ImageNet-LT.

Handles real-world pitfalls when assembling ImageNet-LT from HuggingFace
``ILSVRC/imagenet-1k`` or Kaggle archives:

1. Cross-split OLTR references (e.g. ``val/nXXXXXXXX/nXXXXXXXX_YYYY.JPEG`` in
   ``ImageNet_LT_val.txt`` whose image originates from a training archive).
2. HuggingFace validation suffixes (``ILSVRC2012_val_XXXXXXXX_nYYYYYYYY.JPEG``
   normalized to ``ILSVRC2012_val_XXXXXXXX.JPEG``).
3. Zero-bloat per-archive extraction that moves/hardlinks only needed images
   to every target path in ``ImageNet_LT_{train,val,test}.txt`` and purges
   unused ImageNet files and temporary staging/cache directories immediately.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Literal

SPLIT_FILES = ("ImageNet_LT_train.txt", "ImageNet_LT_val.txt", "ImageNet_LT_test.txt")
SYNSET_RE = re.compile(r"^n\d{8}$")
HF_SUFFIX_RE = re.compile(r"^(.+)_n\d{8}(\.[A-Za-z0-9]+)$", re.IGNORECASE)


def canonical_imagenet_basename(filename: str) -> str:
    """Strip HuggingFace's trailing ``_nYYYYYYYY`` suffix from ImageNet filenames."""
    match = HF_SUFFIX_RE.match(filename)
    if match:
        return f"{match.group(1)}{match.group(2)}"
    return filename


def generate_synsets_from_train_list(train_txt: Path, out_txt: Path) -> list[str]:
    """Derive 0..999 synsets in exact class-index order from ``ImageNet_LT_train.txt``."""
    mapping: dict[int, str] = {}
    for ln in train_txt.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rel_path, idx_str = ln.rsplit(maxsplit=1)
        idx = int(idx_str)
        parts = Path(rel_path).parts
        wnid = next((p for p in parts if SYNSET_RE.match(p)), None)
        if wnid is None:
            stem_prefix = Path(rel_path).name.split("_", 1)[0]
            if SYNSET_RE.match(stem_prefix):
                wnid = stem_prefix
        if wnid is None:
            raise ValueError(f"Could not extract WordNet synset from path: {rel_path}")
        if idx in mapping and mapping[idx] != wnid:
            raise ValueError(f"Inconsistent synset for class {idx}: {mapping[idx]} vs {wnid}")
        mapping[idx] = wnid

    if len(mapping) != 1000 or set(mapping.keys()) != set(range(1000)):
        raise ValueError(f"Expected 1000 classes 0..999, found {len(mapping)}")

    synsets = [mapping[i] for i in range(1000)]
    if len(set(synsets)) != 1000:
        raise ValueError("Duplicate synset IDs found in 0..999 class mapping")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(synsets) + "\n", encoding="utf-8")
    return synsets


def build_needed_by_basename(splits_dir: Path) -> tuple[dict[str, list[Path]], int]:
    """Map every needed image basename to all relative target paths across the 3 split files."""
    by_name: dict[str, list[Path]] = defaultdict(list)
    seen_targets: dict[str, set[Path]] = defaultdict(set)
    total = 0

    for fname in SPLIT_FILES:
        fpath = splits_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing ImageNet-LT split list: {fpath}")
        for ln in fpath.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            rel_str = ln.rsplit(maxsplit=1)[0]
            rel = Path(rel_str)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"{fpath}: relative path expected, got {rel_str!r}")
            total += 1
            canon = canonical_imagenet_basename(rel.name)
            if rel not in seen_targets[canon]:
                seen_targets[canon].add(rel)
                by_name[canon].append(rel)
    return dict(by_name), total


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _place_matched_file(src: Path, imagenet_root: Path, targets: list[Path]) -> int:
    placed = 0
    primary_dst = imagenet_root / targets[0]
    primary_dst.parent.mkdir(parents=True, exist_ok=True)
    if not primary_dst.exists():
        shutil.move(str(src), str(primary_dst))
        placed += 1
    else:
        src.unlink(missing_ok=True)
    for extra in targets[1:]:
        extra_dst = imagenet_root / extra
        if not extra_dst.exists():
            _link_or_copy(primary_dst, extra_dst)
            placed += 1
    return placed


def place_from_directory(
    source_dir: Path,
    imagenet_root: Path,
    needed_by_basename: dict[str, list[Path]],
    purge_unused: bool = True,
) -> tuple[int, int]:
    """Match every file in ``source_dir`` by basename and place at all needed target paths."""
    matched_files = 0
    placed_targets = 0
    expected_abs = {
        (imagenet_root / rel).resolve()
        for targets in needed_by_basename.values()
        for rel in targets
    }

    for fpath in sorted(source_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.resolve() in expected_abs:
            continue
        canon = canonical_imagenet_basename(fpath.name)
        targets = needed_by_basename.get(fpath.name) or needed_by_basename.get(canon)
        if targets:
            matched_files += 1
            placed_targets += _place_matched_file(fpath, imagenet_root, targets)
        elif purge_unused:
            fpath.unlink(missing_ok=True)
    return matched_files, placed_targets


def _safe_extract_tar(archive_path: Path, staging_dir: Path) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    mode: Literal["r:gz", "r:"] = "r:gz" if archive_path.name.endswith((".gz", ".tgz")) else "r:"
    with tarfile.open(archive_path, mode) as tf:
        tf.extractall(staging_dir, filter="data")


def stage_archive_into_root(
    archive_path: Path,
    staging_dir: Path,
    imagenet_root: Path,
    needed_by_basename: dict[str, list[Path]],
) -> tuple[int, int]:
    """Extract one tar/tar.gz archive to ``staging_dir``, keep only needed files, and purge ``staging_dir``."""
    shutil.rmtree(staging_dir, ignore_errors=True)
    try:
        _safe_extract_tar(archive_path, staging_dir)
        return place_from_directory(staging_dir, imagenet_root, needed_by_basename, purge_unused=True)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def download_hf_imagenet1k(
    imagenet_root: Path,
    needed_by_basename: dict[str, list[Path]],
    token: str,
    repo_id: str = "ILSVRC/imagenet-1k",
) -> tuple[int, int]:
    """Download ``ILSVRC/imagenet-1k`` archives one by one with zero-bloat HF cache cleanup."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)

    def _is_tar(name: str) -> bool:
        return name.endswith((".tar.gz", ".tgz", ".tar"))

    resolved_rev = "main"
    train_archives: list[str] = []
    val_archives: list[str] = []
    for rev in ("main", "script"):
        try:
            repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=rev, token=token)
        except Exception:
            continue
        tr = sorted(f for f in repo_files if _is_tar(f) and "train" in Path(f).name.lower())
        va = sorted(f for f in repo_files if _is_tar(f) and "val" in Path(f).name.lower())
        if tr and va:
            resolved_rev = rev
            train_archives, val_archives = tr, va
            break

    if not train_archives or not val_archives:
        raise RuntimeError(f"Expected train and val tar archives in {repo_id} (checked branches 'main' and 'script').")

    print(f"[HF] Using {repo_id}@{resolved_rev}: {len(train_archives)} train + {len(val_archives)} val archive(s)", flush=True)
    total_matched = 0
    total_placed = 0
    tmp_hf_cache = imagenet_root / ".hf_cache_tmp"
    staging_dir = imagenet_root / ".staging_tmp"

    val_missing = sum(
        1
        for targets in needed_by_basename.values()
        for rel in targets
        if "ILSVRC2012_val_" in rel.name and not (imagenet_root / rel).is_file()
    )
    archives_to_fetch = list(train_archives)
    if val_missing > 0:
        archives_to_fetch.extend(val_archives)
    else:
        print("[HF] All ILSVRC2012_val_* targets already staged; skipping val archive download.", flush=True)

    for arc in archives_to_fetch:
        shutil.rmtree(tmp_hf_cache, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        tmp_hf_cache.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[HF] Downloading {arc} ...", flush=True)
            local_arc = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=arc,
                    repo_type="dataset",
                    revision=resolved_rev,
                    token=token,
                    cache_dir=str(tmp_hf_cache),
                )
            )
            matched, placed = stage_archive_into_root(
                local_arc, staging_dir, imagenet_root, needed_by_basename
            )
            local_arc.unlink(missing_ok=True)
            total_matched += matched
            total_placed += placed
            print(f"[HF] Staged {arc}: matched={matched}, placed_targets={placed}", flush=True)
        finally:
            shutil.rmtree(tmp_hf_cache, ignore_errors=True)
            shutil.rmtree(staging_dir, ignore_errors=True)

    return total_matched, total_placed


def verify_splits_resolved(imagenet_root: Path, splits_dir: Path) -> tuple[int, int]:
    """Verify 100% of paths listed in ImageNet-LT train/val/test resolve under ``imagenet_root``."""
    total = 0
    resolved = 0
    missing_examples: list[str] = []
    flat_val_detected = False

    for fname in SPLIT_FILES:
        for ln in (splits_dir / fname).read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            rel = ln.rsplit(maxsplit=1)[0]
            total += 1
            if (imagenet_root / rel).is_file():
                resolved += 1
            else:
                if len(missing_examples) < 10:
                    missing_examples.append(rel)
                if rel.startswith("val/") and (imagenet_root / "val" / Path(rel).name).is_file():
                    flat_val_detected = True

    print(f"[VERIFY] Resolved {resolved}/{total} ImageNet-LT image paths under {imagenet_root}")
    if total == 0 or resolved < total:
        if flat_val_detected:
            print(
                "[ERROR] Detected flat val/*.JPEG files instead of val/<wnid>/*.JPEG.",
                file=sys.stderr,
            )
        print(f"[ERROR] Missing {total - resolved} files. Examples: {missing_examples}", file=sys.stderr)
    return resolved, total


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_syn = sub.add_parser("synsets")
    p_syn.add_argument("--train-txt", type=Path, required=True)
    p_syn.add_argument("--out", type=Path, required=True)

    p_hf = sub.add_parser("hf-download")
    p_hf.add_argument("--imagenet-root", type=Path, required=True)
    p_hf.add_argument("--splits-dir", type=Path, required=True)

    p_org = sub.add_parser("organize")
    p_org.add_argument("--source-dir", type=Path, required=True)
    p_org.add_argument("--imagenet-root", type=Path, required=True)
    p_org.add_argument("--splits-dir", type=Path, required=True)
    p_org.add_argument("--purge-unused", action="store_true")

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--imagenet-root", type=Path, required=True)
    p_ver.add_argument("--splits-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "synsets":
        synsets = generate_synsets_from_train_list(args.train_txt, args.out)
        print(f"[PASS] Wrote {len(synsets)} unique synsets to {args.out}")
        return 0

    needed, _ = build_needed_by_basename(args.splits_dir)
    if args.cmd == "hf-download":
        from huggingface_hub import get_token

        hf_token_file = Path.home() / ".hf_token"
        file_tok = hf_token_file.read_text(encoding="utf-8").strip() if hf_token_file.is_file() else ""
        token = (os.environ.get("HF_TOKEN") or file_tok or get_token() or "").strip()
        if not token:
            print("[ERROR] HF_TOKEN env var, ~/.hf_token, or cached HuggingFace token is required.", file=sys.stderr)
            return 1
        download_hf_imagenet1k(args.imagenet_root, needed, token)
        return 0

    if args.cmd == "organize":
        matched, placed = place_from_directory(
            args.source_dir, args.imagenet_root, needed, purge_unused=args.purge_unused
        )
        print(f"[LAYOUT] Matched {matched} files -> placed {placed} target paths.")
        return 0

    resolved, total = verify_splits_resolved(args.imagenet_root, args.splits_dir)
    return 0 if total > 0 and resolved == total else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
