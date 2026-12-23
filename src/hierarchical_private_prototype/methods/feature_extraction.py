"""Frozen-encoder feature extraction, the only GPU step (draft Section 4 step 1).

Supported encoders
------------------
* ``clip`` (default, paper primary): ``openai/clip-vit-base-patch16`` projected
  image embeddings via ``transformers``.
* ``clip_laion2b`` (alias ``clip_vit_b16``): ``ViT-B-16`` pretrained on
  ``laion2b_s34b_b88k`` via ``open_clip``.
* ``clip_openai`` (alias ``clip_openai_vit_b16``): ``ViT-B-16`` pretrained on
  ``openai`` via ``open_clip``.
* ``dinov2`` (alias ``dinov2_vit_b14``, sensitivity encoder):
  ``facebook/dinov2-base`` CLS token via ``transformers``.
* ``swag`` (alias ``swag_vit_b16``, anchor #23734 App. C encoder):
  ``torchvision.models.vit_b_16`` with ``IMAGENET1K_SWAG_E2E_V1`` weights.

Features are normalised to ``R`` and cached once per encoder as memory-mapped
``FeatureCache`` directories. Requires the optional ``.[gpu]`` extra and is
never run in CPU unit tests.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..data.adapters import Manifest
from ..utils.io import file_sha256
from .features import bound_features

CHECKPOINTS = {
    "clip": "openai/clip-vit-base-patch16",
    "clip_laion2b": "open_clip:ViT-B-16:laion2b_s34b_b88k",
    "clip_openai": "open_clip:ViT-B-16:openai",
    "dinov2": "facebook/dinov2-base",
    "swag": "torchvision:vit_b_16:IMAGENET1K_SWAG_E2E_V1",
}

ENCODER_ALIASES = {
    "clip_hf": "clip",
    "clip_vit_b16": "clip_laion2b",
    "clip_openai_vit_b16": "clip_openai",
    "dinov2_vit_b14": "dinov2",
    "swag_vit_b16": "swag",
}


def canonical_encoder(encoder: str) -> str:
    """Resolve an encoder name or alias to its canonical key in ``CHECKPOINTS``."""
    name = ENCODER_ALIASES.get(encoder, encoder)
    if name not in CHECKPOINTS:
        supported = sorted({*CHECKPOINTS, *ENCODER_ALIASES})
        raise ValueError(f"unsupported encoder {encoder!r}; expected one of {supported}")
    return name


def _load_encoder(encoder: str, revision: str, device: str) -> tuple[Callable[[list[Any]], np.ndarray], str]:
    import torch  # optional extra

    canonical = canonical_encoder(encoder)
    checkpoint = CHECKPOINTS[canonical]

    if canonical in ("clip", "dinov2"):
        from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection

        processor = AutoImageProcessor.from_pretrained(checkpoint, revision=revision)
        constructor: Any = CLIPVisionModelWithProjection if canonical == "clip" else AutoModel
        model = constructor.from_pretrained(checkpoint, revision=revision).eval().to(device)
        model.requires_grad_(False)
        resolved_rev = getattr(model.config, "_commit_hash", None) or revision

        def encode_hf(images: list[Any]) -> np.ndarray:
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device, non_blocking=True)
            with torch.inference_mode():
                if device.startswith("cuda"):
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    with torch.amp.autocast("cuda", dtype=dtype):
                        output = model(pixel_values=pixels)
                else:
                    output = model(pixel_values=pixels)
            value = output.image_embeds if canonical == "clip" else output.last_hidden_state[:, 0]
            return value.float().cpu().numpy()

        return encode_hf, str(resolved_rev)

    if canonical in ("clip_laion2b", "clip_openai"):
        import open_clip  # optional extra: .[gpu]

        pretrained = "laion2b_s34b_b88k" if canonical == "clip_laion2b" else "openai"
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained=pretrained)
        model = model.eval().to(device)
        model.requires_grad_(False)

        def encode_openclip(images: list[Any]) -> np.ndarray:
            batch = torch.stack([preprocess(img) for img in images]).to(device, non_blocking=True)
            with torch.inference_mode():
                if device.startswith("cuda"):
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    with torch.amp.autocast("cuda", dtype=dtype):
                        feats = model.encode_image(batch)
                else:
                    feats = model.encode_image(batch)
            return feats.float().cpu().numpy()

        return encode_openclip, pretrained

    # canonical == "swag"
    from torchvision.models import ViT_B_16_Weights, vit_b_16  # optional extra: .[gpu]

    weights = ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1
    preprocess = weights.transforms()
    model = vit_b_16(weights=weights)
    model.heads = torch.nn.Identity()
    model = model.eval().to(device)
    model.requires_grad_(False)

    def encode_swag(images: list[Any]) -> np.ndarray:
        batch = torch.stack([preprocess(img) for img in images]).to(device, non_blocking=True)
        with torch.inference_mode():
            if device.startswith("cuda"):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.amp.autocast("cuda", dtype=dtype):
                    feats = model(batch)
            else:
                feats = model(batch)
        return feats.float().cpu().numpy()

    return encode_swag, str(weights)


def extract_features(manifest_path: Path, out_root: Path, encoder: str = "clip", revision: str = "main",
                     device: str = "cuda", batch_size: int = 96, radius: float = 1.0,
                     skip_existing: bool = False) -> Path:
    """Extract L2-bounded frozen features from ``manifest_path`` into ``out_root/<dataset>/``."""
    import torch  # optional extra
    from PIL import Image

    canonical = canonical_encoder(encoder)
    checkpoint = CHECKPOINTS[canonical]
    manifest = Manifest.load(manifest_path)
    destination = out_root / manifest.dataset
    if (destination / "manifest.json").exists():
        if skip_existing:
            return destination
        raise FileExistsError(f"cache already published at {destination}; choose a new output directory")

    start = time.perf_counter()
    encode_fn, resolved_rev = _load_encoder(canonical, revision, device)
    tmp = destination / ".extracting"
    tmp.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for split, rows in manifest.splits.items():
            if not rows:
                raise ValueError(f"empty manifest split {split}")
            features = None
            for i in range(0, len(rows), batch_size):
                images = []
                for row in rows[i:i + batch_size]:
                    with Image.open(row["path"]) as image:
                        images.append(image.convert("RGB"))
                x = bound_features(encode_fn(images), radius).astype(np.float32)
                if features is None:
                    features = np.lib.format.open_memmap(tmp / f"x_{split}.npy", mode="w+", dtype=np.float32,
                                                         shape=(len(rows), x.shape[1]))
                features[i:i + len(x)] = x
            assert features is not None
            features.flush()
            del features
            np.save(tmp / f"y_{split}.npy", np.array([row["label"] for row in rows], dtype=np.int64))
    for file in tmp.glob("*.npy"):
        file.replace(destination / file.name)
    tmp.rmdir()
    meta = {
        "dataset": manifest.dataset, "class_paths": manifest.class_paths, "encoder": canonical,
        "requested_encoder": encoder, "checkpoint": checkpoint, "revision": resolved_rev,
        "source_manifest_sha256": file_sha256(manifest_path), "counts": manifest.counts,
        "radius": radius, "extract_seconds": time.perf_counter() - start,
        "torch_version": torch.__version__, "device": device,
        "device_name": torch.cuda.get_device_name() if device.startswith("cuda") else "CPU",
        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
        "cache_bytes": sum(f.stat().st_size for f in destination.glob("*.npy")),
    }
    (destination / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return destination
