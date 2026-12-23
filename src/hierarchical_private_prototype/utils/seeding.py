"""Deterministic seeding for Python, numpy and (if installed) torch.

Every mechanism draw uses an explicit ``numpy.random.Generator`` derived from
the run seed, so global seeding is only a safety net for third-party code.
"""
from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Seed global RNGs and return a fresh numpy Generator for ``seed``."""
    random.seed(seed)
    np.random.seed(seed % (2**32))  # noqa: NPY002 - safety net for third-party code only
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is an optional extra (feature extraction only)
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def derived_rng(seed: int, *stream: int | str) -> np.random.Generator:
    """Independent generator for a named sub-stream of a run seed.

    ``derived_rng(11, "flat")`` and ``derived_rng(11, "hier")`` are independent
    and reproducible. String labels are hashed stably (not with ``hash``).
    """
    import hashlib

    words = [seed]
    for item in stream:
        if isinstance(item, str):
            words.append(int(hashlib.sha256(item.encode("utf-8")).hexdigest()[:8], 16))
        else:
            words.append(int(item))
    return np.random.default_rng(np.random.SeedSequence(words))
