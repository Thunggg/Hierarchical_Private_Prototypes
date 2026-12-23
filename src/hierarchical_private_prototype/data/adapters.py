"""Dataset adapters for the three benchmarks of the draft (Table 2).

Each adapter turns locally provisioned, licensed source files into a public
*manifest* (class paths, image lists for train / cal / test, source
checksums). Feature extraction (the only GPU step) then turns a manifest into
a ``FeatureCache`` (see ``methods/feature_extraction.py``).

Nothing here downloads data. ``CIFAR100Adapter`` accepts ``download=True``
only when the caller passes it explicitly (``--download``); it is off by
default and never used in tests.

Ported from the drafting scaffold ``paper/code/prepare.py`` with the same
hash namespaces, so manifests match those used while drafting.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..utils.io import file_sha256
from .schemas import FeatureCache
from .splits import (
    AIRCRAFT_VAL_NAMESPACE,
    CIFAR_INDEX_NAMESPACE,
    CIFAR_VAL_NAMESPACE,
    INAT_SPECIES_NAMESPACE,
    INAT_VAL_NAMESPACE,
    cifar_tail_targets,
    hash_select,
    keyed,
    split_per_class,
)

# CIFAR-100 official fine-to-coarse mapping (20 superclasses), index = fine label.
CIFAR100_FINE_TO_COARSE = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
]
INAT_RANKS = ("kingdom", "phylum", "class", "order", "family", "genus")


@dataclass
class Manifest:
    dataset: str
    class_paths: list[list[str]]
    splits: dict[str, list[dict[str, Any]]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.splits.items()}

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.dataset}.json"
        data = {"dataset": self.dataset, "class_paths": self.class_paths, "splits": self.splits,
                "metadata": self.metadata, "counts": self.counts}
        path.write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> Manifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["dataset"], data["class_paths"], data["splits"], data.get("metadata", {}))


class DatasetAdapter(ABC):
    """Builds a manifest from a locally provisioned ``data.root``."""

    name: str

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @abstractmethod
    def build_manifest(self) -> Manifest:
        ...

    def check_present(self, *paths: Path) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{self.name}: required files are not provisioned: {missing}. "
                "See docs/data_format.md; this repository never downloads licensed data.")


class INat2018Adapter(DatasetAdapter):
    """Fixed 1,024-species subset of iNaturalist 2018 chosen by public hash of category IDs."""

    name = "inat2018"

    def __init__(self, root: str | Path, train_json: str | Path, val_json: str | Path, species: int = 1024):
        super().__init__(root)
        self.train_json, self.val_json, self.species = Path(train_json), Path(val_json), species

    @staticmethod
    def _rows(document: dict[str, Any], labels: dict[int, int], root: Path) -> list[dict[str, Any]]:
        images = {image["id"]: image["file_name"] for image in document["images"]}
        rows, seen = [], set()
        for annotation in document["annotations"]:
            label = int(annotation["category_id"])
            if label not in labels:
                continue
            image = annotation["image_id"]
            if image in seen:
                raise ValueError(f"duplicate labelled image: {image}")
            seen.add(image)
            rows.append({"path": str(root / images[image]), "label": labels[label], "id": f"inat:{image}"})
        return rows

    def build_manifest(self) -> Manifest:
        self.check_present(self.train_json, self.val_json)
        train = json.loads(self.train_json.read_text(encoding="utf-8"))
        val = json.loads(self.val_json.read_text(encoding="utf-8"))
        categories = {int(c["id"]): c for c in train["categories"]}
        selected = hash_select(categories, self.species, INAT_SPECIES_NAMESPACE)
        ids = {cat: i for i, cat in enumerate(selected)}
        # Qualify every rank name by its parent path so shared names stay distinct.
        paths = [[f"{rank}:{categories[c][rank]}" for rank in INAT_RANKS if categories[c].get(rank)]
                 + [f"species:{c}"] for c in selected]
        root = self.root.resolve()
        cal, test = split_per_class(self._rows(val, ids, root), INAT_VAL_NAMESPACE)
        return Manifest(self.name, paths, {"train": self._rows(train, ids, root), "cal": cal, "test": test},
                        {"train_sha256": file_sha256(self.train_json), "val_sha256": file_sha256(self.val_json),
                         "species_ids": selected})


def wordnet_tree_paths(synsets: list[str]) -> list[list[str]]:
    """Reduce WordNet's hypernym DAG to a deterministic tree (Appendix B).

    Shortest root path with lexicographic synset names as tie-breakers, plus a
    distinct class terminal even when one benchmark synset is another's ancestor.
    Requires ``nltk`` with the WordNet 3.0 corpus installed locally.
    """
    from nltk.corpus import wordnet as wn  # optional extra: .[data]

    paths = []
    for sid in synsets:
        if len(sid) != 9 or not sid.startswith("n") or not sid[1:].isdigit():
            raise ValueError(f"not a WordNet noun synset ID: {sid}")
        synset = wn.synset_from_pos_and_offset("n", int(sid[1:]))
        shortest = min(synset.hypernym_paths(), key=lambda p: (len(p), tuple(s.name() for s in p)))
        path = [f"n{node.offset():08d}" for node in shortest]
        if path and path[0] == "n00001740":  # drop the common 'entity' root
            path = path[1:]
        paths.append(path + [f"class:{sid}"])
    return paths


class ImageNetLTAdapter(DatasetAdapter):
    """ImageNet-LT official long-tail lists with a WordNet tree."""

    name = "imagenet_lt"

    def __init__(self, root: str | Path, train_list: str | Path, val_list: str | Path,
                 test_list: str | Path, synsets: str | Path):
        super().__init__(root)
        self.files = {"train": Path(train_list), "cal": Path(val_list), "test": Path(test_list)}
        self.synsets = Path(synsets)

    def _parse(self, path: Path, n_classes: int) -> list[dict[str, Any]]:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            name, index = line.rsplit(maxsplit=1)
            label = int(index)
            if not 0 <= label < n_classes:
                raise ValueError(f"{path}: class index outside the mapping: {label}")
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"{path}: paths must be relative to the licensed image root")
            rows.append({"path": str(self.root.resolve() / rel), "label": label, "id": rel.name})
        return rows

    def build_manifest(self, paths: list[list[str]] | None = None) -> Manifest:
        self.check_present(self.synsets, *self.files.values())
        synsets = [ln.split()[0] for ln in self.synsets.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(synsets) != 1000 or len(set(synsets)) != 1000:
            raise ValueError("expected the official 1000-class synset order")
        class_paths = paths if paths is not None else wordnet_tree_paths(synsets)
        splits = {name: self._parse(p, len(synsets)) for name, p in self.files.items()}
        # Keep calibration untouched and remove calibration images from test (recorded counts).
        used = {row["id"] for row in splits["cal"]}
        splits["test"] = [row for row in splits["test"] if row["id"] not in used]
        meta = {f"{k}_sha256": file_sha256(p) for k, p in (self.files | {"synsets": self.synsets}).items()}
        return Manifest(self.name, class_paths, splits, meta)


class CIFAR100Adapter(DatasetAdapter):
    """CIFAR-100 with 20 superclasses and a fixed 100-fold training tail."""

    name = "cifar100"

    def __init__(self, root: str | Path, pixel_dir: str | Path, download: bool = False):
        super().__init__(root)
        self.pixel_dir, self.download = Path(pixel_dir), download

    def build_manifest(self) -> Manifest:
        from PIL import Image  # optional extra: .[data]
        from torchvision.datasets import CIFAR100  # optional extra: .[gpu]

        training = CIFAR100(str(self.root), train=True, download=self.download)
        testing = CIFAR100(str(self.root), train=False, download=self.download)
        paths = [[f"superclass:{CIFAR100_FINE_TO_COARSE[c]}", f"fine:{name}"]
                 for c, name in enumerate(training.classes)]
        target = cifar_tail_targets()
        self.pixel_dir.mkdir(parents=True, exist_ok=True)

        def materialize(data: Any, indices: Any, split: str) -> list[dict[str, Any]]:
            rows = []
            for i in indices:
                filename = self.pixel_dir / f"{split}_{i:05}.png"
                if not filename.exists():
                    Image.fromarray(data.data[i]).save(filename)
                rows.append({"path": str(filename), "label": int(data.targets[i]), "id": f"{split}:{i}"})
            return rows

        labels = np.asarray(training.targets)
        chosen: list[int] = []
        for label, count in target.items():
            members = np.flatnonzero(labels == label)
            chosen.extend(sorted(members.tolist(), key=lambda i: keyed(i, CIFAR_INDEX_NAMESPACE))[:count])
        cal, test = split_per_class(materialize(testing, range(len(testing)), "test"), CIFAR_VAL_NAMESPACE)
        return Manifest(self.name, paths, {"train": materialize(training, chosen, "train"), "cal": cal,
                                           "test": test}, {"tail_ratio": 100, "head": 500})


class FGVCAircraftAdapter(DatasetAdapter):
    """FGVC-Aircraft 3-level hierarchy: manufacturer -> family -> variant (100 variants)."""

    name = "fgvc_aircraft"

    def __init__(self, root: str | Path, download: bool = False):
        super().__init__(root)
        self.download = download

    def _data_dir(self) -> Path:
        nested = self.root / "fgvc-aircraft-2013b" / "data"
        if (nested / "variants.txt").is_file():
            return nested
        if (self.root / "variants.txt").is_file():
            return self.root
        if self.download:
            from torchvision.datasets import FGVCAircraft  # optional extra: .[gpu]

            FGVCAircraft(str(self.root), split="trainval", annotation_level="variant", download=True)
            if (nested / "variants.txt").is_file():
                return nested
        raise FileNotFoundError(
            f"{self.name}: could not find fgvc-aircraft-2013b/data/variants.txt under {self.root}. "
            "Pass --download or place the official FGVC-Aircraft archive there.")

    @staticmethod
    def _read_image_labels(path: Path) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            image_id, label = line.split(" ", 1)
            rows.append((image_id.strip(), label.strip()))
        return rows

    def build_manifest(self) -> Manifest:
        data_dir = self._data_dir()
        required = (
            data_dir / "variants.txt",
            data_dir / "images_variant_trainval.txt",
            data_dir / "images_family_trainval.txt",
            data_dir / "images_manufacturer_trainval.txt",
            data_dir / "images_variant_test.txt",
        )
        self.check_present(*required)
        variants = [ln.strip() for ln in (data_dir / "variants.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        variant_to_idx = {name: i for i, name in enumerate(variants)}
        train_var = self._read_image_labels(data_dir / "images_variant_trainval.txt")
        fam_by_id = dict(self._read_image_labels(data_dir / "images_family_trainval.txt"))
        man_by_id = dict(self._read_image_labels(data_dir / "images_manufacturer_trainval.txt"))
        test_var = self._read_image_labels(data_dir / "images_variant_test.txt")

        ancestors: dict[str, tuple[str, str]] = {}
        for img_id, var in train_var:
            if var not in ancestors:
                ancestors[var] = (man_by_id[img_id], fam_by_id[img_id])
        if len(ancestors) != len(variants):
            missing = [v for v in variants if v not in ancestors]
            raise ValueError(f"{self.name}: missing manufacturer/family mapping for variants: {missing[:5]}")

        class_paths = [
            [f"manufacturer:{ancestors[v][0]}", f"family:{ancestors[v][1]}", f"variant:{v}"]
            for v in variants
        ]
        images_dir = data_dir / "images"

        def to_rows(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
            return [
                {"path": str((images_dir / f"{img_id}.jpg").resolve()), "label": variant_to_idx[var], "id": f"aircraft:{img_id}"}
                for img_id, var in pairs
            ]

        cal, test = split_per_class(to_rows(test_var), AIRCRAFT_VAL_NAMESPACE)
        meta = {
            "variants_sha256": file_sha256(data_dir / "variants.txt"),
            "trainval_sha256": file_sha256(data_dir / "images_variant_trainval.txt"),
            "test_sha256": file_sha256(data_dir / "images_variant_test.txt"),
        }
        return Manifest(self.name, class_paths, {"train": to_rows(train_var), "cal": cal, "test": test}, meta)


class FeatureCacheAdapter:
    """Loads an extracted feature cache from ``data.root/<dataset>``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def load(self, dataset: str) -> FeatureCache:
        directory = self.root / dataset
        if not (directory / "manifest.json").is_file():
            raise FileNotFoundError(
                f"feature cache for {dataset!r} not found at {directory}. Build it on EC2 with "
                "`hpp prepare-data` and `hpp extract` (docs/ec2_experiment_guide.md).")
        return FeatureCache.load(directory)


ADAPTERS = {
    "inat2018": INat2018Adapter,
    "imagenet_lt": ImageNetLTAdapter,
    "cifar100": CIFAR100Adapter,
    "fgvc_aircraft": FGVCAircraftAdapter,
}
