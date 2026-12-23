# Data formats

Nothing is downloaded automatically. Every dataset is provisioned by hand under its own terms.

## Feature cache (input of every experiment)

`<data.root>/<dataset>/` with

| File | Content |
|---|---|
| `manifest.json` | `dataset`, `class_paths` (list of name paths, index = class id), `encoder`, `checkpoint`, `revision`, `counts`, `radius`, `source_manifest_sha256`, timing and device |
| `x_train.npy`, `x_cal.npy`, `x_test.npy` | float32, shape (n, d), rows normalised to norm R (1 by default) |
| `y_train.npy`, `y_cal.npy`, `y_test.npy` | int64 class ids in `[0, K)` |

Class paths are root-to-leaf lists of node names; names must be unique along each path and every class must be terminal (a distinct class terminal is added when one class is another's ancestor). Short paths are padded internally.

## Manifests (output of `hpp prepare-data`)

`<out>/<dataset>.json`: `class_paths`, `splits.{train,cal,test}` (rows with `path`, `label`, `id`), `metadata` (source checksums), `counts`.

## Datasets

### iNaturalist 2018 (`inat2018`)
- Needs: `train2018.json`, `val2018.json` and the image archive from the 2018 competition release (noncommercial research and education use, no image redistribution).
- Layout: `--root <dir containing train_val2018/...>` so that `root / file_name` resolves.
- Selection: 1,024 species by public hash of category IDs (namespace `M3-inat-v1`); ranks kingdom to genus plus `species:<id>`; validation split equally per class into calibration and test (namespace `M3-inat-val-v1`).
- Expected counts (Table 2): 54,647 train, 1,024 calibration, 2,048 test. The command records the actual counts.

### ImageNet-LT (`imagenet_lt`)
- Needs: ILSVRC-2012 images under the ImageNet terms, the official ImageNet-LT train/val/test lists (`<relative path> <class index>` per line) and the 1,000 synsets in class-index order (one `nXXXXXXXX` per line), NLTK WordNet 3.0 installed locally (`python -m nltk.downloader wordnet`, run by the user).
- Tree: shortest hypernym path with lexicographic tie-breaks, `entity` root dropped, distinct `class:<synset>` terminal.
- Calibration images are removed from the test list when they overlap; counts are recorded.

### CIFAR-100 (`cifar100`)
- Needs: the CIFAR-100 Python release under `--root` (or `--download`, off by default, if the user accepts the source terms).
- Tree: official fine-to-coarse mapping (20 superclasses).
- Training tail: per-class targets decreasing geometrically from 500 to 5 (total 10,847), classes ordered by public hash; balanced test set split equally into calibration and test.

### FGVC-Aircraft (`fgvc_aircraft`)
- Needs: the `fgvc-aircraft-2013b/data/` files (`variants.txt`, `images_*_trainval.txt`, `images_variant_test.txt`, `images/*.jpg`) under `--root` (or `--download`, off by default).
- Tree: 3-level hierarchy (`manufacturer -> family -> variant`, 100 variants).
- Test split is divided equally per class into calibration and test (`M3-aircraft-val-v1`).

## Run outputs

`outputs/<run_id>/`: `run_record.json`, `<suite>.csv` (one row per dataset, tree, variant, ε, seed, method, α, subset), `gap_diagnostics.csv` (RQ1), `<suite>_aggregate.csv` (mean and SD over seeds), `parts/` (resumable per dataset and tree), `plots/` (previews). Column meanings are in `docs/paper_figure_mapping.md`.

## Paper inputs

Written by `scripts/export_for_paper.py` to `<paper>/code/results/manuscript/` (see `docs/paper_figure_mapping.md`).
