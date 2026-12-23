# EC2 experiment guide

All times below are **planning estimates, not measurements**. Record measured times from the `*_seconds` columns and `extract_seconds`.

## 1. Instance and environment

- Feature extraction (only GPU step): a single 24 GB GPU instance is ample for ViT-B encoders (suggestion: g5.2xlarge, NVIDIA A10G 24 GB, 8 vCPU, 32 GB RAM). The draft's own setting was one 32 GB RTX 5000 Ada with 41 GB host RAM.
- Everything else is CPU: the same instance, or a compute instance such as c6i.4xlarge (16 vCPU, 32 GB).
- Disk: iNaturalist 2018 source archive is about 120 GB plus ImageNet (about 150 GB); feature caches are a few GB.

```bash
git clone <anonymous artifact> hpp && cd hpp
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-gpu.txt && pip install -e .[dev]
export OPENBLAS_NUM_THREADS=8
export HF_HOME=/data/hf            # model cache; set HF_HUB_OFFLINE=1 after the first download
python -m nltk.downloader -d /data/nltk wordnet && export NLTK_DATA=/data/nltk
pytest -q                          # must pass before any real run
```

No API keys are needed. If a private Hugging Face mirror is used, provide `HF_TOKEN` as an environment variable; never store it in the repository.

## 2. Provision data by hand (licences in `docs/data_format.md`)

| Dataset | What to place | Where |
|---|---|---|
| iNaturalist 2018 | `train2018.json`, `val2018.json`, extracted images | `/data/inat2018` |
| ImageNet-LT | ILSVRC-2012 images, `ImageNet_LT_{train,val,test}.txt`, synsets in class order | `/data/ILSVRC2012`, `/data/imagenet_lt_splits` |
| CIFAR-100 | Python release | `/data/cifar100` |

## 3. Manifests and features

```bash
hpp prepare-data inat2018 --root /data/inat2018 --train /data/inat2018/train2018.json --val /data/inat2018/val2018.json --out /data/hpp/manifests
hpp prepare-data imagenet_lt --root /data/ILSVRC2012 --train /data/imagenet_lt_splits/ImageNet_LT_train.txt \
    --val /data/imagenet_lt_splits/ImageNet_LT_val.txt --test /data/imagenet_lt_splits/ImageNet_LT_test.txt \
    --synsets /data/imagenet_lt_splits/synsets.txt --out /data/hpp/manifests
hpp prepare-data cifar100 --root /data/cifar100 --out /data/hpp/manifests
for d in inat2018 imagenet_lt cifar100; do
  hpp extract /data/hpp/manifests/$d.json --out /data/hpp/features/clip --encoder clip
  hpp extract /data/hpp/manifests/$d.json --out /data/hpp/features/dinov2 --encoder dinov2
done
```

Check the recorded counts against Table 2, then pin the logged checkpoint revisions with `--revision` for any rerun.

| Step | GPU memory | Planning time |
|---|---|---|
| iNaturalist extraction, per encoder | < 8 GB at batch 96 | 15-90 min |
| ImageNet-LT extraction, per encoder | < 8 GB | 30-150 min |
| CIFAR-100 extraction, per encoder | < 8 GB | 5-25 min |

## 4. Experiments (CPU)

| Config | Command | Fills | Planning time per encoder |
|---|---|---|---|
| `configs/rq1.yaml` | `make reproduce-rq1` | Table 1, Tables 3-6, Fig. 5 left, gap diagnostics | 0.5-3 h (DP-SGD calibration and probe dominate) |
| `configs/rq2.yaml` | `make reproduce-rq2` | Fig. 5 middle | 0.2-1 h |
| `configs/rq3.yaml` | `make reproduce-rq3` | Fig. 5 right, ablations, tree stress, adaptive queries | 0.5-3 h |
| `configs/sensitivity/dinov2_rq1.yaml` | see `scripts/run_all_ec2.sh` | DINOv2 sensitivity (export with `--encoder dinov2`) | as RQ1 |
| `configs/ablations/*.yaml`, `configs/sensitivity/{alpha_sweep,tree_stress}.yaml` | `hpp run --config <file> --stage run` | subsets of RQ3 for quick reruns | minutes |

Or run everything (resumable, logs in `outputs/logs/`):

```bash
HPP_DATA_CLIP=/data/hpp/features/clip HPP_DATA_DINOV2=/data/hpp/features/dinov2 bash scripts/run_all_ec2.sh
```

Before reading any result, check `leaf_frontier_blocked` and `blocked_levels` in `main.csv` (finding B1).

## 5. Export to the paper

```bash
python scripts/export_for_paper.py --input outputs/real_rq1 outputs/real_rq2 outputs/real_rq3 --paper-dir paper
cd paper && latexmk -pdf main.tex
```

### One-shot EC2 workflow (4 datasets within 350–400 GB EBS)

`scripts/run_one_shot_ec2.sh` processes datasets **sequentially** (`cifar100` → `fgvc_aircraft` → `inat2018` → `imagenet_lt`) so peak disk stays under 350–400 GB: for each dataset it builds the manifest, extracts features for all encoders in `HPP_ENCODERS` (default `"clip dinov2"`, optionally `"clip dinov2 swag"`), validates every `FeatureCache`, and when `HPP_CLEANUP_RAW=1` (default) deletes the bulky raw images before moving to the next dataset (while keeping `data/manifests/*.json` intact).

For `imagenet_lt`, provide credentials via environment or local Kaggle config only (**never store credentials in the repository**):
- `export HF_TOKEN=...` to download `ILSVRC/imagenet-1k` via `huggingface_hub` and OLTR split lists via `scripts/download_imagenet_lt.sh`, **or**
- place `~/.kaggle/kaggle.json` to download `imagenet-object-localization-challenge` via Kaggle.

```bash
bash scripts/setup_ec2.sh
tmux new -s oneshot
# Optional: export HF_TOKEN=... ; export HPP_ENCODERS="clip dinov2"
bash scripts/run_one_shot_ec2.sh 2>&1 | tee oneshot.log
```

The script also runs theory checks, an `OpacusAccountantCheck` cross-check (`outputs/logs/opacus_crosscheck.txt`), RQ1/RQ2/RQ3/sensitivity suites (including `backoff_certified` and `aircraft_rq1`), and packages `data_cache_ready.tar.gz` + `.sha256`.

On Windows, verify integrity before terminating EC2:

```powershell
python scripts/verify_local_archive.py --archive data_cache_ready.tar.gz
```

Copy the run directories (CSVs and run records) next to the paper for the audit trail. For a genuinely private dataset deploy one predeclared release only (App. B).
