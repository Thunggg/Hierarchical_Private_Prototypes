#!/usr/bin/env bash
# ==============================================================================
# ONE-SHOT EC2 SCRIPT (integrated with hierarchical_private_prototype)
# Sequentially processes CIFAR-100, FGVC-Aircraft, iNaturalist-2018, and
# ImageNet-LT so peak EBS usage stays within 350-400 GB:
#   prepare-data -> extract ($HPP_ENCODERS) -> verify FeatureCache -> cleanup raw
# Then runs theory checks, Opacus cross-check, GPU-probe RQ1/RQ2/RQ3/sensitivity
# suites, manuscript CSV export, and packages data_cache_ready.tar.gz + .sha256.
#
# Never stores, echoes, or logs HF_TOKEN or Kaggle credentials.
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

RAW_ROOT="${HPP_RAW_ROOT:-data/raw}"
MANIFEST_ROOT="${HPP_MANIFEST_ROOT:-data/manifests}"
FEATURE_ROOT="${HPP_FEATURE_ROOT:-data/features}"
OUT="${HPP_OUT:-outputs}"
BATCH_SIZE="${HPP_BATCH_SIZE:-256}"
HPP_ENCODERS="${HPP_ENCODERS:-clip dinov2}"
HPP_CLEANUP_RAW="${HPP_CLEANUP_RAW:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

read -r -a ENCODERS <<< "$HPP_ENCODERS"
if [ "${#ENCODERS[@]}" -eq 0 ]; then
    echo "[ERROR] HPP_ENCODERS must contain at least one encoder." >&2
    exit 1
fi

mkdir -p "$RAW_ROOT" "$MANIFEST_ROOT" "$FEATURE_ROOT" "$OUT/logs"

has_encoder() {
    local target="$1"
    for e in "${ENCODERS[@]}"; do
        if [ "$e" = "$target" ]; then
            return 0
        fi
    done
    return 1
}

verify_dataset_caches() {
    local ds="$1"
    python - "$FEATURE_ROOT" "$ds" "${ENCODERS[@]}" <<'PY'
import sys
from pathlib import Path
from hierarchical_private_prototype.data.schemas import FeatureCache
from hierarchical_private_prototype.data.tree import Tree

feature_root = Path(sys.argv[1])
ds = sys.argv[2]
encoders = sys.argv[3:]
for enc in encoders:
    cdir = feature_root / enc / ds
    cache = FeatureCache.load(cdir, mmap=True)
    tree = Tree.from_paths(cache.class_paths)
    print(f"  [VERIFIED] {enc}/{ds}: train={cache.x_train.shape} cal={cache.x_cal.shape} test={cache.x_test.shape} leaves={tree.n_leaves}")
PY
}

extract_dataset_encoders() {
    local ds="$1"
    for ENC in "${ENCODERS[@]}"; do
        python -m hierarchical_private_prototype.cli extract "$MANIFEST_ROOT/$ds.json" \
            --out "$FEATURE_ROOT/$ENC" --encoder "$ENC" \
            --batch-size "$BATCH_SIZE" --skip-existing
    done
    verify_dataset_caches "$ds"
}

all_caches_ready() {
    local ds="$1"
    for ENC in "${ENCODERS[@]}"; do
        if [ ! -f "$FEATURE_ROOT/$ENC/$ds/manifest.json" ]; then
            return 1
        fi
    done
    return 0
}

echo "[0/5] Ensuring WordNet corpus is available..."
python -c "import nltk; nltk.download('wordnet', quiet=True)" || true

echo "[1/5] Sequential prepare -> extract -> verify -> cleanup (HPP_ENCODERS='$HPP_ENCODERS', HPP_CLEANUP_RAW=$HPP_CLEANUP_RAW)..."

# --- 1) CIFAR-100 ---
if ! all_caches_ready "cifar100"; then
    if [ ! -f "$MANIFEST_ROOT/cifar100.json" ]; then
        python -m hierarchical_private_prototype.cli prepare-data cifar100 \
            --root "$RAW_ROOT/cifar100" --out "$MANIFEST_ROOT" --download
    fi
    extract_dataset_encoders "cifar100"
else
    verify_dataset_caches "cifar100"
fi
if [ "$HPP_CLEANUP_RAW" = "1" ]; then
    rm -rf "$RAW_ROOT/cifar100" "$MANIFEST_ROOT/cifar100_pixels"
fi

# --- 2) FGVC-Aircraft ---
if ! all_caches_ready "fgvc_aircraft"; then
    if [ ! -f "$MANIFEST_ROOT/fgvc_aircraft.json" ]; then
        python -m hierarchical_private_prototype.cli prepare-data fgvc_aircraft \
            --root "$RAW_ROOT/fgvc_aircraft" --out "$MANIFEST_ROOT" --download
    fi
    extract_dataset_encoders "fgvc_aircraft"
else
    verify_dataset_caches "fgvc_aircraft"
fi
if [ "$HPP_CLEANUP_RAW" = "1" ]; then
    rm -rf "$RAW_ROOT/fgvc_aircraft"
fi

# --- 3) iNaturalist-2018 (freed before downloading ImageNet) ---
if ! all_caches_ready "inat2018"; then
    if [ ! -f "$MANIFEST_ROOT/inat2018.json" ]; then
        if [ ! -f "$RAW_ROOT/inat2018/train2018.json" ]; then
            bash scripts/download_inat2018.sh "$RAW_ROOT/inat2018"
        fi
        python -m hierarchical_private_prototype.cli prepare-data inat2018 \
            --root "$RAW_ROOT/inat2018" \
            --train "$RAW_ROOT/inat2018/train2018.json" \
            --val "$RAW_ROOT/inat2018/val2018.json" \
            --out "$MANIFEST_ROOT"
    fi
    extract_dataset_encoders "inat2018"
else
    verify_dataset_caches "inat2018"
fi
if [ "$HPP_CLEANUP_RAW" = "1" ]; then
    rm -rf "$RAW_ROOT/inat2018"
fi

# --- 4) ImageNet-LT ---
HAS_IMAGENET_LT=0
if all_caches_ready "imagenet_lt"; then
    verify_dataset_caches "imagenet_lt"
    HAS_IMAGENET_LT=1
elif [ -n "${HF_TOKEN:-}" ] || [ -f "$HOME/.hf_token" ] || [ -f "${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}" ] || [ -f "$HOME/.kaggle/kaggle.json" ] || [ -d "$RAW_ROOT/imagenet" ] || [ -f "$MANIFEST_ROOT/imagenet_lt.json" ]; then
    if [ ! -f "$MANIFEST_ROOT/imagenet_lt.json" ]; then
        bash scripts/download_imagenet_lt.sh "$RAW_ROOT/imagenet" "$RAW_ROOT/imagenet_lt"
        python -m hierarchical_private_prototype.cli prepare-data imagenet_lt \
            --root "$RAW_ROOT/imagenet" \
            --train "$RAW_ROOT/imagenet_lt/ImageNet_LT_train.txt" \
            --val "$RAW_ROOT/imagenet_lt/ImageNet_LT_val.txt" \
            --test "$RAW_ROOT/imagenet_lt/ImageNet_LT_test.txt" \
            --synsets "$RAW_ROOT/imagenet_lt/synsets.txt" \
            --out "$MANIFEST_ROOT"
    fi
    extract_dataset_encoders "imagenet_lt"
    HAS_IMAGENET_LT=1
    if [ "$HPP_CLEANUP_RAW" = "1" ]; then
        rm -rf "$RAW_ROOT/imagenet"
    fi
else
    echo "[INFO] Skipping ImageNet-LT (neither HF_TOKEN, ~/.kaggle/kaggle.json, nor $RAW_ROOT/imagenet is present)."
fi

echo "[2/5] Running theory checks and optional Opacus cross-check..."
python -m hierarchical_private_prototype.cli verify-theory --out "$OUT/theory_checks" | tee "$OUT/logs/theory.log"
python - <<'PY' | tee "$OUT/logs/opacus_crosscheck.txt"
from hierarchical_private_prototype.baselines.dp_sgd_probe import noise_multiplier
from hierarchical_private_prototype.baselines.external_wrappers import OpacusAccountantCheck

try:
    op = OpacusAccountantCheck()
    for eps in (0.5, 1.0, 2.0, 4.0, 8.0):
        sig_dp = noise_multiplier(eps, 1e-6, 0.01, 300)
        sig_op = op.noise_multiplier(eps, 1e-6, 0.01, 300)
        print(f"eps={eps}: dp_accounting={sig_dp:.6f}, opacus={sig_op:.6f}, diff={abs(sig_dp - sig_op):.6e}")
except NotImplementedError as exc:
    print(f"Opacus cross-check skipped: {exc}")
PY

echo "[3/5] Running GPU-probe main and sensitivity suites..."
run_suite() {
    local name="$1" cfg="$2" root="$3" ds_json="$4" extra_probe="${5:-}"
    echo "[$(date -u +%FT%TZ)] start $name" | tee -a "$OUT/logs/campaign.log"
    python -m hierarchical_private_prototype.cli run --config "$cfg" --stage prepare --out "$OUT" \
        --override "data={\"synthetic\": false, \"root\": \"$root\"}" \
        --override "datasets=$ds_json" 2>&1 | tee -a "$OUT/logs/$name.log"
    if [ -n "$extra_probe" ]; then
        python -m hierarchical_private_prototype.cli run --config "$cfg" --stage run --out "$OUT" --run-id "real_$name" \
            --override "data={\"synthetic\": false, \"root\": \"$root\"}" \
            --override "datasets=$ds_json" \
            --override 'probe_device="auto"' \
            --override "$extra_probe" 2>&1 | tee -a "$OUT/logs/$name.log"
    else
        python -m hierarchical_private_prototype.cli run --config "$cfg" --stage run --out "$OUT" --run-id "real_$name" \
            --override "data={\"synthetic\": false, \"root\": \"$root\"}" \
            --override "datasets=$ds_json" \
            --override 'probe_device="auto"' 2>&1 | tee -a "$OUT/logs/$name.log"
    fi
    python -m hierarchical_private_prototype.cli run --config "$cfg" --stage evaluate --out "$OUT" \
        --run-dir "$OUT/real_$name" 2>&1 | tee -a "$OUT/logs/$name.log"
}

if [ "$HAS_IMAGENET_LT" -eq 1 ]; then
    CORE_DATASETS='["inat2018", "imagenet_lt", "cifar100"]'
else
    CORE_DATASETS='["inat2018", "cifar100"]'
fi

PRIMARY_ENC="${ENCODERS[0]}"
if has_encoder "clip"; then
    PRIMARY_ENC="clip"
fi

run_suite rq1 configs/rq1.yaml "$FEATURE_ROOT/$PRIMARY_ENC" "$CORE_DATASETS" \
    'methods=["hpp","flat_noisy","flat_pdc","flat_matched","hier_uncorrected","dp_sgd","dp_sgd_la"]'
run_suite rq2 configs/rq2.yaml "$FEATURE_ROOT/$PRIMARY_ENC" "$CORE_DATASETS"
run_suite rq3 configs/rq3.yaml "$FEATURE_ROOT/$PRIMARY_ENC" "$CORE_DATASETS"
run_suite backoff_certified configs/sensitivity/backoff_certified.yaml "$FEATURE_ROOT/$PRIMARY_ENC" '["inat2018","cifar100"]' \
    'methods=["hpp","flat_matched","hier_uncorrected"]'
run_suite aircraft_rq1 configs/sensitivity/fgvc_aircraft_rq1.yaml "$FEATURE_ROOT/$PRIMARY_ENC" '["fgvc_aircraft"]'

if has_encoder "dinov2"; then
    run_suite dinov2_rq1 configs/sensitivity/dinov2_rq1.yaml "$FEATURE_ROOT/dinov2" "$CORE_DATASETS"
fi
if has_encoder "swag"; then
    run_suite swag_rq1 configs/sensitivity/swag_rq1.yaml "$FEATURE_ROOT/swag" "$CORE_DATASETS"
fi

echo "[4/5] Exporting manuscript CSVs..."
python scripts/export_for_paper.py --input "$OUT/real_rq1" "$OUT/real_rq2" "$OUT/real_rq3" --paper-dir paper || true

echo "[5/5] Packaging data_cache_ready.tar.gz + SHA-256..."
TAR_ITEMS=("$MANIFEST_ROOT" "$FEATURE_ROOT" "$OUT")
if [ -d "paper/code/results/manuscript" ]; then
    TAR_ITEMS+=("paper/code/results/manuscript")
fi
if [ -f "oneshot.log" ]; then
    TAR_ITEMS+=("oneshot.log")
fi
tar -czf data_cache_ready.tar.gz "${TAR_ITEMS[@]}"
sha256sum data_cache_ready.tar.gz > data_cache_ready.tar.gz.sha256

echo "============================================================"
echo "ONE-SHOT EC2 RUN COMPLETE!"
ls -lh data_cache_ready.tar.gz data_cache_ready.tar.gz.sha256
cat data_cache_ready.tar.gz.sha256
echo "Verify locally BEFORE terminating EC2:"
echo "  python scripts/verify_local_archive.py --archive data_cache_ready.tar.gz"
