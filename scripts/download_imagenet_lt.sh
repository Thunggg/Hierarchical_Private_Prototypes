#!/usr/bin/env bash
# Download ImageNet-LT split lists (OLTR) and ILSVRC-2012 images (via HF_TOKEN or ~/.kaggle/kaggle.json),
# generate 0..999 synsets.txt if missing, stage only needed ImageNet-LT images to exact target paths
# (handling OLTR cross-split paths and HuggingFace _nXXXXXXXX val suffixes), and verify 100% resolution.
# Never stores, prints, or logs HF_TOKEN or Kaggle credentials.
set -euo pipefail

IMAGENET_ROOT="${1:-${HPP_IMAGENET_ROOT:-data/raw/imagenet}}"
SPLITS_DIR="${2:-${HPP_IMAGENET_LT_SPLITS:-data/raw/imagenet_lt}}"

mkdir -p "$IMAGENET_ROOT" "$SPLITS_DIR"

MIRROR_BASES=(
    "https://raw.githubusercontent.com/facebookresearch/classifier-balancing/main/data/ImageNet_LT"
    "https://raw.githubusercontent.com/jiawei-ren/BalancedMetaSoftmax-Classification/main/data/ImageNet_LT"
    "https://raw.githubusercontent.com/scongl/DirMixE/main/data_txt/ImageNet_LT"
)
for fname in ImageNet_LT_train.txt ImageNet_LT_val.txt ImageNet_LT_test.txt; do
    dest="$SPLITS_DIR/$fname"
    if [ ! -s "$dest" ]; then
        downloaded=0
        for base in "${MIRROR_BASES[@]}"; do
            echo "[OLTR] Downloading $fname from $base ..."
            if curl -fsSL "$base/$fname" -o "$dest.tmp" && [ -s "$dest.tmp" ]; then
                mv "$dest.tmp" "$dest"
                downloaded=1
                break
            fi
            rm -f "$dest.tmp"
        done
        if [ "$downloaded" -ne 1 ]; then
            echo "[ERROR] Failed to download $fname from all known ImageNet-LT mirrors." >&2
            exit 1
        fi
    else
        echo "[SKIP] $dest already present."
    fi
done

if [ ! -s "$SPLITS_DIR/synsets.txt" ]; then
    echo "[SYNSETS] Generating $SPLITS_DIR/synsets.txt from ImageNet_LT_train.txt ..."
    python -m hierarchical_private_prototype.data.imagenet_lt_staging synsets \
        --train-txt "$SPLITS_DIR/ImageNet_LT_train.txt" \
        --out "$SPLITS_DIR/synsets.txt"
fi

if ! python -m hierarchical_private_prototype.data.imagenet_lt_staging verify \
        --imagenet-root "$IMAGENET_ROOT" --splits-dir "$SPLITS_DIR" >/dev/null 2>&1; then
    if [ -n "${HF_TOKEN:-}" ] || [ -f "$HOME/.hf_token" ] || [ -f "${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}" ]; then
        echo "[ILSVRC] Staging ImageNet-1k archives via HuggingFace (zero-bloat per-archive cleanup) ..."
        python -m hierarchical_private_prototype.data.imagenet_lt_staging hf-download \
            --imagenet-root "$IMAGENET_ROOT" --splits-dir "$SPLITS_DIR"
    elif [ -f "$HOME/.kaggle/kaggle.json" ]; then
        echo "[ILSVRC] Downloading imagenet-object-localization-challenge via Kaggle credentials ..."
        if ! command -v kaggle >/dev/null 2>&1; then
            echo "[ERROR] ~/.kaggle/kaggle.json found, but 'kaggle' CLI is not installed (pip install kaggle)." >&2
            exit 1
        fi
        KAGGLE_TMP="$IMAGENET_ROOT/.kaggle_tmp"
        STAGING_TMP="$IMAGENET_ROOT/.staging_tmp"
        rm -rf "$KAGGLE_TMP" "$STAGING_TMP"
        mkdir -p "$KAGGLE_TMP" "$STAGING_TMP"
        kaggle competitions download -c imagenet-object-localization-challenge -p "$KAGGLE_TMP"
        ZIP_FILE="$KAGGLE_TMP/imagenet-object-localization-challenge.zip"
        if [ ! -f "$ZIP_FILE" ]; then
            echo "[ERROR] Expected Kaggle zip not found at $ZIP_FILE" >&2
            exit 1
        fi
        unzip -q -o "$ZIP_FILE" "ILSVRC/Data/CLS-LOC/train/*" "ILSVRC/Data/CLS-LOC/val/*" -d "$STAGING_TMP"
        rm -rf "$KAGGLE_TMP"
        python -m hierarchical_private_prototype.data.imagenet_lt_staging organize \
            --source-dir "$STAGING_TMP" --imagenet-root "$IMAGENET_ROOT" --splits-dir "$SPLITS_DIR" --purge-unused
        rm -rf "$STAGING_TMP"
    elif [ -d "$IMAGENET_ROOT/train" ] || [ -d "$IMAGENET_ROOT/val" ]; then
        echo "[LAYOUT] Normalizing existing images under $IMAGENET_ROOT ..."
        python -m hierarchical_private_prototype.data.imagenet_lt_staging organize \
            --source-dir "$IMAGENET_ROOT" --imagenet-root "$IMAGENET_ROOT" --splits-dir "$SPLITS_DIR"
    else
        echo "[ERROR] ImageNet images missing under $IMAGENET_ROOT and neither HF_TOKEN nor ~/.kaggle/kaggle.json is configured." >&2
        exit 1
    fi
fi

python -m hierarchical_private_prototype.data.imagenet_lt_staging verify \
    --imagenet-root "$IMAGENET_ROOT" --splits-dir "$SPLITS_DIR"
