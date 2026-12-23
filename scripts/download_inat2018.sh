#!/usr/bin/env bash
# Download and extract iNaturalist-2018 from the official public AWS S3 bucket.
set -euo pipefail

DEST="${1:-/data/inat2018}"
mkdir -p "$DEST"
cd "$DEST"

BASE_URL="https://ml-inat-competition-datasets.s3.amazonaws.com/2018"
FILES=(
    "categories.json.tar.gz"
    "train2018.json.tar.gz"
    "val2018.json.tar.gz"
    "train_val2018.tar.gz"
)

echo "=== Downloading iNaturalist-2018 into $DEST ==="
for f in "${FILES[@]}"; do
    if [ ! -f "$f" ]; then
        if command -v aws >/dev/null 2>&1; then
            echo "[AWS S3] Downloading $f ..."
            aws s3 cp --no-sign-request "s3://ml-inat-competition-datasets/2018/$f" "./$f" || wget -c "$BASE_URL/$f"
        else
            echo "[WGET] Downloading $f ..."
            wget -c "$BASE_URL/$f"
        fi
    else
        echo "[SKIP] $f already exists."
    fi
done

echo "=== Extracting archives ==="
for f in "${FILES[@]}"; do
    echo "Extracting $f ..."
    tar -xzf "$f"
done

echo "=== Removing tar.gz files to free disk space ==="
rm -f "${FILES[@]}"
echo "=== iNaturalist-2018 ready at $DEST ==="
