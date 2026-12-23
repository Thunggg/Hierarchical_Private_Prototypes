#!/usr/bin/env bash
# Full EC2 campaign once feature caches exist (docs/ec2_experiment_guide.md).
# Resumable: each (suite, dataset, tree) part is skipped if already written, because
# run ids are fixed per config. Logs go to outputs/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_CLIP="${HPP_DATA_CLIP:-/data/hpp/features/clip}"
DATA_DINO="${HPP_DATA_DINOV2:-/data/hpp/features/dinov2}"
OUT="${HPP_OUT:-outputs}"
mkdir -p "$OUT/logs"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

run() {  # name config data_root
  local name="$1" cfg="$2" root="$3"
  echo "[$(date -u +%FT%TZ)] start $name" | tee -a "$OUT/logs/campaign.log"
  python -m hierarchical_private_prototype.cli run --config "$cfg" --stage prepare --out "$OUT" \
      --override "data={\"synthetic\": false, \"root\": \"$root\"}" 2>&1 | tee -a "$OUT/logs/$name.log"
  python -m hierarchical_private_prototype.cli run --config "$cfg" --stage run --out "$OUT" --run-id "real_$name" \
      --override "data={\"synthetic\": false, \"root\": \"$root\"}" 2>&1 | tee -a "$OUT/logs/$name.log"
  python -m hierarchical_private_prototype.cli run --config "$cfg" --stage evaluate --out "$OUT" \
      --run-dir "$OUT/real_$name" 2>&1 | tee -a "$OUT/logs/$name.log"
  echo "[$(date -u +%FT%TZ)] done  $name" | tee -a "$OUT/logs/campaign.log"
}

python -m hierarchical_private_prototype.cli verify-theory --out "$OUT/theory_checks" | tee "$OUT/logs/theory.log"
run rq1 configs/rq1.yaml "$DATA_CLIP"
run rq2 configs/rq2.yaml "$DATA_CLIP"
run rq3 configs/rq3.yaml "$DATA_CLIP"
if [ -d "$DATA_DINO" ]; then
  run dinov2_rq1 configs/sensitivity/dinov2_rq1.yaml "$DATA_DINO"
fi
echo "Export to the paper with:"
echo "  python scripts/export_for_paper.py --input $OUT/real_rq1 $OUT/real_rq2 $OUT/real_rq3 --paper-dir paper"
