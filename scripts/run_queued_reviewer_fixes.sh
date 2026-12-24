#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p outputs/logs
exec > >(tee -a outputs/logs/hpp_reviewer_queue.log) 2>&1

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] HPP reviewer-fix queue started (waiting for vi_adv_final + splitsecret_guard)."

is_prior_busy() {
  ps -eo pid=,comm=,args= | grep -E "[r]un_ec2_final_all\.sh|[r]un_vi_adv_direct\.sh|[v]i_adv_nlp/scripts/|[r]un_guard_queue\.sh|[s]cripts/run_e2e_experiments\.py|[s]cripts/aggregate_e2e_results\.py" | grep -qvE "[[:space:]](tmux|grep)[[:space:]]"
}

while true; do
  BUSY=0
  if is_prior_busy; then
    BUSY=1
  fi
  FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  GPU_APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' \n')
  if [ "$BUSY" -eq 0 ] && [ "${FREE_MB:-0}" -ge 20000 ] && [ -z "$GPU_APPS" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Prior jobs finished (free_vram=${FREE_MB} MiB). Rechecking in 15s..."
    sleep 15
    if ! is_prior_busy; then
      echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Confirmed idle. Starting HPP reviewer-fix tasks!"
      break
    fi
  fi
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Waiting in queue (prior_busy=${BUSY}, free_vram=${FREE_MB:-?} MiB)..."
  sleep 60
done

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

echo "=== [1/5] Task 1: Dense alpha-sweep + parent-shrinkage (CLIP & DINOv2: iNat-2018, ImageNet-LT) ==="
.venv/bin/python scripts/run_alpha_pareto.py \
  --features-root data/features \
  --out outputs/alpha_pareto \
  --datasets inat2018 imagenet_lt \
  --encoders clip dinov2 \
  --parent-shrinkage

echo "=== [2/5] Task 2 (CPU): DP-SGD & DP-SGD-LA on CIFAR-100 and FGVC-Aircraft ==="
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage run --out outputs --run-id real_dpsgd_cifar100_v2 \
  --override 'datasets=["cifar100"]' \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}' \
  --override 'gap_diagnostics=false' \
  --override 'probe_device="cpu"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_cifar100_v2

.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/fgvc_aircraft_rq1.yaml --stage run --out outputs --run-id real_dpsgd_aircraft_v2 \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}' \
  --override 'gap_diagnostics=false' \
  --override 'probe_device="cpu"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/fgvc_aircraft_rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_aircraft_v2

echo "=== [3/5] Task 2 (GPU): DP-SGD & DP-SGD-LA on CLIP iNat-2018 & ImageNet-LT ==="
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage run --out outputs --run-id real_dpsgd_clip_lt_v2 \
  --override 'datasets=["inat2018","imagenet_lt"]' \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}' \
  --override 'gap_diagnostics=false' \
  --override 'probe_device="cuda"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_clip_lt_v2

echo "=== [4/5] Task 2 (GPU): DP-SGD & DP-SGD-LA on DINOv2 iNat-2018 & ImageNet-LT ==="
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/dinov2_rq1.yaml --stage run --out outputs --run-id real_dpsgd_dinov2_lt_v2 \
  --override 'datasets=["inat2018","imagenet_lt"]' \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/dinov2"}' \
  --override 'gap_diagnostics=false' \
  --override 'probe_device="cuda"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/dinov2_rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_dinov2_lt_v2

echo "=== [5/5] Task 3 & 4: Export manuscript CSVs & Figure 5a plots ==="
.venv/bin/python scripts/export_for_paper.py \
  --input outputs/real_rq1 outputs/real_rq2 outputs/real_rq3 outputs/real_dinov2_rq1 outputs/real_aircraft_rq1 \
  --paper-dir paper \
  --encoder clip
.venv/bin/python scripts/plot_figure5a.py \
  --rq1-csv paper/code/results/manuscript/rq1.csv \
  --out paper/figures/generated

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] HPP REVIEWER-FIX QUEUE COMPLETE!"
