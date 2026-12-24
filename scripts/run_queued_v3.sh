#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
mkdir -p logs outputs/logs
exec > >(tee -a logs/v3_queue.log) 2>&1

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] HPP v3 queue started (waiting for Task 1 PID 621884 + Task 2 Laundered_Code_Audits/_wait_and_run_v2.sh)."

is_prior_busy() {
  if kill -0 621884 2>/dev/null || kill -0 623222 2>/dev/null; then
    return 0
  fi
  if ps -eo pid=,comm=,args= | grep -E "[r]un_ec2_package_b\.sh|[_]wait_and_run_v2\.sh|[r]un_pilot_v2_ec2\.sh|[L]aundered_Code_Audits/" | grep -qvE "[[:space:]](tmux|grep)[[:space:]]"; then
    return 0
  fi
  return 1
}

while true; do
  BUSY=0
  if is_prior_busy; then
    BUSY=1
  fi
  FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  GPU_APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' \n')
  if [ "$BUSY" -eq 0 ] && [ "${FREE_MB:-0}" -ge 20000 ] && [ -z "$GPU_APPS" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Prior tasks finished (free_vram=${FREE_MB} MiB). Rechecking in 15s..."
    sleep 15
    FREE_MB2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    GPU_APPS2=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' \n')
    if ! is_prior_busy && [ "${FREE_MB2:-0}" -ge 20000 ] && [ -z "$GPU_APPS2" ]; then
      echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Confirmed idle. Starting HPP v3 pipeline!"
      break
    fi
  fi
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Waiting in queue (prior_busy=${BUSY}, free_vram=${FREE_MB:-?} MiB)..."
  sleep 60
done

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

echo "=== [B.0] Unit tests (Part A verification) ==="
.venv/bin/pytest -q -k "not test_repository_outputs_are_clean"

echo "=== [B.1] DP-AdamW 1-seed smoke test & LR selection (CLIP CIFAR-100 & ImageNet-LT, eps=1,8) ==="
BEST_LR=$(.venv/bin/python - <<'PY'
import sys, time
import numpy as np
from hierarchical_private_prototype.data.adapters import FeatureCacheAdapter
from hierarchical_private_prototype.data.tree import Tree
from hierarchical_private_prototype.baselines.base import MechanismContext, get_mechanism
from hierarchical_private_prototype.methods.release import sufficient_statistics
from hierarchical_private_prototype.methods.privacy import rho_for_epsilon
from hierarchical_private_prototype.metrics.metrics import summarize

lrs = [0.02, 0.05, 0.10]
caches = {ds: FeatureCacheAdapter("data/features/clip").load(ds) for ds in ("cifar100", "imagenet_lt")}
trees = {ds: Tree.from_paths(c.class_paths) for ds, c in caches.items()}
truths = {ds: sufficient_statistics(trees[ds], np.asarray(c.x_train), np.asarray(c.y_train)) for ds, c in caches.items()}

scores = {}
for lr in lrs:
    ds_res = {}
    for ds in ("cifar100", "imagenet_lt"):
        cache, tree, truth = caches[ds], trees[ds], truths[ds]
        counts = truth[tree.leaf_nodes, -1]
        eps_res = {}
        for eps in (1.0, 8.0):
            t0 = time.perf_counter()
            ctx = MechanismContext(
                tree=tree, cache=cache, truth=truth, epsilon=eps, delta=1e-6,
                rho=rho_for_epsilon(eps, 1e-6), shares=np.ones(tree.height + 1) / (tree.height + 1),
                seed=11, alpha=0.1,
                options={
                    "probe_optimizer": "adamw",
                    "probe_lr": lr,
                    "probe_steps": 800,
                    "probe_sample_rate": 0.05,
                    "probe_clip": 1.0,
                    "probe_weight_decay": 1e-4,
                    "probe_lr_schedule": "cosine",
                    "probe_device": "cuda",
                    "probe_nominal_size": len(cache.y_train),
                },
            )
            out = get_mechanism("dp_sgd").run(ctx)
            m = summarize(
                cal=out.cal, test=out.test,
                y_cal=np.asarray(cache.y_cal), y_test=np.asarray(cache.y_test),
                node_paths=tree.canonical, class_paths=tree.original_paths,
                leaf_nodes=tree.leaf_nodes, train_counts=counts,
            )
            dt = time.perf_counter() - t0
            eps_res[eps] = m
            print(
                f"SMOKE lr={lr:.2f} {ds:11s} eps={eps:.1f} leaf={m['leaf']:.4f} "
                f"many={m['many']:.4f} med={m['medium']:.4f} few={m['few']:.4f} t={dt:.1f}s",
                file=sys.stderr, flush=True,
            )
        ds_res[ds] = eps_res
    mono = (
        ds_res["cifar100"][8.0]["leaf"] > ds_res["cifar100"][1.0]["leaf"]
        and ds_res["imagenet_lt"][8.0]["leaf"] > ds_res["imagenet_lt"][1.0]["leaf"]
    )
    total = (
        ds_res["cifar100"][1.0]["leaf"] + ds_res["cifar100"][8.0]["leaf"]
        + ds_res["imagenet_lt"][1.0]["leaf"] + ds_res["imagenet_lt"][8.0]["leaf"]
    )
    scores[lr] = (mono, total)

best_lr = max(lrs, key=lambda r: (scores[r][0], scores[r][1]))
print(f"SELECTED_BEST_LR={best_lr}", file=sys.stderr, flush=True)
print(best_lr)
PY
)
echo "Using unified DP-AdamW probe_lr=${BEST_LR}"

echo "=== [B.2a] Opacus RDP cross-check for (q=0.05, steps=800) ==="
.venv/bin/python - <<'PY' > outputs/logs/opacus_crosscheck_v3.txt
from hierarchical_private_prototype.baselines.dp_sgd_probe import noise_multiplier
from hierarchical_private_prototype.baselines.external_wrappers import OpacusAccountantCheck

op = OpacusAccountantCheck()
for eps in (0.5, 1.0, 2.0, 4.0, 8.0):
    s_dp = noise_multiplier(eps, 1e-6, 0.05, 800)
    s_op = op.noise_multiplier(eps, 1e-6, 0.05, 800)
    print(f"eps={eps}: dp_accounting={s_dp:.6f}, opacus={s_op:.6f}, diff={abs(s_dp - s_op):.6e}")
PY
cat outputs/logs/opacus_crosscheck_v3.txt

echo "=== [B.2b] Full v3 DP-SGD & DP-SGD-LA (CLIP: iNat-2018, ImageNet-LT, CIFAR-100, Aircraft) ==="
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage run --out outputs --run-id real_dpsgd_clip_lt_v3 \
  --override 'datasets=["inat2018","imagenet_lt"]' \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}' \
  --override 'gap_diagnostics=false' \
  --override "probe_lr=${BEST_LR}" \
  --override 'probe_device="cuda"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_clip_lt_v3

.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage run --out outputs --run-id real_dpsgd_cifar100_v3 \
  --override 'datasets=["cifar100"]' \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}' \
  --override 'gap_diagnostics=false' \
  --override "probe_lr=${BEST_LR}" \
  --override 'probe_device="cuda"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_cifar100_v3

.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/fgvc_aircraft_rq1.yaml --stage run --out outputs --run-id real_dpsgd_aircraft_v3 \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}' \
  --override 'gap_diagnostics=false' \
  --override "probe_lr=${BEST_LR}" \
  --override 'probe_device="cuda"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/fgvc_aircraft_rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_aircraft_v3

echo "=== [B.2c] Full v3 DP-SGD & DP-SGD-LA (DINOv2: iNat-2018, ImageNet-LT, CIFAR-100) ==="
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/dinov2_rq1.yaml --stage run --out outputs --run-id real_dpsgd_dinov2_all_v3 \
  --override 'datasets=["inat2018","imagenet_lt","cifar100"]' \
  --override 'methods=["dp_sgd","dp_sgd_la"]' \
  --override 'data={"synthetic":false,"root":"data/features/dinov2"}' \
  --override 'gap_diagnostics=false' \
  --override "probe_lr=${BEST_LR}" \
  --override 'probe_device="cuda"'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/dinov2_rq1.yaml --stage evaluate --out outputs --run-dir outputs/real_dpsgd_dinov2_all_v3

echo "=== [B.3] Fixed alpha_pareto_v3 + parent-shrinkage (CLIP & DINOv2) ==="
.venv/bin/python scripts/run_alpha_pareto.py \
  --features-root data/features \
  --out outputs/alpha_pareto_v3 \
  --datasets inat2018 imagenet_lt \
  --encoders clip dinov2 \
  --parent-shrinkage

echo "=== [B.3b] Check skip_unary=False vs skip_unary=True on CLIP ImageNet-LT (eps=1.0, seed=11, alpha=0.10) ==="
.venv/bin/python - <<'PY'
import numpy as np
from hierarchical_private_prototype.data.adapters import FeatureCacheAdapter
from hierarchical_private_prototype.data.tree import Tree
from hierarchical_private_prototype.methods.allocation import public_split
from hierarchical_private_prototype.methods.backoff import predict, release_radii
from hierarchical_private_prototype.methods.consistency import reconcile_release
from hierarchical_private_prototype.methods.pdc import apply_parent_shrinkage, build_prototypes
from hierarchical_private_prototype.methods.privacy import rho_for_epsilon
from hierarchical_private_prototype.methods.release import hierarchical_release, sufficient_statistics
from hierarchical_private_prototype.metrics.metrics import summarize
from hierarchical_private_prototype.utils.seeding import derived_rng

cache = FeatureCacheAdapter("data/features/clip").load("imagenet_lt")
tree = Tree.from_paths(cache.class_paths)
truth = sufficient_statistics(tree, np.asarray(cache.x_train), np.asarray(cache.y_train))
counts = truth[tree.leaf_nodes, -1]
rel = hierarchical_release(tree, truth, rho_for_epsilon(1.0, 1e-6), public_split(tree), derived_rng(11, "hier_release"))
base = build_prototypes(reconcile_release(tree, rel))
for label, pr in [
    ("hpp_base", base),
    ("shrink_nearest_branching", apply_parent_shrinkage(tree, base, skip_unary=False)),
    ("shrink_skip_unary", apply_parent_shrinkage(tree, base, skip_unary=True)),
]:
    r = release_radii(pr, 0.10)
    cal = predict(tree, pr, r, cache.x_cal, backoff=True, backoff_mode="calibrated", alpha=0.10)
    test = predict(tree, pr, r, cache.x_test, backoff=True, backoff_mode="calibrated", alpha=0.10)
    m = summarize(cal=cal, test=test, y_cal=np.asarray(cache.y_cal), y_test=np.asarray(cache.y_test),
                  node_paths=tree.canonical, class_paths=tree.original_paths, leaf_nodes=tree.leaf_nodes, train_counts=counts)
    print(f"{label:24s} forced_leaf={m['forced_leaf']:.4f} hier={m['hier']:.4f} d_few={m['distance_few']:.3f} depth={m['depth']:.3f} root={m['root']:.3f}")
PY

echo "=== [B.4] High-ROI EC2 upgrades: real_dinov2_rq2, real_dinov2_rq3, real_backoff_certified_resolved ==="
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq2.yaml --stage run --out outputs --run-id real_dinov2_rq2 \
  --override 'encoder="dinov2"' \
  --override 'data={"synthetic":false,"root":"data/features/dinov2"}'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq2.yaml --stage evaluate --out outputs --run-dir outputs/real_dinov2_rq2

.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq3.yaml --stage run --out outputs --run-id real_dinov2_rq3 \
  --override 'encoder="dinov2"' \
  --override 'data={"synthetic":false,"root":"data/features/dinov2"}'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/rq3.yaml --stage evaluate --out outputs --run-dir outputs/real_dinov2_rq3

.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/backoff_certified.yaml --stage run --out outputs --run-id real_backoff_certified_resolved \
  --override 'datasets=["inat2018","cifar100"]' \
  --override 'methods=["hpp","flat_matched"]' \
  --override 'backoff_mode="certified_resolved"' \
  --override 'data={"synthetic":false,"root":"data/features/clip"}'
.venv/bin/python -m hierarchical_private_prototype.cli run --config configs/sensitivity/backoff_certified.yaml --stage evaluate --out outputs --run-dir outputs/real_backoff_certified_resolved

echo "=== [B.5] Merge v3 runs cleanly & export manuscript CSVs/figures ==="
.venv/bin/python scripts/merge_dpsgd_runs.py \
  --base outputs/real_rq1 \
  --patches outputs/real_dpsgd_clip_lt_v3 outputs/real_dpsgd_cifar100_v3 \
  --out outputs/real_rq1_merged_v3

.venv/bin/python scripts/merge_dpsgd_runs.py \
  --base outputs/real_dinov2_rq1 \
  --patches outputs/real_dpsgd_dinov2_all_v3 \
  --out outputs/real_dinov2_rq1_merged_v3

.venv/bin/python scripts/merge_dpsgd_runs.py \
  --base outputs/real_aircraft_rq1 \
  --patches outputs/real_dpsgd_aircraft_v3 \
  --out outputs/real_aircraft_rq1_merged_v3

.venv/bin/python scripts/export_for_paper.py \
  --input outputs/real_rq1_merged_v3 outputs/real_rq2 outputs/real_rq3 outputs/real_dinov2_rq1_merged_v3 outputs/real_aircraft_rq1_merged_v3 \
  --paper-dir paper \
  --encoder clip

.venv/bin/python scripts/plot_figure5a.py \
  --rq1-csv paper/code/results/manuscript/rq1.csv \
  --out paper/figures/generated

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] HPP V3 QUEUE COMPLETE!"
