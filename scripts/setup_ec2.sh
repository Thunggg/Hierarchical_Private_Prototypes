#!/usr/bin/env bash
# One-time EC2 environment setup and smoke/theory verification.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/4] Checking GPU & Disk ==="
nvidia-smi || echo "[WARN] No GPU detected (CPU mode only)"
df -h .

echo "=== [2/4] Creating Python virtual environment (.venv) ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

echo "=== [3/4] Installing dependencies ==="
pip install -r requirements-gpu.txt
pip install -e ".[dev,gpu,data]"
python -c "import nltk; nltk.download('wordnet', quiet=True)" || true

echo "=== [4/4] Running unit tests & synthetic smoke test ==="
pytest -q
python -m hierarchical_private_prototype.cli verify-theory --quick --out outputs/theory_checks_setup
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml

echo "=== SETUP COMPLETE! ==="
echo "Next step (run inside tmux):"
echo "  tmux new -s oneshot"
echo "  bash scripts/run_one_shot_ec2.sh 2>&1 | tee oneshot.log"
