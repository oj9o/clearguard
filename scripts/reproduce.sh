#!/usr/bin/env bash
# Full reproduction: install, run tests, train all models, evaluate.
# Usage (from anywhere):  bash ~/projects/clearguard/scripts/reproduce.sh
# Needs internet the first time (Python packages, distilbert-base-uncased).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
LOG=results/run_log.txt
{
  echo "== ClearGuard full run: $(date)"
  (sw_vers 2>/dev/null || uname -a)
  echo "machine: $(uname -m) $(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
  command -v uv >/dev/null || { echo "uv is not installed. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
  uv --version
  echo "== 1/5 install (with the optional DistilBERT extra)"
  uv sync --extra bert
  uv run python --version
  uv run python -c "import torch; print('torch', torch.__version__, '| Apple GPU (MPS):', torch.backends.mps.is_available(), '| CUDA:', torch.cuda.is_available())"
  echo "== 2/5 tests"
  uv run pytest -q
  echo "== 3/5 train TF-IDF + LR and DistilBERT (choices on the validation set)"
  uv run clearguard train --bert --epochs 2
  echo "== 4/5 evaluate on the frozen test set"
  uv run clearguard evaluate
  echo "== 5/5 done: $(date)"
} 2>&1 | tee "$LOG"
