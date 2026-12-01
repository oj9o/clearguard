#!/usr/bin/env bash
# Runs in GitHub Actions (or locally): real recorded radio (UWB-ATCC) end to end.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
{
  echo "== ClearGuard real recordings (UWB-ATCC): $(date -u)"
  uv sync --extra bert --extra radio
  uv run clearguard train --bert
  uv run clearguard uwb-fetch
  uv run clearguard uwb-eval
  uv run clearguard uwb-sheets
  uv run clearguard uwb-demo
} 2>&1 | tee results/real_recordings_log.txt
