#!/usr/bin/env bash
# Real radio demo: download the free ATCO2 test hour, measure Whisper on it, then start the app.
# Usage:  bash ~/projects/clearguard/scripts/real_radio.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
{
  echo "== ClearGuard real radio: $(date)"
  uv sync --extra bert --extra radio
  [ -f data/atco2/pairs.csv ] || uv run clearguard atco2-fetch
  uv run clearguard atco2-eval --limit 40
} 2>&1 | tee results/real_radio_log.txt
echo
echo "Starting the app: open http://127.0.0.1:8000, LIVE SESSION -> 'REAL RADIO', press PLAY (sound on)."
uv run clearguard serve
