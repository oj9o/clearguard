#!/usr/bin/env bash
# Real recorded ATC radio with human transcripts and speaker roles (UWB-ATCC):
# download the test split, run every method on the real exchanges, and write
# blind workbooks of 30 real exchanges for the three annotators.
# Usage:  bash scripts/real_recordings.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
{
  echo "== ClearGuard real recordings (UWB-ATCC): $(date)"
  uv sync --extra bert --extra radio
  [ -f models/tfidf_lr.joblib ] || uv run clearguard train
  [ -f data/uwb/pairs.csv ] || uv run clearguard uwb-fetch
  uv run clearguard uwb-eval
  [ -d annotation/real/sheets ] || uv run clearguard uwb-sheets
} 2>&1 | tee results/real_recordings_log.txt
