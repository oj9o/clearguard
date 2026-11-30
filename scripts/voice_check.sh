#!/usr/bin/env bash
# Voice layer check on macOS: install, run tests, transcribe one spoken pair,
# then score 40 spoken test pairs (macOS text-to-speech -> Whisper -> ClearGuard).
# Usage:  bash ~/projects/clearguard/scripts/voice_check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
LOG=results/voice_run_log.txt
{
  echo "== ClearGuard voice check: $(date)"
  (sw_vers 2>/dev/null || uname -a)
  echo "== 1/4 install"
  uv sync --extra bert
  echo "== 2/4 tests"
  uv run pytest -q
  echo "== 3/4 one spoken pair"
  TMP=$(mktemp -d)
  say --file-format=WAVE --data-format=LEI16@16000 -o "$TMP/ctrl.wav" "Emirates four one two, climb flight level two seven zero"
  say --file-format=WAVE --data-format=LEI16@16000 -o "$TMP/pilot.wav" "Climb flight level three seven zero, Emirates four one two"
  uv run clearguard transcribe "$TMP/ctrl.wav" "$TMP/pilot.wav" --method distilbert_rules
  echo "== 4/4 spoken test pairs"
  uv run clearguard voice-eval --n 40
  echo "== done: $(date)"
} 2>&1 | tee "$LOG"
