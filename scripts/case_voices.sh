#!/usr/bin/env bash
# Generate the six lines of the real UAE cases with the best macOS voices installed.
# Natural "Premium"/"Enhanced" voices: System Settings > Accessibility > Spoken Content >
# System voice > Manage Voices (e.g. Zoe Premium, Evan Enhanced). Falls back to built-in voices.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/samples/sessions/uae_official_cases_audio
mkdir -p "$OUT"
installed=$(say -v '?')
pick() { for v in "$@"; do if grep -q "^$v  " <<<"$installed"; then echo "$v"; return; fi; done; echo "Samantha"; }
CTRL=$(pick "Zoe (Premium)" "Ava (Premium)" "Evan (Premium)" "Zoe (Enhanced)" "Ava (Enhanced)" "Daniel (Enhanced)" "Daniel")
PILOT=$(pick "Nathan (Premium)" "Tom (Premium)" "Nathan (Enhanced)" "Tom (Enhanced)" "Evan (Enhanced)" "Rishi (Enhanced)" "Rishi" "Fred")
line() { # file voice text
  say -v "$2" -r 185 -o "$OUT/$1.aiff" "$3"
  afconvert -f m4af -d aac "$OUT/$1.aiff" "$OUT/$1.m4a" && mv "$OUT/$1.aiff" "/tmp/$1.aiff"
}
line 1_controller "$CTRL"  "upon passing one thousand feet, turn left, track zero niner zero"
line 1_pilot      "$PILOT" "one zero nine"
line 2_controller "$CTRL"  "go around, follow the runway three one left procedure, climb four thousand feet"
line 2_pilot      "$PILOT" "Roger, Etihad niner eight seven eight"
line 3_controller "$CTRL"  "Emirates five two four, line up runway three zero right"
line 3_pilot      "$PILOT" "Line up runway three zero right, Emirates five two four"
echo "voices: synthetic (macOS: $CTRL / $PILOT); words from the official report" > "$OUT/NOTE.txt"
echo "Done: controller=$CTRL pilot=$PILOT -> $OUT"
