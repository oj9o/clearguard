"""Spoken version of the test: synthesise test pairs with macOS text-to-speech,
transcribe them with Whisper, and score the transcripts like typed text.

Text-to-speech audio is clean and has one accent, so this measures whether the
transcription keeps the numbers intact, not how the system copes with real
radio. Run on macOS:  uv run clearguard voice-eval
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from .extract import extract
from .generator import read_csv
from .metrics import mismatch_scores
from .service import METHOD_NAMES, Checker
from .voice import Transcriber


def say_to_wav(text: str, path: Path, voice: str | None = None) -> None:
    if shutil.which("say") is None:
        raise RuntimeError("voice-eval uses the macOS 'say' command, which is not available on this system.")
    cmd = ["say", "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path)]
    if voice:
        cmd += ["-v", voice]
    subprocess.run(cmd + [text], check=True, capture_output=True)


def sample_pairs(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Same label mix as the test set: half correct, a quarter of each mismatch type."""
    rng = random.Random(seed)
    want = {"correct": n // 2, "incorrect_value": n // 4, "incomplete": n - n // 2 - n // 4}
    out = []
    for label, k in want.items():
        out += rng.sample([r for r in rows if r["label"] == label], k)
    rng.shuffle(out)
    return out


def values(text: str) -> dict:
    return {k: v.canonical for k, v in extract(text).values.items()}


def run(data_dir: Path, model_dir: Path, results_dir: Path, n: int = 40, seed: int = 11,
        controller_voice: str | None = None, pilot_voice: str | None = None) -> dict:
    rows = sample_pairs(read_csv(Path(data_dir) / "test.csv"), n, seed)
    transcriber = Transcriber()
    checker = Checker(Path(model_dir))
    methods = [m for m, info in checker.methods().items() if info["available"]]
    out_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(rows, 1):
            texts = {}
            for side, voice in (("instruction", controller_voice), ("readback", pilot_voice)):
                wav = Path(tmp) / f"{r['pair_id']}_{side}.wav"
                say_to_wav(r[side], wav, voice)
                texts[side] = transcriber.transcribe(wav.read_bytes())["text"]
            row = {"pair_id": r["pair_id"], "label": r["label"],
                   "instruction": r["instruction"], "instruction_heard": texts["instruction"],
                   "readback": r["readback"], "readback_heard": texts["readback"],
                   "values_kept": values(r["instruction"]) == values(texts["instruction"])
                   and values(r["readback"]) == values(texts["readback"])}
            for m in methods:
                row[m] = checker.check(texts["instruction"], texts["readback"], m)[0].label
            out_rows.append(row)
            print(f"{i}/{len(rows)} {r['pair_id']}: heard {texts['readback']!r}")

    results_dir = Path(results_dir)
    with (results_dir / "voice_transcripts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    gold = [r["label"] for r in out_rows]
    report = {
        "pairs": len(out_rows),
        "whisper_model": transcriber.model,
        "speech": "macOS text-to-speech (say), 16 kHz",
        "values_kept_share": round(sum(r["values_kept"] for r in out_rows) / len(out_rows), 3),
        "methods": {m: {"name": METHOD_NAMES[m], **mismatch_scores(gold, [r[m] for r in out_rows])} for m in methods},
    }
    (results_dir / "voice_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Voice evaluation (spoken test pairs)", "",
             f"{report['pairs']} test pairs spoken with {report['speech']} and transcribed with "
             f"`{report['whisper_model']}`. All values survived transcription in "
             f"{100 * report['values_kept_share']:.1f}% of pairs.", "",
             "| Method | Mismatch recall | Alert precision |", "|---|---|---|"]
    for m, s in report["methods"].items():
        lines.append(f"| {s['name']} | {100 * s['recall']:.1f}% | {100 * s['precision']:.1f}% |")
    (results_dir / "VOICE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return report
