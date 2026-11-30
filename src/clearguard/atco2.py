"""Real radio: the free ATCO2 one-hour test set (real controller and pilot speech).

    uv sync --extra bert --extra radio
    uv run clearguard atco2-fetch      # downloads about 113 MB from Hugging Face into data/atco2/

The corpus has no readback-error labels, so it is used to show the system on real
radio and to measure how often values survive transcription, not to compute
recall or precision. Segments of one recording are numbered A, B, C... in time
order; an "exchange" here is a segment that contains at least one instruction
value followed within a few seconds by the next segment of the same recording.
Speaker roles are not labelled in the corpus, so the order is an assumption.

Source: ATCO2-test-set-1h (Zuluaga-Gomez et al., 2023), https://www.atco2.org/data,
hosted at https://huggingface.co/datasets/Jzuluaga/atco2_corpus_1h.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .extract import extract

REPO_ID = "Jzuluaga/atco2_corpus_1h"
VALUE_SLOTS = ("altitude", "heading", "speed", "frequency", "runway", "squawk")
_ID_RE = re.compile(r"^(?P<recording>.+)-(?P<seg>[A-Z]+)__(?P<start>\d+)-(?P<end>\d+)$")


def fetch(dest: Path) -> Path:
    """Download the parquet file and write one WAV per segment plus segments.csv."""
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise RuntimeError("Real radio needs: uv sync --extra bert --extra radio") from exc
    dest = Path(dest)
    (dest / "wav").mkdir(parents=True, exist_ok=True)
    parquet = next(f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.endswith(".parquet"))
    table = pq.read_table(hf_hub_download(REPO_ID, parquet, repo_type="dataset"))
    rows = []
    for rec in table.to_pylist():
        seg_id = rec["id"]
        audio = rec["audio"]
        data = audio.get("bytes") if isinstance(audio, dict) else None
        if not data:
            continue
        (dest / "wav" / f"{seg_id}.wav").write_bytes(data)
        m = _ID_RE.match(seg_id)
        rows.append({
            "segment_id": seg_id,
            "recording": m.group("recording") if m else seg_id,
            "start": float(rec.get("segment_start_time") or 0),
            "end": float(rec.get("segment_end_time") or 0),
            "text": rec["text"],
        })
    with (dest / "segments.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    build_pairs(dest)
    return dest


def instruction_values(text: str) -> dict:
    values = extract(text).values
    return {k: v.canonical for k, v in values.items() if k in VALUE_SLOTS}


def build_pairs(dest: Path, max_gap: float = 3.0) -> list[dict]:
    dest = Path(dest)
    with (dest / "segments.csv").open(newline="", encoding="utf-8") as f:
        segs = list(csv.DictReader(f))
    for s in segs:
        s["start"], s["end"] = float(s["start"]), float(s["end"])
    segs.sort(key=lambda s: (s["recording"], s["start"]))
    pairs = []
    for a, b in zip(segs, segs[1:]):
        if a["recording"] != b["recording"] or b["start"] - a["end"] > max_gap:
            continue
        values = instruction_values(a["text"])
        if not values:
            continue
        pairs.append({
            "pair_id": f"R{len(pairs) + 1:03d}",
            "instruction_id": a["segment_id"],
            "readback_id": b["segment_id"],
            "instruction": a["text"],
            "readback": b["text"],
            "instruction_values": " ".join(f"{k}={v}" for k, v in values.items()),
        })
    with (dest / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()) if pairs else ["pair_id"])
        w.writeheader()
        w.writerows(pairs)
    return pairs


def load_pairs(dest: Path) -> list[dict]:
    path = Path(dest) / "pairs.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(dest: Path, model_dir: Path, results_dir: Path, method: str = "distilbert_rules", limit: int = 0) -> dict:
    """Transcribe the exchanges with Whisper and compare with the human transcripts."""
    import json

    from .service import Checker
    from .voice import Transcriber

    dest, results_dir = Path(dest), Path(results_dir)
    pairs = load_pairs(dest)[: limit or None]
    checker, transcriber = Checker(Path(model_dir)), Transcriber()
    if not checker.methods()[method]["available"]:
        method = "rules"
    out = []
    for i, p in enumerate(pairs, 1):
        heard = {side: transcriber.transcribe((dest / "wav" / f"{p[side + '_id']}.wav").read_bytes())["text"]
                 for side in ("instruction", "readback")}
        ref = checker.check(p["instruction"], p["readback"], method)[0]
        asr = checker.check(heard["instruction"], heard["readback"], method)[0]
        out.append({**p, "instruction_heard": heard["instruction"], "readback_heard": heard["readback"],
                    "values_kept": instruction_values(p["instruction"]) == instruction_values(heard["instruction"]),
                    "label_reference": ref.label, "label_whisper": asr.label})
        print(f"{i}/{len(pairs)} {p['pair_id']}: {ref.label:<15} (heard: {asr.label})")
    n = len(out)
    report = {
        "exchanges": n, "method": method, "whisper_model": transcriber.model,
        "instruction_values_kept_share": round(sum(r["values_kept"] for r in out) / max(n, 1), 3),
        "alert_share_reference_transcripts": round(sum(r["label_reference"] != "correct" for r in out) / max(n, 1), 3),
        "alert_share_whisper_transcripts": round(sum(r["label_whisper"] != "correct" for r in out) / max(n, 1), 3),
    }
    with (results_dir / "atco2_exchanges.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    (results_dir / "atco2_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report
