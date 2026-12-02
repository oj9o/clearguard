"""Real recorded radio with human transcripts and speaker roles: the UWB-ATCC corpus.

    uv sync --extra bert --extra radio
    uv run clearguard uwb-fetch            # test split from Hugging Face into data/uwb/
    uv run clearguard uwb-eval             # all methods on the human transcripts
    uv run clearguard uwb-sheets           # 30 real exchanges for the three annotators

UWB-ATCC (University of West Bohemia) holds about 20 hours of real controller-pilot
radio from Czech airspace, manually transcribed, with every segment labelled as
controller (AT) or pilot (PI). Unlike ATCO2, the roles are labelled, so an exchange
is simply a controller segment that contains at least one instruction value and is
followed, in the same recording, by a pilot segment. The corpus has no readback-error
labels: the methods are run on the human transcripts, and a sample of real exchanges
is labelled by the same three annotators to measure recall and precision on real speech.

Source: Smidl, Svec, Tihelka et al. (2019), "Air traffic control communication (ATCC)
speech corpora and their use for ASR and TTS development", Language Resources and
Evaluation; hosted at https://huggingface.co/datasets/Jzuluaga/uwb_atcc. Licence: CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from .extract import extract

REPO_ID = "Jzuluaga/uwb_atcc"
VALUE_SLOTS = ("altitude", "heading", "speed", "frequency", "runway", "squawk")
_ID_RE = re.compile(r"^uwb-atcc_(?P<recording>.+)_(?P<start>\d{6})_(?P<end>\d{6})_(?P<role>AT|PI)$")


def parse_id(seg_id: str) -> dict | None:
    m = _ID_RE.match(seg_id)
    if not m:
        return None
    return {"recording": m["recording"], "start": int(m["start"]) / 100, "end": int(m["end"]) / 100,
            "role": "controller" if m["role"] == "AT" else "pilot"}


def instruction_values(text: str) -> dict:
    return {k: v.canonical for k, v in extract(text).values.items() if k in VALUE_SLOTS}


def build_pairs(segments: list[dict], max_gap: float = 6.0) -> list[dict]:
    """Controller segment with a value, followed in the same recording by a pilot segment."""
    segs = sorted(segments, key=lambda s: (s["recording"], s["start"]))
    pairs = []
    for a, b in zip(segs, segs[1:]):
        if a["recording"] != b["recording"] or a["role"] != "controller" or b["role"] != "pilot":
            continue
        if b["start"] - a["end"] > max_gap:
            continue
        values = instruction_values(a["text"])
        if not values:
            continue
        pairs.append({
            "pair_id": f"U{len(pairs) + 1:04d}",
            "instruction_id": a["segment_id"], "readback_id": b["segment_id"],
            "instruction": a["text"], "readback": b["text"],
            "instruction_values": " ".join(f"{k}={v}" for k, v in values.items()),
        })
    return pairs


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["pair_id"])
        w.writeheader()
        w.writerows(rows)


def fetch(dest: Path, split: str = "test") -> Path:
    """Download one split, keep the WAVs of paired segments only, write segments.csv and pairs.csv.

    Two passes over the parquet files keep memory low: text first (to find the pairs),
    then audio in batches, writing only the segments that belong to a pair.
    """
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise RuntimeError("Real radio needs: uv sync --extra bert --extra radio") from exc
    dest = Path(dest)
    (dest / "wav").mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.endswith(".parquet"))
    chosen = [f for f in files if split in f.lower()] or files
    local = [hf_hub_download(REPO_ID, name, repo_type="dataset") for name in chosen]
    segments = []
    for path in local:
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "text"], batch_size=2000):
            for rec in batch.to_pylist():
                meta = parse_id(rec["id"])
                if meta:
                    segments.append({"segment_id": rec["id"], **meta, "text": rec["text"]})
    _write_csv(dest / "segments.csv", segments)
    pairs = build_pairs(segments)
    needed = {p[k] for p in pairs for k in ("instruction_id", "readback_id")}
    for path in local:
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "audio"], batch_size=200):
            for rec in batch.to_pylist():
                a = rec.get("audio")
                if rec["id"] in needed and isinstance(a, dict) and a.get("bytes"):
                    (dest / "wav" / f"{rec['id']}.wav").write_bytes(a["bytes"])
    _write_csv(dest / "pairs.csv", pairs)
    (dest / "SOURCE.json").write_text(json.dumps({
        "repo": REPO_ID, "split": split, "files": chosen, "segments": len(segments), "pairs": len(pairs),
        "licence": "CC BY-NC-SA 4.0"}, indent=2) + "\n")
    return dest


def make_demo_sample(dest: Path, results_dir: Path, out_dir: Path, n: int = 12) -> list[dict]:
    """Copy a small mix of real exchanges (alerted and not) into the repo for the app."""
    import shutil

    with (Path(results_dir) / "uwb_exchanges.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if (Path(dest) / "wav" / f"{r['instruction_id']}.wav").exists()
            and (Path(dest) / "wav" / f"{r['readback_id']}.wav").exists()]
    rows.sort(key=lambda r: (-len(r["instruction_values"].split()), r["pair_id"]))
    alerted = [r for r in rows if r.get("label_rules") != "correct"][: n // 2]
    quiet = [r for r in rows if r.get("label_rules") == "correct"][: n - len(alerted)]
    picked = sorted(alerted + quiet, key=lambda r: r["pair_id"])
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir / "wav", ignore_errors=True)
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)
    keep = ["pair_id", "instruction_id", "readback_id", "instruction", "readback", "instruction_values"]
    _write_csv(out_dir / "pairs.csv", [{k: r[k] for k in keep} for r in picked])
    for r in picked:
        for k in ("instruction_id", "readback_id"):
            shutil.copy(Path(dest) / "wav" / f"{r[k]}.wav", out_dir / "wav" / f"{r[k]}.wav")
    return picked


def load_pairs(dest: Path) -> list[dict]:
    path = Path(dest) / "pairs.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(dest: Path, model_dir: Path, results_dir: Path) -> dict:
    """Run every available method on the human transcripts of the real exchanges."""
    from .service import Checker

    pairs = load_pairs(dest)
    if not pairs:
        raise SystemExit("No real exchanges: run `uv run clearguard uwb-fetch` first.")
    checker = Checker(Path(model_dir))
    methods = [m for m, info in checker.methods().items() if info["available"] and m != "voice"]
    rows = []
    for p in pairs:
        row = dict(p)
        for m in methods:
            row[f"label_{m}"] = checker.check(p["instruction"], p["readback"], m)[0].label
        rows.append(row)
    results_dir = Path(results_dir)
    _write_csv(results_dir / "uwb_exchanges.csv", rows)
    report = {"exchanges": len(rows), "source": "UWB-ATCC test split, human transcripts", "alert_share": {},
              "labels": {}}
    for m in methods:
        c = Counter(r[f"label_{m}"] for r in rows)
        report["labels"][m] = dict(c)
        report["alert_share"][m] = round(1 - c["correct"] / len(rows), 3)
    human = score_human(results_dir, Path(dest).parent.parent / "annotation" / "real")
    if human:
        report["human_subset"] = human
    (results_dir / "uwb_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def sample_for_annotation(rows: list[dict], n: int = 30, seed: int = 2029, label_key: str = "label_rules") -> list[dict]:
    """Half alerted, half not alerted by the rules, so both kinds of error can be measured."""
    rng = random.Random(seed)
    alerted = [r for r in rows if r.get(label_key, "correct") != "correct"]
    quiet = [r for r in rows if r.get(label_key, "correct") == "correct"]
    k = min(n // 2, len(alerted))
    picked = rng.sample(alerted, k) + rng.sample(quiet, min(n - k, len(quiet)))
    rng.shuffle(picked)
    return [{"item_id": f"R{i + 1:02d}", "pair_id": r["pair_id"], "instruction": r["instruction"],
             "readback": r["readback"], "label": r.get(label_key, ""), "error_type": "real"}
            for i, r in enumerate(picked)]


def make_sheets(results_dir: Path, out_dir: Path, n: int = 30) -> list[Path]:
    from .annotation import make_sheets as write_sheets

    with (Path(results_dir) / "uwb_exchanges.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return write_sheets([], out_dir, items=sample_for_annotation(rows, n))


def score_human(results_dir: Path, annotation_dir: Path) -> dict | None:
    """Recall and precision of each method on the real exchanges the annotators labelled."""
    adjudicated = Path(annotation_dir) / "adjudicated.csv"
    exchanges = Path(results_dir) / "uwb_exchanges.csv"
    if not adjudicated.exists() or not exchanges.exists():
        return None
    with adjudicated.open(newline="", encoding="utf-8") as f:
        gold = {r["pair_id"]: r["majority_label"] for r in csv.DictReader(f) if r.get("majority_label")}
    with exchanges.open(newline="", encoding="utf-8") as f:
        rows = {r["pair_id"]: r for r in csv.DictReader(f)}
    from .metrics import mismatch_scores

    out = {"pairs": len(gold)}
    for key in [k for k in next(iter(rows.values())) if k.startswith("label_")]:
        y = [gold[p] for p in gold if p in rows]
        pred = [rows[p][key] for p in gold if p in rows]
        out[key[6:]] = mismatch_scores(y, pred)
    return out


def is_real_sample(annotation_dir: Path) -> bool:
    key = Path(annotation_dir) / "key.csv"
    if not key.exists():
        return False
    with key.open(newline="", encoding="utf-8") as f:
        return any(r.get("error_type") == "real" for r in csv.DictReader(f))


def write_report(results_dir: Path, annotation_dir: Path) -> dict:
    """Add the annotated scores to results/uwb_eval.json and write results/REAL.md."""
    results_dir, annotation_dir = Path(results_dir), Path(annotation_dir)
    path = results_dir / "uwb_eval.json"
    report = json.loads(path.read_text())
    human = score_human(results_dir, annotation_dir)
    if human:
        report["human_subset"] = human
        report["human_subset_note"] = (
            "30 real exchanges drawn (seed 2029) half from the alerts and half from the passes of an interim rule "
            "variant, labelled blind by three annotators; items without a majority label are left out. Because the "
            "sample is stratified, these are estimates on the sample, not on all exchanges.")
    path.write_text(json.dumps(report, indent=2) + "\n")
    agree_path = annotation_dir / "agreement.json"
    agree = json.loads(agree_path.read_text()) if agree_path.exists() else None

    def pct(x):
        return f"{100 * x:.1f}%"

    md = ["# Real recorded radio (UWB-ATCC)", "",
          f"{report['exchanges']} real controller-pilot exchanges (UWB-ATCC test split, human transcripts, "
          "speaker roles labelled).", "", f"## Alert share on all {report['exchanges']} exchanges", "",
          "| Method | Alerts |", "|---|---|"]
    md += [f"| {m} | {pct(v)} |" for m, v in report["alert_share"].items()]
    if human and agree:
        md += ["", "## Scores on real exchanges labelled by three annotators", "",
               f"Fleiss' kappa {agree['fleiss_kappa']}; all three agree on {agree['items_all_three_agree']}/"
               f"{agree['items_fully_labelled']}; {len(agree['items_without_majority'])} items have no majority and "
               f"are left out (n = {human['pairs']}).", "",
               "| Method | Mismatch recall | Mismatch precision |", "|---|---|---|"]
        for m, sc in human.items():
            if m == "pairs":
                continue
            md.append(f"| {m} | {pct(sc['recall'])} ({sc['tp']}/{sc['tp'] + sc['fn']}) | "
                      f"{pct(sc['precision'])} ({sc['tp']}/{sc['tp'] + sc['fp']}) |")
        md += ["", report["human_subset_note"]]
    (results_dir / "REAL.md").write_text("\n".join(md) + "\n")
    return report
