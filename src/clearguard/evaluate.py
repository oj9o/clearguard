"""Final comparison of the methods on the frozen test set.

Model choices (TF-IDF regularisation, DistilBERT epoch) are made on the
validation split during training. This script only applies the saved models,
so the test set is used for measurement, not for tuning.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from . import bert
from .generator import read_csv
from .metrics import confusion, mismatch_scores
from .models import TfidfLR, hybrid_label
from .rules import check_rules
from .service import METHOD_NAMES, RULES_VERSION

TARGETS = {"recall": 0.90, "precision": 0.85}


def predict_all(rows: list[dict], model_dir: Path) -> dict[str, dict]:
    pairs = [(r["instruction"], r["readback"]) for r in rows]
    rules = [check_rules(i, rb) for i, rb in pairs]
    out = {"rules": {"version": RULES_VERSION, "pred": [r.label for r in rules]}}

    tfidf_path = Path(model_dir) / "tfidf_lr.joblib"
    if tfidf_path.exists():
        model = TfidfLR.load(tfidf_path)
        out["tfidf_lr"] = {"version": model.version, "pred": model.predict(pairs)}

    bert_dir = Path(model_dir) / "distilbert"
    if bert.available(bert_dir):
        model = bert.DistilBertClassifier(bert_dir)
        raw = model.predict(pairs)
        out["distilbert_rules"] = {"version": model.version,
                                   "pred": [hybrid_label(p, r) for p, r in zip(raw, rules)]}
    return out


def evaluate(data_dir: Path, model_dir: Path, results_dir: Path, annotation_dir: Path | None = None) -> dict:
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_manifest": json.loads((data_dir / "MANIFEST.json").read_text()),
        "targets": TARGETS,
        "splits": {},
    }
    test_rows = None
    for split in ("val", "test"):
        rows = read_csv(data_dir / f"{split}.csv")
        start = time.perf_counter()
        preds = predict_all(rows, model_dir)
        elapsed = time.perf_counter() - start
        gold = [r["label"] for r in rows]
        report["splits"][split] = {
            m: {"name": METHOD_NAMES[m], "version": p["version"], **mismatch_scores(gold, p["pred"]),
                "confusion": confusion(gold, p["pred"])}
            for m, p in preds.items()
        }
        report["splits"][split]["_seconds_all_methods"] = round(elapsed, 2)
        if split == "test":
            test_rows, test_preds = rows, preds

    # Per-pair predictions on the test set, for error analysis.
    with (results_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["pair_id", "instruction", "readback", "label", "error_type", "hard_case"] + list(test_preds)
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(test_rows):
            w.writerow({**{k: r[k] for k in fields[:6]}, **{m: p["pred"][i] for m, p in test_preds.items()}})

    (results_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (results_dir / "RESULTS.md").write_text(render_markdown(report))
    if annotation_dir:
        human = score_human_subset(results_dir, Path(annotation_dir))
        if human:
            report["human_subset"] = human
    return report


def score_human_subset(results_dir: Path, annotation_dir: Path) -> dict | None:
    """Score the saved test predictions against the annotators' majority labels.

    Uses results/test_predictions.csv, so models do not need to be loaded again
    (DistilBERT predictions come from the machine where it was trained).
    """
    results_dir, annotation_dir = Path(results_dir), Path(annotation_dir)
    adjudicated = annotation_dir / "adjudicated.csv"
    predictions = results_dir / "test_predictions.csv"
    if not adjudicated.exists() or not predictions.exists():
        return None
    with adjudicated.open(newline="", encoding="utf-8") as f:
        human = {r["pair_id"]: r["majority_label"] for r in csv.DictReader(f) if r["majority_label"]}
    with predictions.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["pair_id"] in human]
    methods = [m for m in METHOD_NAMES if rows and m in rows[0]]
    gold = [human[r["pair_id"]] for r in rows]
    out = {m: {"name": METHOD_NAMES[m], **mismatch_scores(gold, [r[m] for r in rows])} for m in methods}
    out["_agreement"] = json.loads((annotation_dir / "agreement.json").read_text())
    metrics_path = results_dir / "metrics.json"
    report = json.loads(metrics_path.read_text())
    report["human_subset"] = out
    metrics_path.write_text(json.dumps(report, indent=2) + "\n")
    (results_dir / "RESULTS.md").write_text(render_markdown(report))
    return out


def _fmt(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_markdown(report: dict) -> str:
    lines = ["# ClearGuard results", "",
             f"Generated {report['created_at']} by `clearguard evaluate`. Targets: mismatch recall "
             f"≥ {_fmt(TARGETS['recall'])}, alert precision ≥ {_fmt(TARGETS['precision'])}.", ""]
    for split, title in (("test", "Frozen test set (unseen phrasing and airlines)"), ("val", "Validation set")):
        s = report["splits"][split]
        methods = [m for m in s if not m.startswith("_")]
        n = s[methods[0]]["n"]
        pos = s[methods[0]]["tp"] + s[methods[0]]["fn"]
        lines += [f"## {title}", "", f"{n} pairs, {pos} labelled mismatches.", "",
                  "| Method | Mismatch recall | Alert precision |",
                  "|---|---|---|"]
        for m in methods:
            r = s[m]
            lines.append(f"| {r['name']} | {_fmt(r['recall'])} | {_fmt(r['precision'])} |")
        lines.append("")
    if "human_subset" in report:
        h = report["human_subset"]
        a = h["_agreement"]
        methods = [m for m in h if not m.startswith("_")]
        lines += ["## Human-labelled test subset (majority of three annotators)", "",
                  f"Fleiss' kappa = {a['fleiss_kappa']} over {a['items_fully_labelled']} items; "
                  f"majority label equals generated label for {_fmt(a['majority_vs_generated_agreement'])}.", "",
                  "| Method | Mismatch recall | Alert precision | n |", "|---|---|---|---|"]
        for m in methods:
            r = h[m]
            lines.append(f"| {r['name']} | {_fmt(r['recall'])} | {_fmt(r['precision'])} | {r['n']} |")
        lines.append("")
    return "\n".join(lines)
