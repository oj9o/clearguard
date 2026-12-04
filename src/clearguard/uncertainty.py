"""Uncertainty and ablation, computed only from committed prediction files.

    uv run python scripts/uncertainty.py          # writes results/uncertainty.json
    uv run python scripts/uncertainty.py --check  # fails if the committed file differs

Nothing is retrained and no test label is looked at again: every number comes from
results/test_predictions.csv, results/uwb_exchanges.csv, results/voice_transcripts.csv
and annotation/real/adjudicated.csv.

* Wilson 95% intervals for every recall and precision.
* TF-IDF + rules: TF-IDF with the same rule override that DistilBERT gets (a value the
  rules extract from both messages and find different forces `incorrect_value`). This is
  a post-hoc ablation, added after the test set was scored, so the effect of the override
  can be told apart from the effect of the model.
* An exact McNemar test (two-sided binomial on the discordant pairs) for paired
  comparisons on the same items.
* The same 40 voice-test pairs scored on the typed text, to separate the cost of
  transcription from the cost of the comparison itself.
* Post-hoc: the rules with "cannot verify" counted as an alert (no instruction value other
  than the call sign was recognised). The labels are unchanged; only alerts are counted.
"""

from __future__ import annotations

import csv
import json
from math import comb, sqrt
from pathlib import Path

from .metrics import is_alert, mismatch_scores
from .rules import check_rules

METHODS = ("rules", "tfidf_lr", "tfidf_rules", "distilbert_rules")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for k successes out of n, as [low, high]."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b and c are the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def with_override(model_label: str, rules_label: str) -> str:
    """The rule override of models.hybrid_label: the rules return incorrect_value exactly when they
    extracted a value from both messages and found it different."""
    return "incorrect_value" if rules_label == "incorrect_value" else model_label


def scored(gold: list[str], pred: list[str]) -> dict:
    s = mismatch_scores(gold, pred)
    s["recall_ci"] = wilson(s["tp"], s["tp"] + s["fn"])
    s["precision_ci"] = wilson(s["tp"], s["tp"] + s["fp"])
    s["recall"], s["precision"] = round(s["recall"], 4), round(s["precision"], 4)
    return s


def _read(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _block(gold: list[str], preds: dict[str, list[str]]) -> dict:
    out = {m: scored(gold, preds[m]) for m in METHODS if m in preds}
    pos = [i for i, g in enumerate(gold) if is_alert(g)]
    neg = [i for i, g in enumerate(gold) if not is_alert(g)]
    pairs = {}
    for a, b in (("distilbert_rules", "tfidf_rules"), ("distilbert_rules", "rules"), ("tfidf_rules", "tfidf_lr")):
        if a in preds and b in preds:
            pa, pb = preds[a], preds[b]
            pairs[f"{a} vs {b}"] = {
                "recall_p": mcnemar_exact(sum(is_alert(pa[i]) and not is_alert(pb[i]) for i in pos),
                                          sum(is_alert(pb[i]) and not is_alert(pa[i]) for i in pos)),
                "false_alert_p": mcnemar_exact(sum(is_alert(pa[i]) and not is_alert(pb[i]) for i in neg),
                                               sum(is_alert(pb[i]) and not is_alert(pa[i]) for i in neg)),
            }
    out["mcnemar"] = pairs
    return out


def build(root: Path) -> dict:
    root = Path(root)
    test = _read(root / "results" / "test_predictions.csv")
    preds = {m: [r[m] for r in test] for m in ("rules", "tfidf_lr", "distilbert_rules")}
    preds["tfidf_rules"] = [with_override(r["tfidf_lr"], r["rules"]) for r in test]
    out = {
        "note": "Computed from committed prediction files only. tfidf_rules is a post-hoc ablation.",
        "test": _block([r["label"] for r in test], preds),
    }

    exchanges = {r["pair_id"]: r for r in _read(root / "results" / "uwb_exchanges.csv")}
    gold = {r["pair_id"]: r["majority_label"] for r in _read(root / "annotation" / "real" / "adjudicated.csv")
            if r.get("majority_label")}
    ids = [p for p in gold if p in exchanges]
    real = {m: [exchanges[p][f"label_{m}"] for p in ids] for m in ("rules", "tfidf_lr", "distilbert_rules")}
    real["tfidf_rules"] = [with_override(exchanges[p]["label_tfidf_lr"], exchanges[p]["label_rules"]) for p in ids]
    out["real_annotated"] = {"pairs": len(ids), "excluded_no_majority": len(_read(
        root / "annotation" / "real" / "adjudicated.csv")) - len(gold), **_block([gold[p] for p in ids], real)}

    gold_t = [r["label"] for r in test]
    alerts = [r["rules"] != "correct" or not check_rules(r["instruction"], r["readback"]).verified for r in test]
    as_labels = ["incomplete" if a else "correct" for a in alerts]  # alert / no alert, for scoring
    out["test_rules_cannot_verify_post_hoc"] = {
        "cannot_verify": sum(1 for r, a in zip(test, alerts) if a and r["rules"] == "correct"),
        **scored(gold_t, as_labels),
    }

    voice = _read(root / "results" / "voice_transcripts.csv")
    by_id = {r["pair_id"]: r for r in test}
    typed = [by_id[v["pair_id"]] for v in voice]
    vgold = [v["label"] for v in voice]
    out["voice_same_pairs"] = {
        "pairs": len(voice),
        "typed": {m: scored(vgold, [t[m] for t in typed]) for m in ("rules", "tfidf_lr", "distilbert_rules")},
        "spoken": {m: scored(vgold, [v[m] for v in voice]) for m in ("rules", "tfidf_lr", "distilbert_rules")},
    }
    return out


def dumps(data: dict) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"
