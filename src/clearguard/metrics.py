"""Evaluation and agreement metrics.

The two reported metrics treat "incorrect_value" and "incomplete" as positives
(a mismatch that should raise an alert) and "correct" as negative:

* mismatch recall    = mismatches that raised an alert / all labelled mismatches
* alert precision    = alerts that were real mismatches / all alerts
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from .phraseology import LABELS, MISMATCH_LABELS


def is_alert(label: str) -> bool:
    return label in MISMATCH_LABELS


def mismatch_scores(gold: list[str], pred: list[str]) -> dict:
    tp = sum(is_alert(g) and is_alert(p) for g, p in zip(gold, pred))
    fn = sum(is_alert(g) and not is_alert(p) for g, p in zip(gold, pred))
    fp = sum(not is_alert(g) and is_alert(p) for g, p in zip(gold, pred))
    tn = sum(not is_alert(g) and not is_alert(p) for g, p in zip(gold, pred))
    return {
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "n": len(gold),
    }


def confusion(gold: list[str], pred: list[str]) -> dict[str, dict[str, int]]:
    table = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        table[g][p] += 1
    return table


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def fleiss_kappa(ratings: list[list[str]], categories=LABELS) -> float:
    """ratings[i] holds the labels that all raters gave to item i."""
    n_items = len(ratings)
    n_raters = len(ratings[0])
    counts = [[item.count(c) for c in categories] for item in ratings]
    p_items = [(sum(x * x for x in row) - n_raters) / (n_raters * (n_raters - 1)) for row in counts]
    p_bar = sum(p_items) / n_items
    p_cat = [sum(row[j] for row in counts) / (n_items * n_raters) for j in range(len(categories))]
    p_e = sum(p * p for p in p_cat)
    return 1.0 if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def pairwise_cohen(raters: dict[str, list[str]]) -> dict[str, float]:
    return {f"{x} vs {y}": cohen_kappa(raters[x], raters[y]) for x, y in combinations(sorted(raters), 2)}
