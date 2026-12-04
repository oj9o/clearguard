"""Learned baselines.

* TF-IDF + Logistic Regression: a bag-of-words model over both transmissions.
  It is fast and transparent, but it cannot compare two numbers directly, so it
  tests how far surface patterns alone can go.
* DistilBERT (see bert.py) is optional and needs PyTorch.

DistilBERT is combined with the rules in `hybrid_label`: when the rules find a
value that is clearly read back differently (both values extracted and
different), that evidence overrides the model. Otherwise the model decides,
which helps when unusual wording stops the rules from finding a value. TF-IDF is
served bare; results/uncertainty.json also scores TF-IDF with the same override
(a post-hoc ablation), so the effect of the override and of the model can be
told apart.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .normalize import normalize
from .phraseology import LABELS
from .rules import CheckResult


def pair_text(instruction: str, readback: str) -> str:
    """One string per pair; prefixes keep instruction and readback words apart."""
    instr = " ".join("i_" + t for t in normalize(instruction).split())
    rb = " ".join("r_" + t for t in normalize(readback).split())
    return f"{instr} || {rb}"


class TfidfLR:
    name = "tfidf_lr"

    def __init__(self, C: float = 4.0):
        self.C = C
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"\S+")),
                            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3)),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(C=C, max_iter=2000)),
            ]
        )
        self.version = "untrained"

    def fit(self, rows: list[dict]) -> "TfidfLR":
        X = [pair_text(r["instruction"], r["readback"]) for r in rows]
        y = [r["label"] for r in rows]
        self.pipeline.fit(X, y)
        digest = hashlib.sha256("".join(X).encode()).hexdigest()[:8]
        self.version = f"tfidf-lr-C{self.C:g}-{digest}"
        return self

    def predict_proba(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        X = [pair_text(i, r) for i, r in pairs]
        probs = self.pipeline.predict_proba(X)
        classes = list(self.pipeline.classes_)
        return [{c: float(p[classes.index(c)]) for c in LABELS} for p in probs]

    def predict(self, pairs: list[tuple[str, str]]) -> list[str]:
        return [max(p, key=p.get) for p in self.predict_proba(pairs)]

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "version": self.version, "C": self.C}, path)

    @classmethod
    def load(cls, path: Path) -> "TfidfLR":
        data = joblib.load(path)
        model = cls(C=data["C"])
        model.pipeline, model.version = data["pipeline"], data["version"]
        return model


def tune_tfidf(train: list[dict], val: list[dict], grid=(0.5, 1.0, 4.0, 16.0)) -> tuple[TfidfLR, dict]:
    """Choose the regularisation strength C on validation data only."""
    from .metrics import mismatch_scores

    scores = {}
    best, best_f = None, -1.0
    for C in grid:
        model = TfidfLR(C=C).fit(train)
        pred = model.predict([(r["instruction"], r["readback"]) for r in val])
        s = mismatch_scores([r["label"] for r in val], pred)
        # F1 balances the two targets (recall and precision) when choosing C.
        f1 = 0.0 if s["recall"] + s["precision"] == 0 else 2 * s["recall"] * s["precision"] / (s["recall"] + s["precision"])
        scores[C] = {**s, "f1": f1}
        if f1 > best_f:
            best, best_f = model, f1
    return best, scores


def hybrid_label(model_label: str, rules_result: CheckResult) -> str:
    if any(e.status == "mismatch" for e in rules_result.evidence):
        return "incorrect_value"
    return model_label

