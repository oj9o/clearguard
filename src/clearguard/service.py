"""One entry point for the app: check a pair with the chosen method.

The evidence table always comes from the rules, so a reviewer can see which
values were found, whichever method made the decision.
"""

from __future__ import annotations

from pathlib import Path

from . import bert
from .models import TfidfLR, hybrid_label
from .rules import CheckResult, check_rules

RULES_VERSION = "rules-1.0"

METHOD_NAMES = {
    "rules": "Deterministic rules",
    "tfidf_lr": "TF-IDF + Logistic Regression",
    "distilbert_rules": "DistilBERT + rule verification",
}


class Checker:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._tfidf: TfidfLR | None = None
        self._bert = None

    # Models are loaded on first use and reloaded if the files appear later.
    def tfidf(self) -> TfidfLR | None:
        path = self.model_dir / "tfidf_lr.joblib"
        if self._tfidf is None and path.exists():
            self._tfidf = TfidfLR.load(path)
        return self._tfidf

    def distilbert(self):
        path = self.model_dir / "distilbert"
        if self._bert is None and bert.available(path):
            self._bert = bert.DistilBertClassifier(path)
        return self._bert

    def methods(self) -> dict[str, dict]:
        return {
            "rules": {"name": METHOD_NAMES["rules"], "available": True, "version": RULES_VERSION},
            "tfidf_lr": {
                "name": METHOD_NAMES["tfidf_lr"],
                "available": self.tfidf() is not None,
                "version": self.tfidf().version if self.tfidf() else None,
            },
            "distilbert_rules": {
                "name": METHOD_NAMES["distilbert_rules"],
                "available": bert.available(self.model_dir / "distilbert"),
                "version": None,
            },
        }

    def _model(self, method: str):
        if method == "tfidf_lr":
            model = self.tfidf()
            if model is None:
                raise LookupError("The TF-IDF model is not trained yet. Run: clearguard train")
            return model
        if method == "distilbert_rules":
            model = self.distilbert()
            if model is None:
                raise LookupError("DistilBERT is not installed or trained. See README, section Install (Optional DistilBERT model).")
            return model
        raise ValueError(f"Unknown method: {method}")

    def decide(self, pairs: list[tuple[str, str]], method: str = "rules"):
        """Labels for many pairs with one method: the single code path used by the app and the evaluation.

        Returns (rules results, labels, class probabilities or None, version)."""
        rules = [check_rules(i, rb) for i, rb in pairs]
        if method == "rules":
            return rules, [r.label for r in rules], None, RULES_VERSION
        model = self._model(method)
        probs = model.predict_proba(pairs) if pairs else []
        labels = [max(p, key=p.get) for p in probs]
        if method == "distilbert_rules":  # rule verification: a rule mismatch overrides the model
            labels = [hybrid_label(lab, r) for lab, r in zip(labels, rules)]
        return rules, labels, probs, model.version

    def check(self, instruction: str, readback: str, method: str = "rules") -> tuple[CheckResult, str]:
        """Return the result and the version string of the method that produced it."""
        rules, labels, probs, version = self.decide([(instruction, readback)], method)
        result = rules[0]
        if method == "rules":
            return result, version
        label, probs = labels[0], probs[0]
        rules_label = result.label
        result.label = label
        result.alert = label != "correct"
        result.method = method
        result.confidence = round(probs.get(label, 0.0), 3)
        if result.alert and rules_label == "correct":
            # A model-only alert: the evidence (from the rules) shows no differing or missing value.
            result.reason = (f"Flagged by the model ({label}); the rules found no differing or missing value. "
                             "Listen to the exchange.")
        elif label != rules_label:
            result.reason = f"Model decision ({label}); the rules alone gave {rules_label}. " + result.reason
        return result, version
