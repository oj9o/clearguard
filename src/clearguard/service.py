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

    def check(self, instruction: str, readback: str, method: str = "rules") -> tuple[CheckResult, str]:
        """Return the result and the version string of the method that produced it."""
        result = check_rules(instruction, readback)
        if method == "rules":
            return result, RULES_VERSION
        if method == "tfidf_lr":
            model = self.tfidf()
            if model is None:
                raise LookupError("The TF-IDF model is not trained yet. Run: clearguard train")
            probs = model.predict_proba([(instruction, readback)])[0]
            version = model.version
            label = max(probs, key=probs.get)
        elif method == "distilbert_rules":
            model = self.distilbert()
            if model is None:
                raise LookupError("DistilBERT is not installed or trained. See README, section Install (Optional DistilBERT model).")
            probs = model.predict_proba([(instruction, readback)])[0]
            version = model.version
            label = hybrid_label(max(probs, key=probs.get), result)
        else:
            raise ValueError(f"Unknown method: {method}")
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
