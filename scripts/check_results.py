"""Check that the committed results reproduce: re-run the evaluation and compare.

    uv run clearguard train
    uv run python scripts/check_results.py

Scores every method that is available (rules and TF-IDF always; DistilBERT only if its
model is installed) on the frozen validation and test sets, in a temporary folder, and
compares each one with results/metrics.json. Any difference in a count, a score or the
data hashes fails with exit code 1. Run in GitHub Actions on every push, before anything
can rewrite results/, so the committed file is the reference. tests/test_check_results.py
shows that the comparison fails when one number changes.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clearguard.evaluate import evaluate  # noqa: E402

KEYS = ("recall", "precision", "tp", "fn", "fp", "tn", "n", "confusion")


def compare(committed: dict, fresh: dict) -> tuple[list[str], list[str]]:
    """Return (problems, checked): every difference between a fresh run and the committed results."""
    problems, checked = [], []
    if fresh["data_manifest"] != committed["data_manifest"]:
        problems.append("data manifest (file hashes or seed) differs")
    for split in ("val", "test"):
        for method, scores in fresh["splits"][split].items():
            if method.startswith("_"):
                continue
            before = committed["splits"][split].get(method)
            if before is None:
                problems.append(f"{split}/{method}: not in results/metrics.json")
                continue
            for key in KEYS:
                if scores.get(key) != before.get(key):
                    problems.append(f"{split}/{method}/{key}: committed {before.get(key)!r}, now {scores.get(key)!r}")
            checked.append(f"{split}/{method}")
    return problems, checked


def main() -> int:
    committed = json.loads((ROOT / "results" / "metrics.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        results, annotation = Path(tmp) / "results", Path(tmp) / "annotation"
        results.mkdir()
        shutil.copytree(ROOT / "annotation", annotation)
        evaluate(ROOT / "data" / "generated", ROOT / "models", results, annotation)
        fresh = json.loads((results / "metrics.json").read_text())
    problems, checked = compare(committed, fresh)
    if problems:
        print("Results do NOT reproduce:\n  " + "\n  ".join(problems))
        return 1
    print("Results reproduce exactly for: " + ", ".join(checked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
