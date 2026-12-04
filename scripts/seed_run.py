"""Score one trained DistilBERT on the frozen splits, alone and with the rule override.

    uv run clearguard train --bert --seed 1
    uv run python scripts/seed_run.py   # prints one JSON line starting with SEED_RESULT:

Used by .github/workflows/seeds.yml to measure how much the DistilBERT row varies with the
training seed and the hardware. Nothing in results/ is written.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clearguard.generator import read_csv  # noqa: E402
from clearguard.metrics import mismatch_scores  # noqa: E402
from clearguard.models import hybrid_label  # noqa: E402
from clearguard.rules import check_rules  # noqa: E402
from clearguard.service import Checker  # noqa: E402


def main() -> int:
    model = Checker(ROOT / "models").distilbert()
    if model is None:
        print("DistilBERT is not trained")
        return 1
    meta = json.loads((ROOT / "models" / "distilbert" / "clearguard_meta.json").read_text())
    out = {"version": model.version, "device": meta.get("device"), "seed": meta.get("seed")}
    for split in ("val", "test"):
        rows = read_csv(ROOT / "data" / "generated" / f"{split}.csv")
        probs = model.predict_proba([(r["instruction"], r["readback"]) for r in rows])
        alone = [max(p, key=p.get) for p in probs]
        with_rules = [hybrid_label(a, check_rules(r["instruction"], r["readback"])) for a, r in zip(alone, rows)]
        gold = [r["label"] for r in rows]
        out[split] = {"distilbert_alone": mismatch_scores(gold, alone),
                      "distilbert_rules": mismatch_scores(gold, with_rules)}
    print("SEED_RESULT:" + json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
