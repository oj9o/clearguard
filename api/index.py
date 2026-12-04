"""Vercel entry point: the same FastAPI app, with storage in /tmp.

Serverless functions have a read-only file system except /tmp, so the audit
database and the TF-IDF model live there. Each instance has its own /tmp, so the
page shows a note that the demo's audit log is temporary and per instance. The model is retrained at cold start
from the frozen training split with the C chosen on validation (16), which
gives the same model as `clearguard train`. DistilBERT and Whisper are too
large for a serverless function, so the page shows them as unavailable.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CLEARGUARD_DB", "/tmp/clearguard.sqlite")
os.environ.setdefault("CLEARGUARD_MODEL_DIR", "/tmp/models")
os.environ.setdefault("CLEARGUARD_DEMO_NOTE", "Online demo: each server instance keeps its own temporary audit log, "
                      "so checks and reviews can disappear or be listed by another instance. "
                      "Run ClearGuard locally for a reliable audit trail.")

from clearguard.api import create_app  # noqa: E402
from clearguard.generator import read_csv  # noqa: E402
from clearguard.models import TfidfLR  # noqa: E402

_model = Path(os.environ["CLEARGUARD_MODEL_DIR"]) / "tfidf_lr.joblib"
if not _model.exists():
    try:
        TfidfLR(C=16.0).fit(read_csv(ROOT / "data" / "generated" / "train.csv")).save(_model)
    except Exception as exc:  # the rules still work without the model
        print("TF-IDF model not trained:", exc)

app = create_app()
