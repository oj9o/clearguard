"""The evaluation on a small generated sample, with and without a trained model."""

import csv
import json

from clearguard.evaluate import evaluate
from clearguard.models import TfidfLR


def _data(tmp_path, small_data):
    data = tmp_path / "data"
    data.mkdir()
    for split in ("val", "test"):
        rows = small_data[split]
        with (data / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (data / "MANIFEST.json").write_text(json.dumps({"seed": 1}))
    return data


def test_rules_only_without_models(tmp_path, small_data):
    report = evaluate(_data(tmp_path, small_data), tmp_path / "no-models", tmp_path / "results")
    assert set(k for k in report["splits"]["test"] if not k.startswith("_")) == {"rules"}
    test = report["splits"]["test"]["rules"]
    assert test["n"] == 120 and test["tp"] + test["fn"] + test["fp"] + test["tn"] == 120
    written = json.loads((tmp_path / "results" / "metrics.json").read_text())
    assert written["splits"]["test"]["rules"]["recall"] == test["recall"]
    assert (tmp_path / "results" / "test_predictions.csv").exists()


def test_trained_tfidf_is_scored(tmp_path, small_data):
    models = tmp_path / "models"
    TfidfLR(C=4.0).fit(small_data["train"]).save(models / "tfidf_lr.joblib")
    report = evaluate(_data(tmp_path, small_data), models, tmp_path / "results")
    assert report["splits"]["test"]["tfidf_lr"]["version"].startswith("tfidf-lr-C4")
