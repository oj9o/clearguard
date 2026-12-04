"""The results check must be able to fail: one changed number has to be reported."""

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_results", ROOT / "scripts" / "check_results.py")
check_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_results)

COMMITTED = json.loads((ROOT / "results" / "metrics.json").read_text())


def test_identical_results_pass():
    problems, checked = check_results.compare(COMMITTED, copy.deepcopy(COMMITTED))
    assert problems == []
    assert "test/rules" in checked and "val/tfidf_lr" in checked


def test_one_changed_number_fails():
    fresh = copy.deepcopy(COMMITTED)
    fresh["splits"]["val"]["rules"]["recall"] = 0.5
    problems, _ = check_results.compare(COMMITTED, fresh)
    assert problems == ["val/rules/recall: committed 1.0, now 0.5"]


def test_changed_data_fails():
    fresh = copy.deepcopy(COMMITTED)
    fresh["data_manifest"] = {"seed": -1}
    problems, _ = check_results.compare(COMMITTED, fresh)
    assert any("data manifest" in p for p in problems)


def test_method_missing_from_committed_fails():
    fresh = copy.deepcopy(COMMITTED)
    fresh["splits"]["test"]["new_method"] = fresh["splits"]["test"]["rules"]
    problems, _ = check_results.compare(COMMITTED, fresh)
    assert "test/new_method: not in results/metrics.json" in problems
