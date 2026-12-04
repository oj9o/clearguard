"""Intervals, the paired test and the committed uncertainty file."""

import importlib.util
from pathlib import Path

from clearguard.uncertainty import build, dumps, mcnemar_exact, wilson, with_override

ROOT = Path(__file__).resolve().parents[1]


def test_wilson_matches_known_values():
    assert wilson(10, 14) == [0.4535, 0.8828]
    assert wilson(0, 0) == [0.0, 0.0]
    low, high = wilson(193, 232)
    assert low < 193 / 232 < high


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == 0.0312  # 2 * (1/2)**6
    assert mcnemar_exact(5, 5) == 1.0


def test_override_only_forces_a_rule_mismatch():
    assert with_override("correct", "incorrect_value") == "incorrect_value"
    assert with_override("correct", "incomplete") == "correct"
    assert with_override("incomplete", "correct") == "incomplete"


def test_committed_file_matches_the_prediction_files():
    assert (ROOT / "results" / "uncertainty.json").read_text() == dumps(build(ROOT))
