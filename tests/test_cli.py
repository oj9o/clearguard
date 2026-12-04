"""The command line: a normal check, and a clear message for a method that is not installed."""

import json

import pytest

from clearguard.cli import main

INSTR = "Emirates four one two, climb flight level two seven zero"
WRONG = "Climb flight level three seven zero, Emirates four one two"


def test_check_prints_the_result(capsys, tmp_path):
    main(["check", INSTR, WRONG, "--models", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert out["label"] == "incorrect_value" and out["model_version"] == "rules-1.0"


def test_missing_model_is_a_message_not_a_traceback(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["check", INSTR, WRONG, "--method", "tfidf_lr", "--models", str(tmp_path / "none")])
    assert str(exc.value) == "error: The TF-IDF model is not trained yet. Run: clearguard train"
