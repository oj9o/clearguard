from clearguard.models import TfidfLR, hybrid_label
from clearguard.rules import check_rules


def test_tfidf_trains_saves_and_loads(small_data, tmp_path):
    model = TfidfLR(C=4).fit(small_data["train"])
    pairs = [(r["instruction"], r["readback"]) for r in small_data["val"][:10]]
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = TfidfLR.load(path)
    assert loaded.version == model.version
    assert loaded.predict(pairs) == model.predict(pairs)
    probs = loaded.predict_proba(pairs[:1])[0]
    assert set(probs) == {"correct", "incorrect_value", "incomplete"}
    assert abs(sum(probs.values()) - 1) < 1e-6


def test_rule_evidence_overrides_model_only_for_clear_value_mismatch():
    wrong = check_rules("Emirates four one two, climb flight level two seven zero",
                        "Climb flight level three seven zero, Emirates four one two")
    assert hybrid_label("correct", wrong) == "incorrect_value"
    missing = check_rules("Etihad six, turn left heading zero four five", "Heading zero four five, Etihad six")
    assert hybrid_label("correct", missing) == "correct"  # the model decides when nothing is clearly wrong
