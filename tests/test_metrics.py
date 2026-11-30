import pytest

from clearguard.metrics import cohen_kappa, fleiss_kappa, mismatch_scores


def test_mismatch_scores_merge_the_two_mismatch_labels():
    gold = ["correct", "incorrect_value", "incomplete", "incomplete", "correct"]
    pred = ["incomplete", "incomplete", "incorrect_value", "correct", "correct"]
    s = mismatch_scores(gold, pred)
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (2, 1, 1, 1)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["precision"] == pytest.approx(2 / 3)


def test_cohen_kappa_known_value():
    # 2x2 example: observed 0.7, expected 0.5 -> kappa 0.4
    a = ["x"] * 5 + ["y"] * 5
    b = ["x"] * 4 + ["y"] + ["x"] * 2 + ["y"] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_fleiss_kappa_perfect_and_hand_computed():
    assert fleiss_kappa([["correct"] * 3, ["incomplete"] * 3]) == pytest.approx(1.0)
    # items: (c,c,c), (c,c,i), (i,i,i), (i,v,v)
    ratings = [["correct"] * 3, ["correct", "correct", "incomplete"], ["incomplete"] * 3,
               ["incomplete", "incorrect_value", "incorrect_value"]]
    # P_i = 1, 1/3, 1, 1/3 -> P_bar = 2/3; p_j = 5/12, 5/12, 2/12 -> P_e = 54/144
    expected = (2 / 3 - 54 / 144) / (1 - 54 / 144)
    assert fleiss_kappa(ratings) == pytest.approx(expected)
