import pytest

from clearguard.rules import check_rules

CASES = [
    ("Emirates four one two, climb flight level two seven zero",
     "Climb flight level two seven zero, Emirates four one two", "correct"),
    ("Emirates four one two, climb flight level two seven zero",
     "Climb flight level three seven zero, Emirates four one two", "incorrect_value"),
    ("Emirates four one two, climb flight level two seven zero",
     "Climb flight level two seven zero, Emirates four two one", "incorrect_value"),
    ("Etihad six, turn left heading zero four five", "Right heading zero four five, Etihad six", "incorrect_value"),
    ("Etihad six, turn left heading zero four five", "Heading zero four five, Etihad six", "incomplete"),
    ("Gulf Air five, runway two seven left, cleared to land", "Roger, Gulf Air five", "incomplete"),
    ("Delta four, squawk four five two one", "Squawk four five two one", "incomplete"),
    ("Speedbird two seven, contact approach one two four decimal three five",
     "One twenty four point three five, Speedbird twenty seven", "correct"),
    ("Lufthansa niner, climb flight level one eight zero, squawk four five two one",
     "Squawk four five two one, Lufthansa niner", "incomplete"),
]


@pytest.mark.parametrize("instruction, readback, expected", CASES)
def test_rule_labels(instruction, readback, expected):
    result = check_rules(instruction, readback)
    assert result.label == expected
    assert result.alert == (expected != "correct")


def test_evidence_names_the_wrong_value():
    result = check_rules("Emirates four one two, climb flight level two seven zero",
                         "Climb flight level three seven zero, Emirates four one two")
    wrong = [e for e in result.evidence if e.status == "mismatch"]
    assert [(e.slot, e.instruction, e.readback) for e in wrong] == [("altitude", "FL270", "FL370")]
    assert "FL270" in result.reason and "FL370" in result.reason


def test_wrong_value_wins_over_missing_value():
    r = check_rules("Emirates one, climb flight level two seven zero, speed two five zero knots",
                    "Flight level three seven zero, Emirates one")
    assert r.label == "incorrect_value"


def test_real_uae_cases_from_official_reports():
    """Exchanges published by the UAE AAIS (see data/samples/sessions/uae_official_cases.json)."""
    dubai_2016 = check_rules("upon passing one thousand feet turn left track zero niner zero", "one zero nine")
    # The pilot read back only "one zero nine": no heading keyword, so rules-1.0 cannot pair the
    # number with the heading. It still raises an alert (heading 090 not read back).
    assert dubai_2016.label == "incomplete" and "090" in dubai_2016.reason
    abu_dhabi_2020 = check_rules("go around, follow the runway 31L procedure, climb four thousand feet",
                                 "Roger Etihad Niner Eight Seven Eight")
    assert abu_dhabi_2020.label == "incomplete"
    dubai_2022 = check_rules("Emirates five two four line up runway 30 right.",
                             "Line up runway 30 right Emirates five two four.")
    assert dubai_2022.label == "correct"  # the readback was right; the clearance was misunderstood


def test_unrecognised_value_cannot_be_verified_and_still_alerts():
    # "set transponder code" is not a phrase the extractor knows, so only the call sign is compared.
    r = check_rules("Shamrock four, set transponder code four six two one", "Code four six one two, Shamrock four")
    assert r.label == "correct"            # the label the evaluation scores is unchanged
    assert r.verified is False and r.alert is True
    assert r.reason.startswith("Cannot verify")


def test_recognised_value_is_verified():
    r = check_rules("Etihad one zero one, climb flight level two seven zero", "Climb flight level two seven zero, Etihad one zero one")
    assert r.label == "correct" and r.verified is True and r.alert is False
