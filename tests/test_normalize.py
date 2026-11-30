import pytest

from clearguard.normalize import normalize


@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("flight level two seven zero", "flight level 270"),
        ("heading zero niner zero", "heading 090"),
        ("tree fife niner", "359"),
        ("two seventy", "270"),
        ("one twenty four point three five", "124.35"),
        ("one two four decimal three five", "124.35"),
        ("one zero thousand feet", "10000 feet"),
        ("ten thousand feet", "10000 feet"),
        ("four thousand five hundred feet", "4500 feet"),
        ("flight level three hundred", "flight level 300"),
        ("two oh five", "205"),
        ("squawk forty five twenty one", "squawk 4521"),
        ("FL270", "flight level 270"),
        ("RWY 27L", "runway 27 l"),
        ("uh climb, please", "climb"),
    ],
)
def test_spoken_numbers_become_digits(spoken, expected):
    assert normalize(spoken) == expected


def test_comma_keeps_two_numbers_apart():
    assert normalize("flight level two seven zero, two five zero knots") == "flight level 270 250 knots"
