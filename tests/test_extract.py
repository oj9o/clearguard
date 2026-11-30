from clearguard.extract import extract


def values(text):
    return {k: v.canonical for k, v in extract(text).values.items()}


def test_callsign_and_flight_level():
    assert values("Emirates four one two, climb flight level two seven zero") == {
        "callsign": "UAE412", "altitude": "FL270"}


def test_altitude_without_flight_level_words():
    assert values("climbing two seventy, Emirates four twelve")["altitude"] == "FL270"
    assert values("descend and maintain one zero thousand")["altitude"] == "10000 ft"


def test_speed_is_not_taken_as_altitude():
    v = values("maintain two five zero knots")
    assert v == {"speed": "250 kt"}


def test_heading_with_turn_direction():
    v = values("Etihad one zero one, turn left heading zero niner zero")
    assert v["heading"] == "090" and v["direction"] == "left"


def test_runway_side_is_not_a_turn_direction():
    v = values("runway two seven left, heading one eight zero")
    assert v["runway"] == "27L" and "direction" not in v


def test_callsign_number_before_direction_is_not_a_runway():
    v = values("Delta one tree one, right heading one four zero")
    assert v["direction"] == "right"


def test_frequency_runway_squawk():
    v = values("contact tower one one eight decimal seven, runway zero niner, squawk seven two one four")
    assert v["frequency"] == "118.700" and v["runway"] == "09" and v["squawk"] == "7214"


def test_multiword_airline():
    assert values("cleared to land runway 27L, gulf air 5")["callsign"] == "GFA5"
