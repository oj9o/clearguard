"""Extract the comparable values (call sign, altitude, heading, ...) from one transmission.

The extractor runs on normalised text (see normalize.py) and uses small,
readable regular expressions. Each value is stored in a canonical form, so
"flight level 270" and "climbing 270" both become "FL270".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .normalize import normalize
from .phraseology import AIRLINES, RUNWAY_SIDES

_AIRLINE_RE = "|".join(sorted((re.escape(a) for a in AIRLINES), key=len, reverse=True))
CALLSIGN_RE = re.compile(rf"\b({_AIRLINE_RE}) (\d{{1,4}})\b")
FLIGHT_LEVEL_RE = re.compile(r"\bflight level (\d{2,3})\b")
ALTITUDE_VERB_RE = re.compile(
    r"\b(?:climb|climbing|descend|descending|maintain|maintaining|up to|down to)"
    r"(?: and maintain| and)?(?: to)? (\d{3,5})\b(?! knots)"
)
FEET_RE = re.compile(r"\b(\d{4,5}) feet\b")
HEADING_RE = re.compile(r"\b(?:heading|track) (\d{1,3})\b")
SPEED_RE = re.compile(r"\bspeed (\d{2,3})\b|\b(\d{2,3}) knots\b")
FREQUENCY_RE = re.compile(r"\b(1[1-3]\d\.\d{1,3})\b")
RUNWAY_RE = re.compile(
    r"\b(?:runway|cleared to land|cleared for takeoff|line up and wait) (\d{1,2})"
    r"(?: (left|right|center|centre|l|r|c))?\b"
)
SQUAWK_RE = re.compile(r"\bsquawk(?:ing)? (\d{4})\b")

_SIDE = {**RUNWAY_SIDES, "l": "L", "r": "R", "c": "C"}
_RUNWAY_WORDS = {"runway", "land", "takeoff", "wait"}


@dataclass(frozen=True)
class Value:
    canonical: str  # used for comparison, e.g. "FL270"
    text: str  # what was found in the normalised transcript, e.g. "flight level 270"


@dataclass
class Extraction:
    normalized: str
    values: dict[str, Value] = field(default_factory=dict)

    def get(self, slot: str) -> Value | None:
        return self.values.get(slot)


def _altitude(text: str) -> Value | None:
    # "upon passing one thousand feet" is a condition, not an altitude clearance.
    text = re.sub(r"\b(?:passing|leaving|through) (?:flight level )?\d{3,5}(?: feet)?\b", " ", text)
    m = FLIGHT_LEVEL_RE.search(text)
    if m:
        return Value(f"FL{int(m.group(1)):03d}", m.group(0))
    m = FEET_RE.search(text)
    if m:
        return Value(f"{int(m.group(1))} ft", m.group(0))
    m = ALTITUDE_VERB_RE.search(text)
    if m:
        number = int(m.group(1))
        if len(m.group(1)) == 3:  # "climbing 270" means flight level 270
            return Value(f"FL{number:03d}", m.group(0))
        return Value(f"{number} ft", m.group(0))
    return None


def _heading_and_direction(text: str) -> tuple[Value | None, Value | None]:
    m = HEADING_RE.search(text)
    if not m:
        return None, None
    heading = Value(f"{int(m.group(1)):03d}", m.group(0))
    before = text[: m.start()].split()
    after = text[m.end():].split()
    direction = None
    # Look back up to three words ("turn left heading", "turn left onto heading"),
    # but stop at a number so that "runway 27 left heading 090" is not a left turn.
    for i in range(len(before) - 1, max(len(before) - 4, -1), -1):
        word = before[i]
        if word[0].isdigit():
            break
        if word in ("left", "right"):
            runway_side = i >= 2 and before[i - 1][0].isdigit() and before[i - 2] in _RUNWAY_WORDS
            if not runway_side:
                direction = Value(word, f"{word} ... heading")
            break
    if direction is None and after and after[0] in ("left", "right"):
        direction = Value(after[0], f"heading ... {after[0]}")
    return heading, direction


def extract(transmission: str) -> Extraction:
    text = normalize(transmission)
    values: dict[str, Value] = {}

    m = CALLSIGN_RE.search(text)
    if m:
        values["callsign"] = Value(f"{AIRLINES[m.group(1)]}{int(m.group(2))}", m.group(0))

    altitude = _altitude(text)
    if altitude:
        values["altitude"] = altitude

    heading, direction = _heading_and_direction(text)
    if heading:
        values["heading"] = heading
    if direction:
        values["direction"] = direction

    m = SPEED_RE.search(text)
    if m:
        values["speed"] = Value(f"{int(m.group(1) or m.group(2))} kt", m.group(0))

    m = FREQUENCY_RE.search(text)
    if m:
        values["frequency"] = Value(f"{float(m.group(1)):.3f}", m.group(0))

    m = RUNWAY_RE.search(text)
    if m:
        side = _SIDE.get(m.group(2) or "", "")
        values["runway"] = Value(f"{int(m.group(1)):02d}{side}", m.group(0))

    m = SQUAWK_RE.search(text)
    if m:
        values["squawk"] = Value(m.group(1), m.group(0))

    return Extraction(normalized=text, values=values)
