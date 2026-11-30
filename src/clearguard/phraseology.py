"""Aviation vocabulary used by the normaliser, the extractor and the data generator.

The word lists follow ICAO/FAA radiotelephony conventions: digits are spoken one by
one, "niner", "tree" and "fife" are accepted spellings of 9, 3 and 5, and
"decimal" separates the parts of a radio frequency. Grouped forms such as
"two seventy" are not standard phraseology, but pilots use them, so the
normaliser accepts them too.
"""

DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "tree": "3",
    "four": "4",
    "five": "5",
    "fife": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "niner": "9",
}

TEEN_WORDS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

TENS_WORDS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

MULTIPLIER_WORDS = {"hundred": 100, "thousand": 1000}

DECIMAL_WORDS = {"decimal", "point"}

# Airline radiotelephony designators (telephony name -> ICAO code).
# The extractor knows all of them; the generator gives each data split its own
# airlines so that no call sign appears in more than one split.
AIRLINES = {
    "emirates": "UAE",
    "etihad": "ETD",
    "speedbird": "BAW",
    "lufthansa": "DLH",
    "delta": "DAL",
    "united": "UAL",
    "qatari": "QTR",
    "saudia": "SVA",
    "turkish": "THY",
    "gulf air": "GFA",
    "oman air": "OMA",
    "sky dubai": "FDB",
    "skydubai": "FDB",
    "arabia": "ABY",
    "kuwaiti": "KAC",
    "shamrock": "EIN",
    "air india": "AIC",
    # common in the ATCO2 real-radio recordings (Prague, Brno, Sion)
    "ryan air": "RYR",
    "ryanair": "RYR",
    "easy": "EZY",
    "wizz air": "WZZ",
    "swiss": "SWR",
    "air france": "AFR",
    "klm": "KLM",
    "austrian": "AUA",
    "eurowings": "EWG",
    "csa": "CSA",
    "time air": "TMA",
}

RUNWAY_SIDES = {"left": "L", "right": "R", "center": "C", "centre": "C"}

# Values that can be compared between an instruction and its readback.
SLOTS = ("callsign", "altitude", "heading", "direction", "speed", "frequency", "runway", "squawk")

# Human-readable names, used in the evidence table of the web app.
SLOT_LABELS = {
    "callsign": "Call sign",
    "altitude": "Altitude / flight level",
    "heading": "Heading",
    "direction": "Turn direction",
    "speed": "Speed",
    "frequency": "Frequency",
    "runway": "Runway",
    "squawk": "Squawk code",
}

LABELS = ("correct", "incorrect_value", "incomplete")
MISMATCH_LABELS = ("incorrect_value", "incomplete")
