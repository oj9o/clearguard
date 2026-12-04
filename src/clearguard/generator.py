"""Synthetic clearance/readback pairs with known labels.

How a pair is made (see docs/DATA.md for the full description):

1. Pick a scenario: which values the controller gives (e.g. heading + altitude).
2. Sample realistic values (FL100-FL410, headings in 5-degree steps, real VHF
   channel spacing, octal squawk codes ...).
3. Write the controller instruction from phrase templates.
4. Decide the label (50% correct, 25% incorrect value, 25% incomplete) and,
   for a mismatch, change or drop exactly one value in the pilot readback.
5. Write the pilot readback from its own phrase templates, with a randomly
   chosen way of saying numbers ("two seven zero", "two seventy", "270").
6. Optionally add speech-recognition-like noise that does not change values
   ("uh", "tree" for three, missing punctuation).

Leakage control: every phrase template and every airline call sign belongs to
exactly one split (train, val or test). A test pair is therefore always worded
with templates, and addressed to aircraft, that no model saw during training.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

GENERATOR_VERSION = "1.0"
SPLITS = ("train", "val", "test")
DEFAULT_SIZES = {"train": 3000, "val": 600, "test": 400}
LABEL_SHARE = {"correct": 0.5, "incorrect_value": 0.25, "incomplete": 0.25}

# --------------------------------------------------------------------------
# Call signs: each split has its own airlines.
# --------------------------------------------------------------------------
SPLIT_AIRLINES = {
    "train": ["emirates", "etihad", "speedbird", "lufthansa", "delta", "united"],
    "val": ["qatari", "saudia", "air india"],
    "test": ["turkish", "gulf air", "oman air", "sky dubai", "shamrock"],
}

# --------------------------------------------------------------------------
# Phrase templates. {v} = spoken value, {dir} = left/right, {verb} = climb/descend,
# {verbing} = climbing/descending, {unit} = ATC unit, {action} = runway clearance.
# --------------------------------------------------------------------------
CONTROLLER = {
    "altitude": {
        "train": ["{verb} {v}", "{verb} and maintain {v}", "{verb} to {v}"],
        "val": ["{verb} now to {v}"],
        "test": ["{verb} to reach {v}", "{verb} {v} no restrictions"],
    },
    "heading": {
        "train": ["turn {dir} heading {v}", "{dir} heading {v}", "fly heading {v}"],
        "val": ["turn {dir} onto heading {v}"],
        "test": ["turn {dir} {v} heading", "continue heading {v}"],
    },
    "speed": {
        "train": ["reduce speed {v} knots", "maintain {v} knots", "speed {v}"],
        "val": ["reduce to {v} knots"],
        "test": ["increase speed to {v} knots", "keep {v} knots or greater"],
    },
    "frequency": {
        "train": ["contact {unit} {v}", "contact {unit} on {v}", "monitor {unit} {v}"],
        "val": ["switch to {unit} {v}"],
        "test": ["call {unit} on {v}", "frequency change approved, {unit} {v}"],
    },
    "runway": {
        "train": ["runway {v} {action}", "{action} runway {v}"],
        "val": ["{action}, runway {v}"],
        "test": ["wind calm, runway {v}, {action}"],
    },
    "squawk": {
        "train": ["squawk {v}", "squawk {v} and ident"],
        "val": ["reset squawk {v}"],
        "test": ["set transponder code {v}"],
    },
}

PILOT = {
    "altitude": {
        "train": ["{verb} {v}", "{verbing} {v}", "{verb} and maintain {v}", "{v}"],
        "val": ["{verbing} to {v}"],
        "test": ["leaving now for {v}", "{verbing} to reach {v}"],
    },
    "heading": {
        "train": ["{dir} heading {v}", "turn {dir} heading {v}", "heading {v}"],
        "val": ["turning {dir} heading {v}"],
        "test": ["{dir} {v} heading", "heading {v} {dir}"],
    },
    "speed": {
        "train": ["speed {v}", "reduce speed {v} knots", "{v} knots"],
        "val": ["reducing {v} knots"],
        "test": ["speed {v} knots or greater", "{v} on the speed"],
    },
    "frequency": {
        "train": ["{v}", "contact {unit} {v}", "{unit} {v}"],
        "val": ["switching to {unit} {v}"],
        "test": ["over to {unit} on {v}", "{v} for {unit}"],
    },
    "runway": {
        "train": ["{action} runway {v}", "runway {v} {action}", "{action} {v}"],
        "val": ["{action}, runway {v}"],
        "test": ["runway {v}, {action}"],
    },
    "squawk": {
        "train": ["squawk {v}", "squawking {v}"],
        "val": ["squawk {v} set"],
        "test": ["code {v}", "{v} on the transponder"],
    },
}

# Readbacks that acknowledge without repeating any value (always incomplete).
ACK_ONLY = {
    "train": ["roger", "wilco", "copy"],
    "val": ["roger that"],
    "test": ["will do", "copied"],
}

SCENARIOS = [
    ("altitude",),
    ("heading",),
    ("speed",),
    ("frequency",),
    ("runway",),
    ("squawk",),
    ("heading", "altitude"),
    ("altitude", "speed"),
    ("heading", "speed"),
    ("altitude", "frequency"),
    ("heading", "altitude", "speed"),
]

UNITS = ["tower", "approach", "departure", "radar", "center", "ground"]
RUNWAY_ACTIONS = ["cleared to land", "cleared for takeoff", "line up and wait"]
NUMBER_STYLES = ("icao", "plain", "grouped", "numerals")

_ICAO_DIGITS = ["zero", "one", "two", "tree", "four", "fife", "six", "seven", "eight", "niner"]
_PLAIN_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
          "seventeen", "eighteen", "nineteen"]
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy",
         8: "eighty", 9: "ninety"}


# --------------------------------------------------------------------------
# Saying numbers
# --------------------------------------------------------------------------
def say_digits(digits: str, style: str) -> str:
    """Say a digit string the way a controller or pilot might."""
    if style == "numerals":
        return digits
    if style == "grouped":
        return _say_grouped(digits)
    table = _ICAO_DIGITS if style == "icao" else _PLAIN_DIGITS
    return " ".join(table[int(c)] for c in digits)


def _two(n: int) -> str:
    if n < 10:
        return _PLAIN_DIGITS[n]
    if n < 20:
        return _TEENS[n - 10]
    tens, unit = divmod(n, 10)
    return _TENS[tens] + ("" if unit == 0 else " " + _PLAIN_DIGITS[unit])


def _say_grouped(digits: str) -> str:
    """"270" -> "two seventy", "412" -> "four twelve", "4521" -> "forty five twenty one"."""
    if len(digits) == 3 and digits[0] != "0":
        head, rest = int(digits[0]), int(digits[1:])
        if rest == 0:
            return f"{_PLAIN_DIGITS[head]} hundred"
        if rest < 10:
            return f"{_PLAIN_DIGITS[head]} oh {_PLAIN_DIGITS[rest]}"
        return f"{_PLAIN_DIGITS[head]} {_two(rest)}"
    if len(digits) == 4 and digits[0] != "0" and digits[2] != "0":
        return f"{_two(int(digits[:2]))} {_two(int(digits[2:]))}"
    if len(digits) == 2 and digits[0] != "0":
        return _two(int(digits))
    return " ".join(_PLAIN_DIGITS[int(c)] for c in digits)


def say_value(slot: str, value: dict, style: str) -> str:
    if slot == "altitude":
        if value["kind"] == "fl":
            return "flight level " + say_digits(f"{value['n']:03d}", style)
        feet = value["n"]
        if style == "numerals":
            return f"{feet} feet"
        thousands, hundreds = divmod(feet, 1000)
        th = say_digits(str(thousands), "icao" if style == "icao" else "plain")
        if style in ("plain", "grouped") and thousands >= 10:
            th = _two(thousands)
        text = f"{th} thousand"
        if hundreds:
            text += f" {_PLAIN_DIGITS[hundreds // 100]} hundred"
        return text + " feet"
    if slot == "heading":
        return say_digits(f"{value['n']:03d}", style)
    if slot == "speed":
        return say_digits(str(value["n"]), style)
    if slot == "frequency":
        whole, frac = value["mhz"].split(".")
        if style == "numerals":
            return value["mhz"]
        word = "point" if style == "grouped" else "decimal"
        return f"{say_digits(whole, style)} {word} {say_digits(frac, 'icao' if style == 'icao' else 'plain')}"
    if slot == "runway":
        side = {"L": " left", "R": " right", "C": " center", "": ""}[value["side"]]
        if style == "numerals":
            return f"{value['n']:02d}{value['side']}"
        return say_digits(f"{value['n']:02d}", style) + side
    if slot == "squawk":
        return say_digits(value["code"], style)
    raise ValueError(slot)


def say_callsign(airline: str, number: str, style: str) -> str:
    return f"{airline.title()} {say_digits(number, style)}"


# --------------------------------------------------------------------------
# Values and how to corrupt them
# --------------------------------------------------------------------------
def sample_value(slot: str, rng: random.Random) -> dict:
    if slot == "altitude":
        if rng.random() < 0.6:
            return {"kind": "fl", "n": rng.randrange(100, 420, 10)}
        return {"kind": "ft", "n": rng.choice(list(range(2000, 10000, 500)) + list(range(10000, 16000, 1000)))}
    if slot == "heading":
        return {"n": rng.randrange(10, 361, 5), "dir": rng.choice(["left", "right", None])}
    if slot == "speed":
        return {"n": rng.randrange(160, 330, 10)}
    if slot == "frequency":
        frac = rng.choice(["1", "15", "2", "25", "3", "35", "4", "45", "5", "55", "6", "65",
                           "7", "75", "8", "85", "9", "95", "025", "075", "125", "375", "625", "875"])
        return {"mhz": f"{rng.randrange(118, 136)}.{frac}"}
    if slot == "runway":
        return {"n": rng.randrange(1, 37), "side": rng.choice(["", "", "L", "R", "C"])}
    if slot == "squawk":
        while True:
            code = "".join(str(rng.randrange(0, 8)) for _ in range(4))
            if code not in ("7500", "7600", "7700"):
                return {"code": code}
    raise ValueError(slot)


def _digit_string(slot: str, value: dict) -> str:
    return {
        "altitude": lambda v: f"{v['n']:03d}" if v["kind"] == "fl" else str(v["n"]),
        "heading": lambda v: f"{v['n']:03d}",
        "speed": lambda v: str(v["n"]),
        "frequency": lambda v: v["mhz"].replace(".", ""),
        "runway": lambda v: f"{v['n']:02d}",
        "squawk": lambda v: v["code"],
    }[slot](value)


def _valid(slot: str, value: dict) -> bool:
    if slot == "altitude":
        if value["kind"] == "fl":
            return 10 <= value["n"] <= 600
        return 1000 <= value["n"] <= 18000 and value["n"] % 100 == 0
    if slot == "heading":
        return 1 <= value["n"] <= 360
    if slot == "speed":
        return 100 <= value["n"] <= 400
    if slot == "frequency":
        return 118.0 <= float(value["mhz"]) < 137.0
    if slot == "runway":
        return 1 <= value["n"] <= 36
    if slot == "squawk":
        return len(value["code"]) == 4 and all(c in "01234567" for c in value["code"])
    return True


def _with_digits(slot: str, value: dict, digits: str) -> dict:
    v = dict(value)
    if slot in ("altitude", "heading", "speed", "runway"):
        v["n"] = int(digits)
    elif slot == "frequency":
        whole_len = len(value["mhz"].split(".")[0])
        v["mhz"] = digits[:whole_len] + "." + digits[whole_len:]
    elif slot == "squawk":
        v["code"] = digits
    return v


def corrupt_digits(digits: str, rng: random.Random, kind: str) -> str:
    """Change a digit string the way a misheard readback does."""
    d = list(digits)
    if kind == "substitution":
        i = rng.randrange(len(d))
        d[i] = rng.choice([c for c in "0123456789" if c != d[i]])
    elif kind == "transposition":
        pairs = [i for i in range(len(d) - 1) if d[i] != d[i + 1]]
        if not pairs:
            return corrupt_digits(digits, rng, "substitution")
        i = rng.choice(pairs)
        d[i], d[i + 1] = d[i + 1], d[i]
    elif kind == "dropped_digit":
        del d[rng.randrange(len(d))]
    elif kind == "repeated_digit":
        i = rng.randrange(len(d))
        d.insert(i, d[i])
    return "".join(d)


# --------------------------------------------------------------------------
# Noise that imitates speech-recognition output without changing any value
# --------------------------------------------------------------------------
# Words that may be repeated by the noise step without changing what is said.
_STUTTER_WORDS = {"climb", "climbing", "descend", "descending", "heading", "turn", "contact",
                  "runway", "speed", "squawk", "reduce", "maintain", "cleared", "left", "right"}


def add_asr_noise(text: str, rng: random.Random) -> str:
    words = text.lower().split()
    ops = rng.sample(["filler", "tree", "fife", "hyphen", "stutter"], k=2)
    if "filler" in ops:
        words.insert(rng.randrange(len(words) + 1), "uh")
    if "tree" in ops:
        words = ["tree" if w == "three" else w for w in words]
    if "fife" in ops:
        words = ["fife" if w == "five" else w for w in words]
    out = " ".join(words)
    if "hyphen" in ops:
        out = out.replace("flight level", "flight-level")
    if "stutter" in ops:
        non_numbers = [i for i, w in enumerate(words) if w in _STUTTER_WORDS]
        if non_numbers:
            i = rng.choice(non_numbers)
            words.insert(i, words[i])
            out = " ".join(words)
            if "hyphen" in ops:
                out = out.replace("flight level", "flight-level")
    return out


# --------------------------------------------------------------------------
# Building one pair
# --------------------------------------------------------------------------
@dataclass
class Pair:
    pair_id: str
    split: str
    scenario: str
    instruction: str
    readback: str
    label: str
    error_type: str
    target_slot: str
    number_style: str
    asr_noise: bool
    hard_case: bool


def _fill(template: str, slot: str, value: dict, style: str, ctx: dict) -> str:
    text = template.format(
        v=say_value(slot, value, style),
        dir=value.get("dir") or "",
        verb=ctx["verb"],
        verbing=ctx["verb"] + "ing" if ctx["verb"] == "climb" else "descending",
        unit=ctx["unit"],
        action=ctx["action"],
    )
    return " ".join(text.split())


def _templates(table: dict, slot: str, split: str, value: dict) -> list[str]:
    options = table[slot][split]
    if slot == "heading" and not value.get("dir"):
        options = [t for t in options if "{dir}" not in t] or options
    if slot == "heading" and value.get("dir"):
        with_dir = [t for t in options if "{dir}" in t]
        options = with_dir or options
    return options


@dataclass
class _Readback:
    """What the pilot's readback will say, before it is worded: values, omissions and the error made."""
    values: dict
    flight: str
    include: list
    keep_direction: bool = True
    include_callsign: bool = True
    error_type: str = "none"
    target: str = ""
    ack_only: bool = False
    hard: bool = False


def make_pair(split: str, label: str, idx: int, rng: random.Random) -> Pair:
    scenario = rng.choice(SCENARIOS)
    values = {slot: sample_value(slot, rng) for slot in scenario}
    if "heading" in values and values["heading"]["dir"] is None and rng.random() < 0.5:
        values["heading"]["dir"] = rng.choice(["left", "right"])
    ctx = {
        "verb": rng.choice(["climb", "descend"]),
        "unit": rng.choice(UNITS),
        "action": rng.choice(RUNWAY_ACTIONS),
    }
    airline = rng.choice(SPLIT_AIRLINES[split])
    flight = str(rng.choice([rng.randrange(1, 10), rng.randrange(10, 100), rng.randrange(100, 1000),
                             rng.randrange(100, 1000)]))
    ctrl_style = rng.choice(("icao", "icao", "plain"))
    pilot_style = rng.choice(NUMBER_STYLES)

    instruction = _controller_text(split, scenario, values, airline, flight, ctrl_style, ctx, rng)
    rb = _Readback(values={s: dict(v) for s, v in values.items()}, flight=flight, include=list(scenario),
                   hard=pilot_style == "grouped")
    if label == "incorrect_value":
        _make_wrong_value(rb, scenario, values, flight, rng)
    elif label == "incomplete":
        _make_incomplete(rb, scenario, values, rng)
    readback = _readback_text(split, rb, airline, pilot_style, ctx, rng)

    noise = rng.random() < 0.25
    if noise:
        readback = add_asr_noise(readback, rng)
        rb.hard = True

    return Pair(
        pair_id=f"{split}-{idx:05d}",
        split=split,
        scenario="+".join(scenario),
        instruction=instruction,
        readback=readback,
        label=label,
        error_type=rb.error_type,
        target_slot=rb.target,
        number_style=pilot_style,
        asr_noise=noise,
        hard_case=rb.hard,
    )


def _controller_text(split, scenario, values, airline, flight, style, ctx, rng) -> str:
    phrases = []
    for slot in scenario:
        tpl = rng.choice(_templates(CONTROLLER, slot, split, values[slot]))
        phrases.append(_fill(tpl, slot, values[slot], style, ctx))
    return f"{say_callsign(airline, flight, style)}, " + ", ".join(phrases)


def _make_wrong_value(rb: _Readback, scenario, values, flight, rng) -> None:
    """Change exactly one thing: a digit, the call sign, the turn direction or the runway side."""
    target = rng.choice(list(scenario) + ["callsign"])
    rb.target = target
    if target == "callsign":
        kind = rng.choice(["substitution", "transposition"])
        new = corrupt_digits(flight, rng, kind) if len(flight) > 1 else corrupt_digits(flight, rng, "substitution")
        rb.flight = new.lstrip("0") or "1"
        if rb.flight == flight:
            rb.flight = str(int(flight) + 1)
        rb.error_type, rb.hard = f"callsign_{kind}", True
    elif target == "heading" and values["heading"].get("dir") and rng.random() < 0.3:
        rb.values["heading"]["dir"] = "right" if values["heading"]["dir"] == "left" else "left"
        rb.error_type = "turn_direction_swapped"
    elif target == "runway" and values["runway"]["side"] in ("L", "R") and rng.random() < 0.4:
        rb.values["runway"]["side"] = "R" if values["runway"]["side"] == "L" else "L"
        rb.error_type = "runway_side_swapped"
    else:
        digits = _digit_string(target, values[target])
        for _ in range(50):
            kind = rng.choice(["substitution", "substitution", "transposition", "dropped_digit", "repeated_digit"])
            if target == "frequency" and kind in ("dropped_digit", "repeated_digit"):
                kind = "substitution"
            new_digits = corrupt_digits(digits, rng, kind)
            candidate = _with_digits(target, values[target], new_digits)
            if new_digits != digits and _valid(target, candidate) and _canon(target, candidate) != _canon(target, values[target]):
                rb.values[target] = candidate
                rb.error_type = f"{target}_{kind}"
                rb.hard = rb.hard or kind in ("transposition", "dropped_digit", "repeated_digit")
                break
        else:  # could not corrupt this value; fall back to the call sign
            rb.flight = str(int(flight) % 9 + 1) if len(flight) == 1 else flight[::-1].lstrip("0") or "1"
            if rb.flight == flight:
                rb.flight = str(int(flight) + 1)
            rb.error_type, rb.target, rb.hard = "callsign_substitution", "callsign", True


def _make_incomplete(rb: _Readback, scenario, values, rng) -> None:
    """Leave something out: everything (bare acknowledgement), the call sign, a value or the turn direction."""
    options = ["ack_only", "omit_callsign"]
    if len(scenario) > 1:
        options += ["omit_value", "omit_value"]
    if "heading" in scenario and values["heading"].get("dir"):
        options.append("omit_turn_direction")
    rb.error_type = rng.choice(options)
    if rb.error_type == "ack_only":
        rb.ack_only = True
    elif rb.error_type == "omit_callsign":
        rb.include_callsign, rb.target = False, "callsign"
    elif rb.error_type == "omit_value":
        rb.target = rng.choice(scenario)
        rb.include.remove(rb.target)
    elif rb.error_type == "omit_turn_direction":
        rb.keep_direction, rb.target, rb.hard = False, "direction", True


def _readback_text(split, rb: _Readback, airline, style, ctx, rng) -> str:
    if rb.ack_only:
        body = rng.choice(ACK_ONLY[split])
    else:
        rb_phrases = []
        order = rb.include[:]
        if rng.random() < 0.3:
            rng.shuffle(order)
        for slot in order:
            v = rb.values[slot]
            if slot == "heading" and not rb.keep_direction:
                v = {**v, "dir": None}
                tpl = rng.choice([t for t in PILOT["heading"][split] if "{dir}" not in t] or ["heading {v}"])
            else:
                tpl = rng.choice(_templates(PILOT, slot, split, v))
            rb_phrases.append(_fill(tpl, slot, v, style, ctx))
        body = ", ".join(rb_phrases)
    callsign_text = say_callsign(airline, rb.flight, style)
    if not rb.include_callsign:
        return body
    if rng.random() < 0.8:
        return f"{body}, {callsign_text}"
    return f"{callsign_text}, {body}"


def _canon(slot: str, value: dict) -> str:
    if slot == "altitude":
        return f"{value['kind']}{value['n']}"
    if slot == "frequency":
        return f"{float(value['mhz']):.3f}"
    if slot == "runway":
        return f"{value['n']}{value['side']}"
    if slot == "squawk":
        return value["code"]
    return str(value["n"]) + str(value.get("dir"))


def generate_split(split: str, n: int, seed: int) -> list[Pair]:
    # A different, fixed seed per split keeps each split reproducible on its own.
    rng = random.Random(f"{seed}-{split}")
    labels = []
    for label, share in LABEL_SHARE.items():
        labels += [label] * round(n * share)
    labels = labels[:n]
    rng.shuffle(labels)
    pairs, seen = [], set()
    for label in labels:
        for _ in range(100):
            pair = make_pair(split, label, len(pairs), rng)
            key = (pair.instruction.lower(), pair.readback.lower())
            if key not in seen:
                seen.add(key)
                pairs.append(pair)
                break
    return pairs


def write_csv(pairs: list[Pair], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(pairs[0]).keys()))
        writer.writeheader()
        for p in pairs:
            writer.writerow(asdict(p))


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["asr_noise"] = r["asr_noise"] == "True"
        r["hard_case"] = r["hard_case"] == "True"
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_all(out_dir: Path, seed: int = 7102, sizes: dict | None = None) -> dict:
    sizes = sizes or DEFAULT_SIZES
    out_dir = Path(out_dir)
    manifest = {"generator_version": GENERATOR_VERSION, "seed": seed, "files": {}}
    for split in SPLITS:
        pairs = generate_split(split, sizes[split], seed)
        path = out_dir / f"{split}.csv"
        write_csv(pairs, path)
        counts = {}
        for p in pairs:
            counts[p.label] = counts.get(p.label, 0) + 1
        manifest["files"][f"{split}.csv"] = {"rows": len(pairs), "labels": counts, "sha256": sha256(path)}
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
