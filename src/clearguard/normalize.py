"""Turn a spoken-style ATC transcript into a canonical form with digits.

Example:
    "Emirates four one two, climb flight level two seven zero"
    -> "emirates 412 climb flight level 270"

The extractor works on this canonical text, so every way of saying a number
("two seven zero", "two seventy", "270") ends up as the same digit string.
"""

from __future__ import annotations

import re

from .phraseology import (
    DECIMAL_WORDS,
    DIGIT_WORDS,
    MULTIPLIER_WORDS,
    TEEN_WORDS,
    TENS_WORDS,
)

# Abbreviations that appear in typed transcripts or ASR output.
_ABBREVIATIONS = {
    "fl": "flight level",
    "hdg": "heading",
    "rwy": "runway",
    "kts": "knots",
    "kt": "knots",
    "freq": "frequency",
    "spd": "speed",
}

# Words that carry no meaning for verification (hesitations, politeness).
_FILLERS = {"uh", "um", "er", "erm", "ah", "okay", "ok", "please", "thanks", "thank", "you"}

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+|[,;]")


def _is_number_word(token: str) -> bool:
    return (
        token in DIGIT_WORDS
        or token in TEEN_WORDS
        or token in TENS_WORDS
        or token in MULTIPLIER_WORDS
        or token.replace(".", "", 1).isdigit()
    )


def _run_to_digits(run: list[str]) -> str:
    """Convert one run of number tokens into a digit string."""
    if any(t in MULTIPLIER_WORDS for t in run) and not any(t in DECIMAL_WORDS for t in run):
        # "four thousand five hundred" -> 4500, "one zero thousand" -> 10000
        total, current = 0, ""
        for tok in run:
            if tok in MULTIPLIER_WORDS:
                total += int(current or "1") * MULTIPLIER_WORDS[tok]
                current = ""
            else:
                current += _concat([tok])
        if current:
            total += int(current)
        return str(total)
    return _concat(run)


def _concat(run: list[str]) -> str:
    """Join digits one after another: "two seventy" -> "270"."""
    out: list[str] = []
    i = 0
    while i < len(run):
        tok = run[i]
        if tok in DIGIT_WORDS:
            out.append(DIGIT_WORDS[tok])
        elif tok in TEEN_WORDS:
            out.append(str(TEEN_WORDS[tok]))
        elif tok in TENS_WORDS:
            nxt = run[i + 1] if i + 1 < len(run) else None
            if nxt in DIGIT_WORDS and DIGIT_WORDS[nxt] != "0":
                out.append(str(TENS_WORDS[tok] + int(DIGIT_WORDS[nxt])))
                i += 1
            else:
                out.append(str(TENS_WORDS[tok]))
        elif tok in DECIMAL_WORDS:
            out.append(".")
        else:  # already digits, e.g. "270" or "124.35"
            out.append(tok)
        i += 1
    return "".join(out)


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    # "fl270" -> "fl 270", "27l" stays as "27 l" and is handled by the extractor
    text = re.sub(r"([a-z])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        if tok in (",", ";"):
            tokens.append(",")  # kept so that two numbers in a row stay separate
            continue
        if tok in _FILLERS:
            continue
        tokens.extend(_ABBREVIATIONS.get(tok, tok).split())
    return tokens


def normalize(text: str) -> str:
    """Return canonical lower-case text in which every spoken number is digits."""
    tokens = tokenize(text)
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            out.append(_run_to_digits(run))
            run.clear()

    for i, tok in enumerate(tokens):
        if tok == ",":
            flush()
            continue
        if _is_number_word(tok):
            run.append(tok)
        elif tok in DECIMAL_WORDS and run and i + 1 < len(tokens) and _is_number_word(tokens[i + 1]):
            run.append(tok)
        else:
            flush()
            out.append(tok)
    flush()
    return " ".join(out)
