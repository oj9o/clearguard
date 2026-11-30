"""Pair controller instructions with pilot readbacks in a turn-labelled replay.

Rule: each controller turn is paired with the next pilot turn that uses the
same call sign. If no later pilot turn has a recognisable matching call sign,
the next pilot turn is used and the pair is marked `callsign_matched=False`, so
a reviewer can see that the pairing itself is uncertain.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .extract import extract


@dataclass
class Turn:
    turn: int
    speaker: str  # "controller" or "pilot"
    transmission: str


@dataclass
class PairedTurns:
    instruction_turn: int
    readback_turn: int | None
    instruction: str
    readback: str
    callsign_matched: bool


def read_replay(path: Path) -> list[Turn]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [Turn(int(r["turn"]), r["speaker"].strip().lower(), r["transmission"]) for r in csv.DictReader(f)]


def pair_turns(turns: list[Turn]) -> list[PairedTurns]:
    turns = sorted(turns, key=lambda t: t.turn)
    used: set[int] = set()
    pairs = []
    for i, t in enumerate(turns):
        if t.speaker != "controller":
            continue
        cs = extract(t.transmission).get("callsign")
        later = [p for p in turns[i + 1:] if p.speaker == "pilot" and p.turn not in used]
        match = None
        if cs:
            match = next((p for p in later if (v := extract(p.transmission).get("callsign")) and v.canonical == cs.canonical), None)
        matched = match is not None
        if match is None and later:
            # Stop at the next controller turn: a readback cannot answer a later instruction.
            nxt_ctrl = next((x.turn for x in turns[i + 1:] if x.speaker == "controller"), None)
            match = next((p for p in later if nxt_ctrl is None or p.turn < nxt_ctrl), None)
        if match is not None:
            used.add(match.turn)
        pairs.append(PairedTurns(t.turn, match.turn if match else None, t.transmission,
                                 match.transmission if match else "", matched))
    return pairs
