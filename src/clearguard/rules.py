"""Deterministic readback check: compare each instruction value with the readback.

Decision rule (also written in docs/ANNOTATION_GUIDE.md):
* incorrect_value - at least one value is read back differently
  (e.g. FL270 -> FL370, call sign 412 -> 421, left -> right)
* incomplete      - no value is wrong, but at least one is missing
  (e.g. "roger", or a two-part clearance with only one part read back)
* correct         - every value in the instruction is read back unchanged
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .extract import Extraction, extract
from .phraseology import SLOT_LABELS, SLOTS


@dataclass
class SlotCheck:
    slot: str
    label: str
    instruction: str | None
    readback: str | None
    status: str  # "match" | "mismatch" | "missing" | "extra"


@dataclass
class CheckResult:
    label: str
    alert: bool
    method: str
    evidence: list[SlotCheck] = field(default_factory=list)
    reason: str = ""
    confidence: float | None = None
    instruction_normalized: str = ""
    readback_normalized: str = ""
    # False when the rules recognised no instruction value other than the call sign, so they could not
    # verify the readback. The label is unchanged (it is what the evaluation scores), but the result
    # still raises an alert so that a person listens to the exchange instead of it passing silently.
    verified: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence"] = [asdict(e) for e in self.evidence]
        return d


def compare(instr: Extraction, rb: Extraction) -> list[SlotCheck]:
    checks: list[SlotCheck] = []
    for slot in SLOTS:
        iv, rv = instr.get(slot), rb.get(slot)
        if iv is None and rv is None:
            continue
        if iv is None:
            status = "extra"
        elif rv is None:
            status = "missing"
        elif iv.canonical == rv.canonical:
            status = "match"
        else:
            status = "mismatch"
        checks.append(
            SlotCheck(
                slot=slot,
                label=SLOT_LABELS[slot],
                instruction=iv.canonical if iv else None,
                readback=rv.canonical if rv else None,
                status=status,
            )
        )
    return checks


def label_from_evidence(evidence: list[SlotCheck]) -> tuple[str, str]:
    wrong = [e for e in evidence if e.status == "mismatch"]
    missing = [e for e in evidence if e.status == "missing"]
    if wrong:
        parts = ", ".join(f"{e.label.lower()} {e.instruction} read back as {e.readback}" for e in wrong)
        return "incorrect_value", f"Wrong value: {parts}."
    if missing:
        parts = ", ".join(f"{e.label.lower()} {e.instruction}" for e in missing)
        return "incomplete", f"Not read back: {parts}."
    if not any(e.status == "match" for e in evidence):
        return "correct", "No comparable values were found in the instruction."
    return "correct", "All instruction values were read back unchanged."


CANNOT_VERIFY = ("Cannot verify: no instruction value other than the call sign was recognised. "
                 "Listen to this exchange.")


def is_verified(evidence: list[SlotCheck]) -> bool:
    """True when at least one instruction value other than the call sign was compared."""
    return any(e.slot != "callsign" and e.status in ("match", "mismatch", "missing") for e in evidence)


def check_rules(instruction: str, readback: str) -> CheckResult:
    instr, rb = extract(instruction), extract(readback)
    evidence = compare(instr, rb)
    label, reason = label_from_evidence(evidence)
    verified = is_verified(evidence)
    if label == "correct" and not verified:
        reason = CANNOT_VERIFY
    return CheckResult(
        label=label,
        alert=label != "correct" or not verified,
        verified=verified,
        method="rules",
        evidence=evidence,
        reason=reason,
        instruction_normalized=instr.normalized,
        readback_normalized=rb.normalized,
    )
