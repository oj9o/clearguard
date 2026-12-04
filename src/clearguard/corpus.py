"""Helpers shared by the real-radio corpora (atco2.py, uwb.py): instruction values and pair files."""

from __future__ import annotations

import csv
from pathlib import Path

from .extract import extract

# Values that make a controller segment an instruction worth checking (the call sign alone is not).
VALUE_SLOTS = ("altitude", "heading", "speed", "frequency", "runway", "squawk")


def instruction_values(text: str) -> dict:
    return {k: v.canonical for k, v in extract(text).values.items() if k in VALUE_SLOTS}


def write_csv(path: Path, rows: list[dict]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["pair_id"])
        w.writeheader()
        w.writerows(rows)


def load_pairs(dest: Path) -> list[dict]:
    path = Path(dest) / "pairs.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
