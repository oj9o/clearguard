"""SQLite audit trail: every check and every reviewer decision is stored.

Tables
  checks   one row per verification request (inputs, method, model version, result)
  reviews  at most one row per check: the reviewer confirms or corrects the label
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    instruction TEXT NOT NULL,
    readback TEXT NOT NULL,
    method TEXT NOT NULL,
    model_version TEXT NOT NULL,
    label TEXT NOT NULL,
    alert INTEGER NOT NULL,
    confidence REAL,
    reason TEXT NOT NULL,
    evidence_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    check_id INTEGER PRIMARY KEY REFERENCES checks(id) ON DELETE CASCADE,
    updated_at TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('confirm', 'correct')),
    final_label TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AuditStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def add_check(self, instruction: str, readback: str, method: str, model_version: str, result: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO checks (created_at, instruction, readback, method, model_version, label, alert,"
            " confidence, reason, evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _now(), instruction, readback, method, model_version, result["label"],
                int(result["alert"]), result.get("confidence"), result["reason"],
                json.dumps(result["evidence"]),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def set_review(self, check_id: int, reviewer: str, decision: str, final_label: str, note: str) -> None:
        # Upsert: sending the same review twice leaves the same state (idempotent PUT).
        self.conn.execute(
            "INSERT INTO reviews (check_id, updated_at, reviewer, decision, final_label, note)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(check_id) DO UPDATE SET updated_at=excluded.updated_at, reviewer=excluded.reviewer,"
            " decision=excluded.decision, final_label=excluded.final_label, note=excluded.note",
            (check_id, _now(), reviewer, decision, final_label, note),
        )
        self.conn.commit()

    def get(self, check_id: int) -> dict | None:
        row = self.conn.execute(_SELECT + " WHERE c.id = ?", (check_id,)).fetchone()
        return _row(row) if row else None

    def list(self, status: str = "all", limit: int = 100) -> list[dict]:
        where = {
            "all": "",
            "open": " WHERE c.alert = 1 AND r.check_id IS NULL",
            "reviewed": " WHERE r.check_id IS NOT NULL",
        }[status]
        rows = self.conn.execute(_SELECT + where + " ORDER BY c.id DESC LIMIT ?", (limit,)).fetchall()
        return [_row(r) for r in rows]

    def counts(self) -> dict:
        q = self.conn.execute(
            "SELECT COUNT(*), SUM(c.alert), SUM(CASE WHEN c.alert = 1 AND r.check_id IS NULL THEN 1 ELSE 0 END),"
            " SUM(CASE WHEN r.decision = 'correct' THEN 1 ELSE 0 END)"
            " FROM checks c LEFT JOIN reviews r ON r.check_id = c.id"
        ).fetchone()
        return {"checks": q[0] or 0, "alerts": q[1] or 0, "open_alerts": q[2] or 0, "corrections": q[3] or 0}


_SELECT = (
    "SELECT c.*, r.reviewer, r.decision, r.final_label, r.note, r.updated_at AS reviewed_at"
    " FROM checks c LEFT JOIN reviews r ON r.check_id = c.id"
)


def _row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["alert"] = bool(d["alert"])
    d["evidence"] = json.loads(d.pop("evidence_json"))
    review = None
    if d.get("decision"):
        review = {k: d[k] for k in ("reviewer", "decision", "final_label", "note", "reviewed_at")}
    for k in ("reviewer", "decision", "final_label", "note", "reviewed_at"):
        d.pop(k, None)
    d["review"] = review
    return d
