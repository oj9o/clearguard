"""SQLite audit trail: every check and every reviewer decision is stored.

Tables
  checks         one row per verification request (inputs, method, model version, result)
  reviews        the current decision for a check: the reviewer confirms or corrects the label
  review_events  append-only history of every distinct decision, so a later review never
                 erases an earlier one

One connection is shared by the API's worker threads, so every statement runs under a lock
and every write is one transaction: concurrent requests cannot interleave, and a request
that fails writes nothing.
"""

from __future__ import annotations

import json
import sqlite3
import threading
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
CREATE TABLE IF NOT EXISTS review_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    check_id INTEGER NOT NULL REFERENCES checks(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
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
        self._lock = threading.RLock()
        with self._lock:
            self.conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.executescript(SCHEMA)

    def add_check(self, instruction: str, readback: str, method: str, model_version: str, result: dict) -> int:
        with self._lock, self.conn:  # commit on success, roll back on error
            cur = self.conn.execute(
                "INSERT INTO checks (created_at, instruction, readback, method, model_version, label, alert,"
                " confidence, reason, evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(), instruction, readback, method, model_version, result["label"],
                    int(result["alert"]), result.get("confidence"), result["reason"],
                    json.dumps(result["evidence"]),
                ),
            )
            return int(cur.lastrowid)

    def set_review(self, check_id: int, reviewer: str, decision: str, final_label: str, note: str) -> None:
        # The history gains a row only when the decision differs from the latest one, and the current
        # state is an upsert, so sending the same review twice leaves the same state (idempotent PUT).
        now = _now()
        with self._lock, self.conn:
            last = self.conn.execute(
                "SELECT reviewer, decision, final_label, note FROM review_events"
                " WHERE check_id = ? ORDER BY id DESC LIMIT 1", (check_id,),
            ).fetchone()
            if last is None or tuple(last) != (reviewer, decision, final_label, note):
                self.conn.execute(
                    "INSERT INTO review_events (check_id, created_at, reviewer, decision, final_label, note)"
                    " VALUES (?, ?, ?, ?, ?, ?)", (check_id, now, reviewer, decision, final_label, note),
                )
            self.conn.execute(
                "INSERT INTO reviews (check_id, updated_at, reviewer, decision, final_label, note)"
                " VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(check_id) DO UPDATE SET updated_at=excluded.updated_at, reviewer=excluded.reviewer,"
                " decision=excluded.decision, final_label=excluded.final_label, note=excluded.note",
                (check_id, now, reviewer, decision, final_label, note),
            )

    def review_history(self, check_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT created_at, reviewer, decision, final_label, note FROM review_events"
                " WHERE check_id = ? ORDER BY id", (check_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, check_id: int) -> dict | None:
        with self._lock:
            row = self.conn.execute(_SELECT + " WHERE c.id = ?", (check_id,)).fetchone()
        return _row(row) if row else None

    def list(self, status: str = "all", limit: int = 100) -> list[dict]:
        where = {
            "all": "",
            "open": " WHERE c.alert = 1 AND r.check_id IS NULL",
            "reviewed": " WHERE r.check_id IS NOT NULL",
        }[status]
        with self._lock:
            rows = self.conn.execute(_SELECT + where + " ORDER BY c.id DESC LIMIT ?", (limit,)).fetchall()
        return [_row(r) for r in rows]

    def counts(self) -> dict:
        with self._lock:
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
