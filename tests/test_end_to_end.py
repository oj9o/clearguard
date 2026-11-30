"""Replay a recorded session: pair turns, raise alerts, correct one, check the audit trail."""

from pathlib import Path

from fastapi.testclient import TestClient

from clearguard.api import create_app
from clearguard.pairing import pair_turns, read_replay

ROOT = Path(__file__).resolve().parents[1]


def test_replay_alert_correction_and_audit(tmp_path):
    pairs = pair_turns(read_replay(ROOT / "data" / "samples" / "replay_session.csv"))
    assert [(p.instruction_turn, p.readback_turn) for p in pairs] == [(1, 2), (3, 4), (5, 6)]

    client = TestClient(create_app(db_path=str(tmp_path / "a.sqlite"), model_dir=str(tmp_path)))
    ids = []
    for p in pairs:
        res = client.post("/api/checks", json={"instruction": p.instruction, "readback": p.readback})
        ids.append(res.json()["id"])
    labels = [client.get(f"/api/checks/{i}").json()["label"] for i in ids]
    assert labels == ["incorrect_value", "correct", "incomplete"]

    open_ids = {c["id"] for c in client.get("/api/checks?status=open").json()}
    assert open_ids == {ids[0], ids[2]}

    client.put(f"/api/checks/{ids[0]}/review", json={"reviewer": "R1", "decision": "confirm"})
    client.put(f"/api/checks/{ids[2]}/review",
               json={"reviewer": "R1", "decision": "correct", "corrected_label": "correct", "note": "demo"})
    assert client.get("/api/checks?status=open").json() == []
    reviewed = client.get("/api/checks?status=reviewed").json()
    assert {r["id"]: r["review"]["final_label"] for r in reviewed} == {ids[0]: "incorrect_value", ids[2]: "correct"}

    # The audit file on disk keeps everything after the app is recreated.
    again = TestClient(create_app(db_path=str(tmp_path / "a.sqlite"), model_dir=str(tmp_path)))
    assert again.get("/api/health").json()["checks"] == 3


def test_pairing_flags_uncertain_callsign():
    from clearguard.pairing import Turn

    turns = [Turn(1, "controller", "Emirates four one two, climb flight level two seven zero"),
             Turn(2, "pilot", "Climb flight level two seven zero, Emirates four two one")]
    (p,) = pair_turns(turns)
    assert p.readback_turn == 2 and p.callsign_matched is False
