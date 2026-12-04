import pytest
from fastapi.testclient import TestClient

from clearguard.api import create_app

WRONG = {"instruction": "Emirates four one two, climb flight level two seven zero",
         "readback": "Climb flight level three seven zero, Emirates four one two"}
RIGHT = {"instruction": "Etihad one zero one, turn left heading zero niner zero",
         "readback": "Left heading zero ninety, Etihad one oh one"}


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=str(tmp_path / "audit.sqlite"), model_dir=str(tmp_path / "no-models"))
    return TestClient(app)


def test_health_and_page(client):
    assert client.get("/api/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200 and "ClearGuard" in page.text


def test_check_is_stored_with_evidence(client):
    res = client.post("/api/checks", json=WRONG)
    assert res.status_code == 201
    body = res.json()
    assert body["label"] == "incorrect_value" and body["alert"] is True
    assert body["model_version"] == "rules-1.0"
    assert any(e["status"] == "mismatch" and e["readback"] == "FL370" for e in body["evidence"])
    assert client.get(f"/api/checks/{body['id']}").json()["instruction"] == WRONG["instruction"]


def test_invalid_input_is_rejected_and_not_stored(client):
    assert client.post("/api/checks", json={"instruction": "", "readback": "x"}).status_code == 422
    assert client.post("/api/checks", json={**WRONG, "method": "magic"}).status_code == 422
    assert client.post("/api/checks", json={"instruction": "     ", "readback": "   "}).status_code == 422
    assert client.get("/api/health").json()["checks"] == 0


def test_missing_model_gives_409(client):
    res = client.post("/api/checks", json={**WRONG, "method": "tfidf_lr"})
    assert res.status_code == 409
    assert client.get("/api/health").json()["checks"] == 0


def test_unknown_check_is_404(client):
    assert client.get("/api/checks/999").status_code == 404
    review = {"reviewer": "A", "decision": "confirm"}
    assert client.put("/api/checks/999/review", json=review).status_code == 404


def test_review_is_idempotent_and_closes_the_alert(client):
    cid = client.post("/api/checks", json=WRONG).json()["id"]
    assert [c["id"] for c in client.get("/api/checks?status=open").json()] == [cid]
    review = {"reviewer": "Mouza", "decision": "correct", "corrected_label": "incomplete", "note": "test"}
    first = client.put(f"/api/checks/{cid}/review", json=review).json()
    second = client.put(f"/api/checks/{cid}/review", json=review).json()
    assert first["review"]["final_label"] == second["review"]["final_label"] == "incomplete"
    assert client.get("/api/checks?status=open").json() == []
    assert client.get("/api/health").json()["corrections"] == 1


def test_correct_decision_requires_label(client):
    cid = client.post("/api/checks", json=RIGHT).json()["id"]
    res = client.put(f"/api/checks/{cid}/review", json={"reviewer": "A", "decision": "correct"})
    assert res.status_code == 422


def test_methods_report_what_is_installed(client):
    m = client.get("/api/methods").json()
    assert m["rules"]["available"] is True
    assert m["tfidf_lr"]["available"] is False


def test_demo_sessions_are_listed_and_paired(client):
    sessions = client.get("/api/sessions").json()
    assert {s["id"] for s in sessions} >= {"dubai_approach", "abu_dhabi_departures"}
    detail = client.get("/api/sessions/dubai_approach").json()
    assert len(detail["pairs"]) == 8 and all(p["readback_turn"] for p in detail["pairs"])
    assert client.get("/api/sessions/nope").status_code == 404


def test_page_links_versioned_assets_and_is_not_cached(client):
    page = client.get("/")
    assert "/static/app.js?v=" in page.text and page.headers["cache-control"] == "no-store"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"


def test_real_radio_session_serves_only_listed_audio(tmp_path, monkeypatch):
    import csv
    import io
    import wave

    d = tmp_path / "atco2"
    (d / "wav").mkdir(parents=True)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 16000)
    for seg in ("rec-A__000000-000300", "rec-B__000310-000600"):
        (d / "wav" / f"{seg}.wav").write_bytes(buf.getvalue())
    with (d / "pairs.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["pair_id", "instruction_id", "readback_id", "instruction", "readback",
                                           "instruction_values"])
        wr.writeheader()
        wr.writerow({"pair_id": "R001", "instruction_id": "rec-A__000000-000300", "readback_id": "rec-B__000310-000600",
                     "instruction": "ryan air nine two turn right heading zero nine zero",
                     "readback": "heading zero nine zero ryan air nine two", "instruction_values": "heading=090"})
    monkeypatch.setenv("CLEARGUARD_ATCO2_DIR", str(d))
    c = TestClient(create_app(db_path=str(tmp_path / "a.sqlite"), model_dir=str(tmp_path)))
    assert any(s["id"] == "atco2_real" for s in c.get("/api/sessions").json())
    pair = c.get("/api/sessions/atco2_real").json()["pairs"][0]
    assert c.get(pair["instruction_audio"]).headers["content-type"] == "audio/wav"
    assert c.get("/api/radio/not-listed.wav").status_code == 404


def test_case_recordings_are_used_when_present(client):
    from clearguard import api

    audio_dir = api.ROOT / "data" / "samples" / "sessions" / "uae_official_cases_audio"
    rec = audio_dir / "1_controller.wav"
    created = not rec.exists()
    if created:
        rec.write_bytes(b"RIFF0000WAVE")
    try:
        pair = client.get("/api/sessions/uae_official_cases").json()["pairs"][0]
        assert "/1_controller." in pair["instruction_recording"]
        assert client.get(pair["instruction_recording"]).status_code == 200
        assert client.get("/api/case-audio/uae_official_cases/../../secret.wav").status_code == 404
    finally:
        if created:
            rec.unlink()


def test_review_history_keeps_every_distinct_decision(client):
    cid = client.post("/api/checks", json=WRONG).json()["id"]
    first = {"reviewer": "A", "decision": "confirm"}
    assert client.put(f"/api/checks/{cid}/review", json=first).status_code == 200
    assert client.put(f"/api/checks/{cid}/review", json=first).status_code == 200
    second = {"reviewer": "B", "decision": "correct", "corrected_label": "incomplete"}
    assert client.put(f"/api/checks/{cid}/review", json=second).status_code == 200
    history = client.get(f"/api/checks/{cid}/reviews").json()
    assert [(h["reviewer"], h["final_label"]) for h in history] == [("A", "incorrect_value"), ("B", "incomplete")]
    assert client.get("/api/checks/9999/reviews").status_code == 404
