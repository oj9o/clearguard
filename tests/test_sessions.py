"""The session library behind /api/sessions, without the web layer."""

from pathlib import Path

from clearguard.sessions import SessionLibrary

ROOT = Path(__file__).resolve().parents[1]
LIB = SessionLibrary(ROOT / "data" / "samples" / "sessions",
                     {"atco2_real": ROOT / "data" / "samples" / "atco2_demo",
                      "uwb_real": ROOT / "data" / "samples" / "uwb_demo"})


def test_real_sessions_come_first_then_the_scripted_ones():
    ids = [s["id"] for s in LIB.index()]
    assert ids[:2] == ["atco2_real", "uwb_real"]
    assert "dubai_approach" in ids


def test_scripted_session_is_paired():
    s = LIB.get("dubai_approach")
    assert s["pairs"] and all(p["instruction"] and p["readback"] for p in s["pairs"])
    assert LIB.get("no-such-session") is None


def test_only_listed_audio_is_served():
    pair = LIB.get("uwb_real")["pairs"][0]
    segment = pair["instruction_audio"].rsplit("/", 1)[1][:-4]
    assert LIB.radio_audio(segment).suffix == ".wav"
    assert LIB.radio_audio("../../secret") is None
    assert LIB.case_audio("uae_official_cases", "../../secret.wav") is None
