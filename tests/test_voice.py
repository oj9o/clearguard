"""Voice input: WAV decoding and the transcription endpoint (with a stand-in model)."""

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clearguard.api import create_app
from clearguard.voice import SAMPLE_RATE, read_wav


def make_wav(seconds=1.0, rate=44100, channels=2):
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    data = np.repeat(tone[:, None], channels, axis=1).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)
    return buf.getvalue()


def test_wav_is_converted_to_16k_mono():
    audio = read_wav(make_wav(seconds=1.0, rate=44100, channels=2))
    assert audio.dtype == np.float32
    assert abs(len(audio) - SAMPLE_RATE) <= 1
    assert np.abs(audio).max() <= 1.0


def test_non_wav_and_too_short_audio_are_rejected():
    with pytest.raises(ValueError):
        read_wav(b"not a wav file")
    with pytest.raises(ValueError):
        read_wav(make_wav(seconds=0.1))


class FakeTranscriber:
    fake = True
    model = "fake-whisper"

    def transcribe(self, wav_bytes):
        read_wav(wav_bytes)
        return {"text": "Climb flight level three seven zero, Emirates four one two", "seconds": 0.0,
                "model": self.model, "audio_seconds": 1.0}


def test_transcribe_endpoint_then_check(tmp_path):
    client = TestClient(create_app(db_path=str(tmp_path / "a.sqlite"), model_dir=str(tmp_path),
                                   transcriber=FakeTranscriber()))
    assert client.get("/api/methods").json()["voice"]["available"] is True
    heard = client.post("/api/transcribe", content=make_wav(), headers={"Content-Type": "audio/wav"}).json()
    res = client.post("/api/checks", json={"instruction": "Emirates four one two, climb flight level two seven zero",
                                           "readback": heard["text"]}).json()
    assert res["label"] == "incorrect_value"
    assert client.post("/api/transcribe", content=b"nope").status_code == 422
    assert client.post("/api/transcribe", content=b"").status_code == 422
