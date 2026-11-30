"""Optional voice input: speech-to-text with Whisper, then the normal text check.

Install with:  uv sync --extra bert   (Whisper runs through the same PyTorch and
Hugging Face Transformers packages as DistilBERT; no extra tools are needed).

Audio must be WAV. The web page converts microphone recordings and uploaded
files to 16 kHz mono WAV in the browser, so the server never needs ffmpeg.

The transcript is passed to the same normaliser and checker as typed text,
so a voice check is only as good as the transcription of the numbers: a
misheard digit becomes a false alert. Results are reported separately
(`clearguard voice-eval`).
"""

from __future__ import annotations

import io
import os
import time
import wave

import numpy as np

DEFAULT_MODEL = os.environ.get("CLEARGUARD_WHISPER_MODEL", "openai/whisper-small.en")
SAMPLE_RATE = 16000
MAX_SECONDS = 30


def read_wav(data: bytes) -> np.ndarray:
    """Decode WAV bytes to mono float32 at 16 kHz."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Audio must be a WAV file (PCM).") from exc
    if width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError(f"Unsupported WAV sample width: {width * 8} bit.")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(audio):
        duration = len(audio) / rate
        target = np.linspace(0, duration, int(duration * SAMPLE_RATE), endpoint=False)
        audio = np.interp(target, np.arange(len(audio)) / rate, audio).astype(np.float32)
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        raise ValueError(f"Audio is longer than {MAX_SECONDS} seconds; send one transmission at a time.")
    if len(audio) < SAMPLE_RATE // 4:
        raise ValueError("Audio is too short (under a quarter of a second).")
    return audio


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class Transcriber:
    """Loads Whisper on first use (the first call downloads the model once)."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            if not available():
                raise RuntimeError("Voice input needs the optional packages: uv sync --extra bert")
            from transformers import pipeline

            self._pipe = pipeline("automatic-speech-recognition", model=self.model, device="cpu")
        return self._pipe

    def transcribe_array(self, audio: np.ndarray) -> str:
        out = self._pipeline()(audio)
        return (out["text"] if isinstance(out, dict) else str(out)).strip()

    def transcribe(self, wav_bytes: bytes) -> dict:
        audio = read_wav(wav_bytes)
        start = time.perf_counter()
        text = self.transcribe_array(audio)
        return {"text": text, "seconds": round(time.perf_counter() - start, 2), "model": self.model,
                "audio_seconds": round(len(audio) / SAMPLE_RATE, 2)}
