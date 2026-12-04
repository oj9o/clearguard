"""Demo radio sessions for the live replay: scripted sessions, real-radio samples and case recordings.

The API only routes requests; this module decides what a session contains and which audio
files may be served (only files that belong to a listed exchange).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import atco2
from .pairing import pair_turns, read_replay

AUDIO_TYPES = {".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".aac": "audio/aac",
               ".ogg": "audio/ogg", ".webm": "audio/webm", ".caf": "audio/x-caf"}

REAL_SESSIONS = {
    "atco2_real": {
        "title": "REAL RADIO - Prague / Brno / Sion (ATCO2 recordings)",
        "description": "SOURCE: real. Original controller and pilot recordings from European airports with human "
                       "transcripts (ATCO2 test set 1h, Zuluaga-Gomez et al. 2022, arXiv:2211.04054). Not used for "
                       "training; used only as an outside test. You hear the original audio; the text shown is the "
                       "human transcript. No public Gulf ATC recordings exist, so these are European.",
    },
    "uwb_real": {
        "title": "REAL RECORDED RADIO - Prague (UWB-ATCC, speaker roles labelled)",
        "description": "SOURCE: real. Recorded controller and pilot radio from Czech airspace, transcribed by hand "
                       "with every segment labelled controller or pilot (UWB-ATCC corpus, University of West Bohemia, "
                       "CC BY-NC-SA 4.0). Not used for training; used only as an outside test. You hear the original "
                       "audio; the text shown is the human transcript.",
    },
}


class SessionLibrary:
    def __init__(self, sessions_dir: Path, radio_dirs: dict[str, Path]):
        self.sessions_dir = Path(sessions_dir)
        self.radio_dirs = {k: Path(v) for k, v in radio_dirs.items()}

    def radio_pairs(self, source: str, limit: int = 12) -> list[dict]:
        # Exchanges with the most instruction values first: they show the checks best.
        pairs = atco2.load_pairs(self.radio_dirs[source])
        pairs.sort(key=lambda p: (-len(p["instruction_values"].split()), p["pair_id"]))
        return pairs[:limit]

    def index(self) -> list[dict]:
        path = self.sessions_dir / "index.json"
        index = json.loads(path.read_text()) if path.exists() else []
        real = [{"id": sid, "kind": "audio", **meta} for sid, meta in REAL_SESSIONS.items()
                if sid in self.radio_dirs and self.radio_pairs(sid, 1)]
        return real + index

    def get(self, session_id: str) -> dict | None:
        meta = next((s for s in self.index() if s["id"] == session_id), None)
        if meta is None:
            return None
        if meta.get("kind") == "text_cases":
            return {**meta, "turns": [], "pairs": self._case_pairs(session_id)}
        if session_id in self.radio_dirs:
            pairs = [{"instruction": p["instruction"], "readback": p["readback"],
                      "instruction_audio": f"/api/radio/{p['instruction_id']}.wav",
                      "readback_audio": f"/api/radio/{p['readback_id']}.wav"}
                     for p in self.radio_pairs(session_id)]
            return {**meta, "turns": [], "pairs": pairs}
        turns = read_replay(self.sessions_dir / f"{session_id}.csv")
        return {**meta, "turns": [t.__dict__ for t in turns], "pairs": [p.__dict__ for p in pair_turns(turns)]}

    def _case_pairs(self, session_id: str) -> list[dict]:
        pairs = json.loads((self.sessions_dir / f"{session_id}.json").read_text())
        audio_dir = self.sessions_dir / f"{session_id}_audio"
        note = audio_dir / "NOTE.txt"
        for i, pair in enumerate(pairs, 1):
            for side, role in (("instruction", "controller"), ("readback", "pilot")):
                found = sorted(audio_dir.glob(f"{i}_{role}.*")) if audio_dir.exists() else []
                found = [f for f in found if f.suffix.lower() in AUDIO_TYPES]
                if found:
                    pair[f"{side}_recording"] = f"/api/case-audio/{session_id}/{found[0].name}"
            pair["recording_note"] = (note.read_text().strip() if note.exists()
                                      else "voices: human re-enactment by volunteers (words from the report)")
        return pairs

    def case_audio(self, session_id: str, filename: str) -> Path | None:
        """A case recording, only if it is a listed file of that session with an audio extension."""
        audio_dir = self.sessions_dir / f"{session_id}_audio"
        allowed = {f.name for f in audio_dir.glob("*")} if audio_dir.exists() else set()
        path = audio_dir / filename
        if filename not in allowed or path.suffix.lower() not in AUDIO_TYPES:
            return None
        return path

    def radio_audio(self, segment_id: str) -> Path | None:
        """A real-radio segment, only if it belongs to a listed exchange."""
        for folder in self.radio_dirs.values():
            allowed = {p[k] for p in atco2.load_pairs(folder) for k in ("instruction_id", "readback_id")}
            path = folder / "wav" / f"{segment_id}.wav"
            if segment_id in allowed and path.exists():
                return path
        return None
