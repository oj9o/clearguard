"""FastAPI service: the JSON API and the browser workspace on one local server.

API contract
  POST /api/checks                 check a pair; always stored in the audit trail
  GET  /api/checks?status=...      history (all | open | reviewed)
  GET  /api/checks/{id}            one stored check with its review
  PUT  /api/checks/{id}/review     confirm or correct a result (idempotent)
  GET  /api/checks/{id}/reviews    every distinct decision on a check, oldest first
  GET  /api/methods                which methods are available on this machine
  GET  /api/examples               sample pairs for the demo
  GET  /api/health                 versions and counts
  POST /api/transcribe             WAV audio (request body) -> transcript (optional voice input)
  GET  /api/sessions               demo radio sessions for the live replay
  GET  /api/sessions/{id}          one session, paired into instruction/readback exchanges
  GET  /api/radio/{segment}.wav    real-radio audio segment (ATCO2, if downloaded)

Failure behaviour: invalid input (including blank text) -> 422, unknown check -> 404,
method not installed/trained -> 409. A failed request writes nothing to the database.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from .db import AuditStore
from .pairing import pair_turns, read_replay
from .phraseology import LABELS
from . import atco2, voice
from .service import Checker

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).parent / "static"
AUDIO_TYPES = {".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".aac": "audio/aac",
               ".ogg": "audio/ogg", ".webm": "audio/webm", ".caf": "audio/x-caf"}


class CheckRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "   " becomes "" and fails min_length: 422
    instruction: str = Field(min_length=3, max_length=500, description="Controller transmission")
    readback: str = Field(min_length=1, max_length=500, description="Pilot readback")
    method: Literal["rules", "tfidf_lr", "distilbert_rules"] = "rules"


class ReviewRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    reviewer: str = Field(min_length=1, max_length=80)
    decision: Literal["confirm", "correct"]
    corrected_label: Literal["correct", "incorrect_value", "incomplete"] | None = None
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def corrected_label_needed(self):
        if self.decision == "correct" and self.corrected_label is None:
            raise ValueError("corrected_label is required when decision is 'correct'")
        return self


def create_app(db_path: str | None = None, model_dir: str | None = None,
               examples_path: str | None = None, transcriber=None) -> FastAPI:
    db_path = db_path or os.environ.get("CLEARGUARD_DB", str(ROOT / "var" / "clearguard.sqlite"))
    model_dir = model_dir or os.environ.get("CLEARGUARD_MODEL_DIR", str(ROOT / "models"))
    examples_path = examples_path or str(ROOT / "data" / "samples" / "demo_pairs.csv")
    sessions_dir = ROOT / "data" / "samples" / "sessions"
    # Full ATCO2 download (clearguard atco2-fetch) if present, else the 12-exchange sample kept in the repo.
    atco2_dir = Path(os.environ.get("CLEARGUARD_ATCO2_DIR", str(ROOT / "data" / "atco2")))
    if not (atco2_dir / "pairs.csv").exists():
        atco2_dir = ROOT / "data" / "samples" / "atco2_demo"
    uwb_dir = ROOT / "data" / "uwb"
    if not (uwb_dir / "pairs.csv").exists():
        uwb_dir = ROOT / "data" / "samples" / "uwb_demo"
    radio_dirs = {"atco2_real": atco2_dir, "uwb_real": uwb_dir}

    app = FastAPI(title="ClearGuard", version=__version__,
                  description="Readback verification for simulated ATC scenarios (research demonstrator).")
    store = AuditStore(db_path)
    checker = Checker(Path(model_dir))
    app.state.store, app.state.checker = store, checker
    transcriber = transcriber or voice.Transcriber()
    voice_ready = (lambda: True) if hasattr(transcriber, "fake") else voice.available

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "database": db_path,
                "demo_note": os.environ.get("CLEARGUARD_DEMO_NOTE", ""), **store.counts()}

    @app.get("/api/methods")
    def methods():
        return {**checker.methods(),
                "voice": {"name": "Voice input (Whisper)", "available": voice_ready(), "version": transcriber.model}}

    @app.post("/api/transcribe")
    async def transcribe(request: Request):
        body = await request.body()
        if not body or len(body) > 10_000_000:
            raise HTTPException(status_code=422, detail="Send one WAV recording (up to 10 MB) as the request body.")
        if not voice_ready():
            raise HTTPException(status_code=409, detail="Voice input is not installed. Run: uv sync --extra bert")
        try:
            return await run_in_threadpool(transcriber.transcribe, body)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/examples")
    def examples():
        path = Path(examples_path)
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def radio_pairs(limit: int = 12, source: str = "atco2_real") -> list[dict]:
        # Exchanges with the most instruction values first: they show the checks best.
        pairs = atco2.load_pairs(radio_dirs[source])
        pairs.sort(key=lambda p: (-len(p["instruction_values"].split()), p["pair_id"]))
        return pairs[:limit]

    def session_index() -> list[dict]:
        path = sessions_dir / "index.json"
        index = json.loads(path.read_text()) if path.exists() else []
        if radio_pairs(1):
            index.insert(0, {"id": "atco2_real", "kind": "audio",
                          "title": "REAL RADIO - Prague / Brno / Sion (ATCO2 recordings)",
                          "description": "SOURCE: real. Original controller and pilot recordings from European airports with "
                                         "human transcripts (ATCO2 test set 1h, Zuluaga-Gomez et al. 2022, arXiv:2211.04054). "
                                         "Not used for training; used only as an outside test. You hear the original audio; "
                                         "the text shown is the human transcript. No public Gulf ATC recordings exist, "
                                         "so these are European."})
        if radio_pairs(1, "uwb_real"):
            index.insert(1, {"id": "uwb_real", "kind": "audio",
                          "title": "REAL RECORDED RADIO - Prague (UWB-ATCC, speaker roles labelled)",
                          "description": "SOURCE: real. Recorded controller and pilot radio from Czech airspace, transcribed "
                                         "by hand with every segment labelled controller or pilot (UWB-ATCC corpus, University "
                                         "of West Bohemia, CC BY-NC-SA 4.0). Not used for training; used only as an outside "
                                         "test. You hear the original audio; the text shown is the human transcript."})
        return index

    @app.get("/api/sessions")
    def sessions():
        return session_index()

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str):
        meta = next((s for s in session_index() if s["id"] == session_id), None)
        if meta is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if meta.get("kind") == "text_cases":
            pairs = json.loads((sessions_dir / f"{session_id}.json").read_text())
            audio_dir = sessions_dir / f"{session_id}_audio"
            for i, pair in enumerate(pairs, 1):
                for side, role in (("instruction", "controller"), ("readback", "pilot")):
                    found = sorted(audio_dir.glob(f"{i}_{role}.*")) if audio_dir.exists() else []
                    found = [f for f in found if f.suffix.lower() in AUDIO_TYPES]
                    if found:
                        pair[f"{side}_recording"] = f"/api/case-audio/{session_id}/{found[0].name}"
                note = audio_dir / "NOTE.txt"
                pair["recording_note"] = (note.read_text().strip() if note.exists()
                                          else "voices: human re-enactment by volunteers (words from the report)")
            return {**meta, "turns": [], "pairs": pairs}
        if session_id in radio_dirs:
            pairs = [{"instruction": p["instruction"], "readback": p["readback"],
                      "instruction_audio": f"/api/radio/{p['instruction_id']}.wav",
                      "readback_audio": f"/api/radio/{p['readback_id']}.wav"} for p in radio_pairs(12, session_id)]
            return {**meta, "turns": [], "pairs": pairs}
        turns = read_replay(sessions_dir / f"{session_id}.csv")
        pairs = [p.__dict__ for p in pair_turns(turns)]
        return {**meta, "turns": [t.__dict__ for t in turns], "pairs": pairs}

    @app.get("/api/case-audio/{session_id}/{filename}")
    def case_audio(session_id: str, filename: str):
        audio_dir = sessions_dir / f"{session_id}_audio"
        path = audio_dir / filename
        allowed = {f.name for f in audio_dir.glob("*")} if audio_dir.exists() else set()
        if filename not in allowed or path.suffix.lower() not in AUDIO_TYPES:
            raise HTTPException(status_code=404, detail="Recording not found")
        return Response(path.read_bytes(), media_type=AUDIO_TYPES[path.suffix.lower()])

    @app.get("/api/radio/{segment_id}.wav")
    def radio_audio(segment_id: str):
        for folder in radio_dirs.values():
            allowed = {p[k] for p in atco2.load_pairs(folder) for k in ("instruction_id", "readback_id")}
            path = folder / "wav" / f"{segment_id}.wav"
            if segment_id in allowed and path.exists():
                return Response(path.read_bytes(), media_type="audio/wav")
        raise HTTPException(status_code=404, detail="Audio segment not found")

    @app.post("/api/checks", status_code=201)
    def create_check(req: CheckRequest):
        try:
            result, version = checker.check(req.instruction, req.readback, req.method)
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        data = result.to_dict()
        check_id = store.add_check(req.instruction, req.readback, req.method, version, data)
        return store.get(check_id) | {
            "instruction_normalized": data["instruction_normalized"],
            "readback_normalized": data["readback_normalized"],
        }

    @app.get("/api/checks")
    def list_checks(status: Literal["all", "open", "reviewed"] = "all", limit: int = 100):
        return store.list(status=status, limit=max(1, min(limit, 1000)))

    @app.get("/api/checks/{check_id}")
    def get_check(check_id: int):
        item = store.get(check_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Check not found")
        return item

    @app.put("/api/checks/{check_id}/review")
    def review(check_id: int, req: ReviewRequest):
        item = store.get(check_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Check not found")
        final = item["label"] if req.decision == "confirm" else req.corrected_label
        assert final in LABELS
        store.set_review(check_id, req.reviewer, req.decision, final, req.note)
        return store.get(check_id)

    @app.get("/api/checks/{check_id}/reviews")
    def review_history(check_id: int):
        if store.get(check_id) is None:
            raise HTTPException(status_code=404, detail="Check not found")
        return store.review_history(check_id)

    @app.get("/", include_in_schema=False)
    def index():
        # Version the asset URLs so browsers never mix a new page with an old cached script.
        stamp = os.environ.get("VERCEL_GIT_COMMIT_SHA", "")[:10] or str(int(max((STATIC / f).stat().st_mtime for f in ("app.js", "style.css"))))
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        html = html.replace("/static/app.js", f"/static/app.js?v={stamp}").replace(
            "/static/style.css", f"/static/style.css?v={stamp}")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.middleware("http")
    async def no_stale_assets(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app

