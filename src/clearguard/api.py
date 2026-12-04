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
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__, voice
from .db import AuditStore
from .phraseology import LABELS
from .service import Checker
from .sessions import AUDIO_TYPES, SessionLibrary

# The project folder; CLEARGUARD_HOME overrides it (for example when the package is installed elsewhere).
ROOT = Path(os.environ.get("CLEARGUARD_HOME", Path(__file__).resolve().parents[2]))
STATIC = Path(__file__).parent / "static"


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


def checks_router(store: AuditStore, checker: Checker) -> APIRouter:
    r = APIRouter(prefix="/api/checks", tags=["checks"])

    @r.post("", status_code=201)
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

    @r.get("")
    def list_checks(status: Literal["all", "open", "reviewed"] = "all", limit: int = 100):
        return store.list(status=status, limit=max(1, min(limit, 1000)))

    def existing(check_id: int) -> dict:
        item = store.get(check_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Check not found")
        return item

    @r.get("/{check_id}")
    def get_check(check_id: int):
        return existing(check_id)

    @r.put("/{check_id}/review")
    def review(check_id: int, req: ReviewRequest):
        item = existing(check_id)
        final = item["label"] if req.decision == "confirm" else req.corrected_label
        assert final in LABELS
        store.set_review(check_id, req.reviewer, req.decision, final, req.note)
        return store.get(check_id)

    @r.get("/{check_id}/reviews")
    def review_history(check_id: int):
        existing(check_id)
        return store.review_history(check_id)

    return r


def sessions_router(library: SessionLibrary) -> APIRouter:
    r = APIRouter(prefix="/api", tags=["sessions"])

    @r.get("/sessions")
    def sessions():
        return library.index()

    @r.get("/sessions/{session_id}")
    def session(session_id: str):
        found = library.get(session_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return found

    @r.get("/case-audio/{session_id}/{filename}")
    def case_audio(session_id: str, filename: str):
        path = library.case_audio(session_id, filename)
        if path is None:
            raise HTTPException(status_code=404, detail="Recording not found")
        return Response(path.read_bytes(), media_type=AUDIO_TYPES[path.suffix.lower()])

    @r.get("/radio/{segment_id}.wav")
    def radio_audio(segment_id: str):
        path = library.radio_audio(segment_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Audio segment not found")
        return Response(path.read_bytes(), media_type="audio/wav")

    return r


def system_router(store: AuditStore, checker: Checker, db_path: str, examples_path: str, transcriber) -> APIRouter:
    r = APIRouter(prefix="/api", tags=["system"])
    voice_ready = (lambda: True) if hasattr(transcriber, "fake") else voice.available

    @r.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "database": db_path,
                "demo_note": os.environ.get("CLEARGUARD_DEMO_NOTE", ""), **store.counts()}

    @r.get("/methods")
    def methods():
        return {**checker.methods(),
                "voice": {"name": "Voice input (Whisper)", "available": voice_ready(), "version": transcriber.model}}

    @r.post("/transcribe")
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

    @r.get("/examples")
    def examples():
        path = Path(examples_path)
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    return r


def _radio_dirs() -> dict[str, Path]:
    # A full download (clearguard atco2-fetch / uwb-fetch) if present, else the 12-exchange sample in the repo.
    atco2_dir = Path(os.environ.get("CLEARGUARD_ATCO2_DIR", str(ROOT / "data" / "atco2")))
    if not (atco2_dir / "pairs.csv").exists():
        atco2_dir = ROOT / "data" / "samples" / "atco2_demo"
    uwb_dir = ROOT / "data" / "uwb"
    if not (uwb_dir / "pairs.csv").exists():
        uwb_dir = ROOT / "data" / "samples" / "uwb_demo"
    return {"atco2_real": atco2_dir, "uwb_real": uwb_dir}


def create_app(db_path: str | None = None, model_dir: str | None = None,
               examples_path: str | None = None, transcriber=None) -> FastAPI:
    db_path = db_path or os.environ.get("CLEARGUARD_DB", str(ROOT / "var" / "clearguard.sqlite"))
    model_dir = model_dir or os.environ.get("CLEARGUARD_MODEL_DIR", str(ROOT / "models"))
    examples_path = examples_path or str(ROOT / "data" / "samples" / "demo_pairs.csv")

    app = FastAPI(title="ClearGuard", version=__version__,
                  description="Readback verification for simulated ATC scenarios (research demonstrator).")
    store = AuditStore(db_path)
    checker = Checker(Path(model_dir))
    app.state.store, app.state.checker = store, checker
    library = SessionLibrary(ROOT / "data" / "samples" / "sessions", _radio_dirs())
    app.include_router(system_router(store, checker, db_path, examples_path, transcriber or voice.Transcriber()))
    app.include_router(checks_router(store, checker))
    app.include_router(sessions_router(library))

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
