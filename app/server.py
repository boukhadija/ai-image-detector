"""Web server: one upload page + a small JSON API.

Run:  uvicorn app.server:app --port 8000      then open http://127.0.0.1:8000

Settings (environment variables, all optional):
  AID_ARTIFACTS      folder with the model files        (default: artifacts)
  AID_DEVICE         cpu or cuda                        (default: cuda if available)
  AID_MAX_UPLOAD_MB  largest accepted upload, in MB     (default: 15)
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.detector import Detector, InvalidImageError
from app.support import answer_support

ARTIFACTS = Path(os.environ.get("AID_ARTIFACTS", "artifacts"))
MAX_UPLOAD_BYTES = int(float(os.environ.get("AID_MAX_UPLOAD_MB", "15")) * 1024 * 1024)
STATIC_DIR = Path(__file__).parent / "static"
log = logging.getLogger("ai_image_detector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models ONCE at start-up, not on every request (loading takes seconds).
    if getattr(app.state, "detector", None) is None:
        start = time.perf_counter()
        app.state.detector = Detector.from_artifacts(ARTIFACTS, device=os.environ.get("AID_DEVICE"))
        log.info("Models loaded from %s in %.1f s", ARTIFACTS, time.perf_counter() - start)
    yield


app = FastAPI(title="AI Image Detector", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SupportQuestion(BaseModel):
    question: str
    result: dict[str, Any]


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    # Never show a Python traceback to the user; log it with an id the user can report.
    request_id = uuid.uuid4().hex[:8]
    log.exception("request_id=%s unexpected error", request_id)
    return JSONResponse(status_code=500, content={"detail": f"Internal error (id {request_id}).",
                                                  "request_id": request_id})


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.detector.model_version}


@app.get("/api/info")
def info(request: Request):
    """What the model is, how it was tested and what it cannot do (shown on the page)."""
    detector = request.app.state.detector
    return {"model_version": detector.model_version,
            "max_upload_mb": round(MAX_UPLOAD_BYTES / 1024 / 1024),
            "rules": vars(detector.rules),
            "model_card": load_model_card()}


def load_model_card() -> dict:
    card = ARTIFACTS / "model_card.json"
    return json.loads(card.read_text()) if card.is_file() else {}


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    request_id = uuid.uuid4().hex[:8]
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB).")
    start = time.perf_counter()
    try:
        # The models are slow (seconds on a CPU). Run them in a worker thread so the server
        # can still answer other requests (page, health) while one image is being analysed.
        result = await run_in_threadpool(request.app.state.detector.predict, data)
    except InvalidImageError as error:
        log.info("request_id=%s file=%s rejected: %s", request_id, file.filename, error)
        raise HTTPException(status_code=400, detail=str(error)) from error
    total_ms = (time.perf_counter() - start) * 1000
    result["timing_ms"]["total_ms"] = round(total_ms, 1)
    result["request_id"] = request_id
    log.info("request_id=%s file=%s size=%d decision=%s p_fake=%.3f total_ms=%.0f",
             request_id, file.filename, len(data), result["decision"], result["p_fake"], total_ms)
    return result


@app.post("/api/support")
def support(payload: SupportQuestion):
    """Explain a completed result with local rules; no image or external AI service."""
    try:
        answer = answer_support(payload.question, payload.result)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"answer": answer}

