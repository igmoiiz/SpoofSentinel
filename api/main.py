"""SpoofSentinel REST API (ARCHITECTURE.md §6).

    uvicorn api.main:app --host 0.0.0.0 --port 8000

GET /health, GET /model-info, POST /predict (multipart `file`), GET / (demo page), /static/* (page icons).
Uploads are decoded in memory and never written to disk. There is no authentication:
this is a course demo, not a production service.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.inference import AudioTooLong, Detector, UndecodableAudio
from spoofsentinel.config import load_config

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "detector"):  # tests inject their own
        cfg = load_config(ROOT / "configs" / "base.yaml")
        app.state.detector = Detector(Path(cfg.paths.api_model), cfg.api)  # loaded once
    yield


app = FastAPI(title="SpoofSentinel", version="1.0", lifespan=lifespan,
              description="Audio deepfake detection. Score = P(spoof); higher means more likely fake.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request) -> dict:
    return request.app.state.detector.info()


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...),
            threshold: float | None = Query(None, ge=0.0, le=1.0)) -> dict:
    # Plain def: FastAPI runs it in a worker thread, so inference does not block the event loop.
    det: Detector = request.app.state.detector
    max_bytes = det.settings.max_upload_mb * 2**20
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"file larger than {det.settings.max_upload_mb} MB")
    try:
        return det.predict(data, threshold)
    except UndecodableAudio as e:
        raise HTTPException(415, f"could not decode audio: {e}") from e
    except AudioTooLong as e:
        raise HTTPException(422, f"audio too long: {e}") from e


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:  # browsers ask for it at the root
    return FileResponse(STATIC / "favicon.ico")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
