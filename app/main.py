"""Album Cover Genre Classifier — FastAPI server.

Run from the repository root:

    uvicorn app.main:app --host 0.0.0.0 --port 8000

Environment variables:
    MODEL_PATH   checkpoint to serve (default: models/clip_vit-l14_probe.pt)
    MAX_UPLOAD_MB  upload size limit (default: 10)
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
DEFAULT_MODEL = ROOT_DIR / "models" / "clip_vit-l14_probe.pt"
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)

# Guard against decompression bombs (a 300×300 cover is ~0.1 MP).
Image.MAX_IMAGE_PIXELS = 50_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests inject a predictor before startup; otherwise load the checkpoint.
    if getattr(app.state, "predictor", None) is None:
        from genre_classifier import Predictor

        path = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL))
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path} (set MODEL_PATH)")
        app.state.predictor = Predictor.from_checkpoint(path)
        app.state.model_path = str(path)
        print(f"✓ Loaded {app.state.predictor.meta.get('name')} on {app.state.predictor.device}")
    yield


app = FastAPI(
    title="Album Cover Genre Classifier",
    description="Upload an album cover image and receive a predicted music genre.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"])


class GenreScore(BaseModel):
    genre: str
    confidence: float


class PredictionResponse(BaseModel):
    genre: str
    confidence: float
    top5: list[GenreScore]
    all_scores: dict[str, float]


def _predictor(request: Request):
    return request.app.state.predictor


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: Annotated[UploadFile, File()]):
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_BYTES // 2**20} MB).")
    try:
        # Trust the bytes, not the client-supplied content type.
        image = Image.open(io.BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Could not decode image. Use JPEG, PNG or WebP.") from None

    scores = await run_in_threadpool(_predictor(request).predict, image.convert("RGB"))
    scores = [(g, round(c, 4)) for g, c in scores]
    return PredictionResponse(
        genre=scores[0][0],
        confidence=scores[0][1],
        top5=[GenreScore(genre=g, confidence=c) for g, c in scores[:5]],
        all_scores=dict(scores),
    )


@app.get("/health")
async def health(request: Request):
    p = _predictor(request)
    return {"status": "ok", "device": str(p.device), "model": p.meta.get("name")}


@app.get("/model")
async def model_info(request: Request):
    """Metadata of the served model, including its held-out test accuracy."""
    meta = _predictor(request).meta
    keys = ("name", "arch", "backbone", "val_top1", "test_top1", "test_top5")
    return {k: meta[k] for k in keys if k in meta} | {"num_classes": len(meta["label_names"])}


@app.get("/genres")
async def genres(request: Request):
    return {"genres": _predictor(request).label_names}
