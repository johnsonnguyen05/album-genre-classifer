"""
Album Cover Genre Classifier — FastAPI Server
=============================================
Loads best_model.pt and exposes a /predict endpoint
that accepts an image upload and returns the predicted genre.

Project structure:
  app/
  ├── main.py
  ├── requirements.txt
  ├── best_model.pt        ← your trained checkpoint
  ├── label_map.txt        ← saved during training
  └── static/
      └── index.html

Run with:
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import io
import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  — override via environment variables if needed
# ─────────────────────────────────────────────────────────────────────────────

MODEL_PATH     = os.getenv("MODEL_PATH",     "./best_model.pt")
LABEL_MAP_PATH = os.getenv("LABEL_MAP_PATH", "./label_map.txt")
IMG_SIZE       = 288
NUM_CLASSES    = 20
DEVICE         = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available()
                              else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# LABEL MAP
# ─────────────────────────────────────────────────────────────────────────────

FALLBACK_GENRES = [
    "Blues", "Classical", "Country", "Electronic", "Folk",
    "Hip-Hop", "Jazz", "Latin", "Metal", "New Age",
    "Pop", "Punk", "R&B", "Reggae", "Rock",
    "Soul", "Soundtrack", "Vocal", "World", "Alternative"
]

def load_label_map(path: str) -> dict:
    if Path(path).exists():
        label_map = {}
        with open(path, "r") as f:
            for line in f:
                idx, name = line.strip().split("\t")
                label_map[int(idx)] = name
        print(f"✓ Label map loaded from {path}")
        return label_map
    print(f"  label_map.txt not found — using fallback genre list")
    return {i: g for i, g in enumerate(FALLBACK_GENRES)}

LABEL_MAP = load_label_map(LABEL_MAP_PATH)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

def build_model(num_classes: int) -> nn.Module:
    model = models.efficientnet_b2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes),
    )
    return model

def load_model(model_path: str) -> nn.Module:
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at: {model_path}\n"
            f"Set the MODEL_PATH environment variable or place best_model.pt "
            f"in the same directory as main.py."
        )
    model = build_model(NUM_CLASSES).to(DEVICE)
    ckpt  = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"✓ Model loaded  ({DEVICE})  |  "
          f"epoch={ckpt.get('epoch','?')}  "
          f"val_acc={ckpt.get('val_acc','?')}")
    return model

MODEL = load_model(MODEL_PATH)

# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORM
# ─────────────────────────────────────────────────────────────────────────────

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Album Cover Genre Classifier",
    description="Upload an album cover image and receive a predicted music genre.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ─────────────────────────────────────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    genre:      str
    confidence: float
    top5:       list[dict]
    all_scores: dict

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r") as f:
        return f.read()


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    allowed = ("image/jpeg", "image/png", "image/webp")
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Use JPEG, PNG, or WebP."
        )

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze()

    scores = sorted(
        [(LABEL_MAP[i], round(probs[i].item(), 4)) for i in range(len(LABEL_MAP))],
        key=lambda x: x[1], reverse=True
    )

    return PredictionResponse(
        genre      = scores[0][0],
        confidence = scores[0][1],
        top5       = [{"genre": g, "confidence": c} for g, c in scores[:5]],
        all_scores = {g: c for g, c in scores},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(DEVICE), "model_path": MODEL_PATH}


@app.get("/genres")
async def genres():
    return {"genres": list(LABEL_MAP.values())}