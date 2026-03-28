# Album Cover Genre Prediction

A deep-learning project that predicts music genre from album cover images.

This repository contains:

- A training script (`train.py`) and training dependencies at the project root.
- A FastAPI inference app in `app/`.
- A Dockerized setup to run the API in containers.

## Features

- Image classification with PyTorch + TorchVision (EfficientNet-B2 head).
- FastAPI server with:
  - `POST /predict` for image inference
  - `GET /health` for health checks
  - `GET /genres` for supported class labels
  - `GET /` serving a simple web UI from `app/static/index.html`
- Model checkpoint and label map loading from file or environment variables.
- Docker support:
  - Compose-based run
  - Direct Docker build/run

## Model Performance

The current `best_model.pt` was selected by validation accuracy during training.

- Best validation accuracy (`val_acc`): **0.3243**
- Equivalent percentage: **32.43%**

This value comes from the training summary:

```text
Training complete!  Best val_acc = 0.3243
Best model saved to: /content/drive/MyDrive/album_checkpoints/best_model.pt
```

## Project Structure

```text
genre-prediction/
├── requirements.txt          # training dependencies
├── train.py                  # training script
├── docker-compose.yml        # compose-based API startup
├── checkpoints/              # training checkpoints (generated)
└── app/
    ├── main.py               # FastAPI app
    ├── requirements.txt      # inference/API dependencies
    ├── Dockerfile            # container image definition
    ├── best_model.pt         # model checkpoint used by API
    ├── label_map.txt         # class index -> genre mapping
    └── static/
        └── index.html
```

## Requirements

- Python 3.9+ (3.11 recommended)
- pip
- Optional for containers:
  - Docker Engine
  - Docker Compose (v2, via `docker compose`)

## Dataset

Training data comes from the Hugging Face dataset:

- `eong/20k-Album-Covers-within-20-Genres`
- Link: https://huggingface.co/datasets/eong/20k-Album-Covers-within-20-Genres

Genres available in this project label mapping (`app/label_map.txt`):

- Blues
- Classical
- Country
- DeathMetal
- DoomMetal
- DrumNBass
- Electronic
- Folk
- Grime
- HeavyMetal
- HipHop
- Jazz
- LoFi
- Pop
- PsychedelicRock
- Punk
- Reggae
- Rock
- Soul
- Techno

## Run Locally (Without Docker)

Run the API directly on your machine.

Important: to run the FastAPI app, install dependencies from inside `app/` (not the root training `requirements.txt`).

1. Go to the app directory:

```bash
cd app
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install app dependencies:

```bash
pip install -r requirements.txt
```

4. Start the FastAPI server:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

5. Open:

- App UI: http://localhost:8000
- API docs: http://localhost:8000/docs

## Run With Docker (Way 1: Docker Compose)

From the project root:

```bash
docker compose up --build
```

Open:

- App UI: http://localhost:8000
- API docs: http://localhost:8000/docs

Stop:

```bash
docker compose down
```

## Run With Docker (Way 2: Direct Docker CLI)

From the project root:

1. Build image:

```bash
docker build -t genre-api ./app
```

2. Run container:

```bash
docker run --rm -p 8000:8000 --name genre-api genre-api
```

Open:

- App UI: http://localhost:8000
- API docs: http://localhost:8000/docs

Stop:

- Press `Ctrl+C` in the running terminal.

## Environment Variables

The app supports these variables:

- `MODEL_PATH` (default: `./best_model.pt`)
- `LABEL_MAP_PATH` (default: `./label_map.txt`)

Examples:

```bash
MODEL_PATH=./best_model.pt LABEL_MAP_PATH=./label_map.txt uvicorn main:app --reload
```

In Docker Compose, these are already set in `docker-compose.yml`.

## API Usage

### `POST /predict`

Accepts a multipart image file (`jpeg`, `png`, `webp`) and returns:

- top predicted `genre`
- `confidence`
- `top5` predictions
- `all_scores`

Quick curl example:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/cover.jpg"
```

### `GET /health`

Returns service health, active device, and model path.

### `GET /genres`

Returns the list of supported genres.

## Training (Optional)

Training uses root-level files:

```bash
pip install -r requirements.txt
python train.py
```

Saved checkpoints are typically written under `checkpoints/`.

## Troubleshooting

- Model not found:
  - Ensure `app/best_model.pt` exists, or set `MODEL_PATH`.
- Label map not found:
  - Ensure `app/label_map.txt` exists, or set `LABEL_MAP_PATH`.
- Port already in use:
  - Change host port mapping (for Docker) or run uvicorn on another port.
- Slow/CPU inference:
  - The app auto-selects `cuda`, then `mps`, then `cpu`.

## License
