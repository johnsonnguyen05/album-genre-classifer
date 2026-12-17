# Build from the repository root:  docker build -t genre-api .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /srv

# CPU-only PyTorch wheels keep the image far smaller than the default CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[app]"

COPY app ./app
COPY models ./models

ARG MODEL_PATH=models/clip_vit-l14_probe.pt
ENV MODEL_PATH=/srv/${MODEL_PATH}

# Bake the frozen CLIP backbone into the image so containers start offline.
RUN python -c "import os; from genre_classifier import Predictor; Predictor.from_checkpoint(os.environ['MODEL_PATH'], device='cpu')"
ENV HF_HUB_OFFLINE=1

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
