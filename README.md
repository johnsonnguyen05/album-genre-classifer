# Album Cover → Genre Classifier

Can you tell what an album sounds like from its cover? This project predicts one of
**20 music genres** from album art. It compares a fine-tuned CNN against frozen
CLIP embeddings, evaluates both on a held-out test set, and serves the best model
through a FastAPI app with a small web UI.

**Live demo: [huggingface.co/spaces/johnsonnguyen78/album-genre-classifier](https://huggingface.co/spaces/johnsonnguyen78/album-genre-classifier).**
The model runs entirely in your browser, so no server is involved and covers never
leave your device.

**Result:** a frozen CLIP ViT-L/14 encoder with a small MLP head gets
**58.8% top-1 / 91.2% top-5** on held-out test covers. The fine-tuned EfficientNet-B2
baseline gets **31.1% / 67.0%**. Chance is 5% / 25%.

![Confusion matrix of the served model](reports/clip_vit-l14_mlp/confusion_matrix.png)

## Results

Test set: 3,000 covers, 150 per genre, never used for training or model selection.
Validation accuracy picked the hyper-parameters and the served model. Full report:
[`reports/RESULTS.md`](reports/RESULTS.md).

| Model | Trainable params | Val top-1 | **Test top-1** (95% CI) | Test top-5 | Macro-F1 | CPU latency¹ |
|---|---|---|---|---|---|---|
| EfficientNet-B2, fine-tuned (original model) | 8.4M | –² | **31.1%** (29.4–32.7) | 67.0% | 0.296 | 350–400 ms |
| CLIP ViT-B/16 zero-shot | 0 | 31.5% | **33.1%** (31.4–34.9) | 70.2% | 0.309 | – |
| CLIP ViT-L/14 zero-shot | 0 | 37.0% | **36.2%** (34.6–37.9) | 77.1% | 0.364 | – |
| CLIP ViT-B/16 + linear probe | 10k | 49.0% | **49.8%** (48.0–51.6) | 85.6% | 0.495 | ≈ MLP row³ |
| CLIP ViT-B/16 + MLP head | 0.3M | 49.7% | **49.3%** (47.4–51.1) | 85.6% | 0.486 | 106 ms |
| CLIP ViT-L/14 + linear probe | 15k | 57.1% | **58.1%** (56.3–59.9) | 90.6% | 0.578 | ≈ MLP row³ |
| **CLIP ViT-L/14 + MLP head (served)** | 0.4M | **58.5%** | **58.8%** (57.1–60.6) | **91.2%** | **0.585** | 386 ms |
| CLIP ViT-L/14, 4-bit ONNX + MLP head (browser demo) | 0.4M | – | **58.2%** (56.5–60.0) | 90.7% | 0.579 | see below |

¹ Median single-image latency on CPU (Apple M5, 4 threads), measured end to end from
PIL image to probabilities. The baseline measured 348 ms and 396 ms in two runs.

² The baseline's original "val" split is this project's test split. See
[methodology](#evaluation-methodology).

³ Not measured separately. The backbone dominates the cost, and the heads differ by under 1 ms.

**Takeaways**

- **Pretraining matters more than fine-tuning here.** CLIP learned from 400M
  image–text pairs, so it already encodes "this looks like a metal record". Its
  *zero-shot* accuracy, with no training at all, beats the CNN fine-tuned on 17k
  covers. A linear classifier on its frozen embeddings almost doubles the CNN's accuracy.
- **Model scale matters a lot.** ViT-L/14 beats ViT-B/16 by about 9 points at
  about 3.6× the latency. The MLP head adds little over a linear probe; the gap is
  inside the confidence intervals.
- **Top-5 is the better measure of usefulness.** 91% of the time the true genre is
  in the top 5, which is why the UI shows the full ranking.

### Error analysis

Per-genre F1 ranges from **0.86 (Classical)** down to **0.35 (Pop)**. The
confusions mostly follow real musical neighbourhoods:

- **Electronic subgenres:** DrumNBass → Techno (21%), Electronic → Pop (17%) and → Techno (15%).
- **Metal subgenres:** DeathMetal ↔ DoomMetal (about 16% each way). HeavyMetal
  separates more easily, since its art is more colourful and illustrated.
- **Rock family:** Rock ↔ PsychedelicRock ↔ Blues; Folk → Country (17%).
- **Pop and Electronic** are the hardest classes. They have no consistent visual
  style, and their covers are often just a photo of the artist.

### Data quality and leakage check

Using the CLIP embeddings to look for near-duplicates turned up a real problem in the dataset:

- 20,000 images contain only **19,226 unique files**. **1,416 images** are byte-identical copies
  of the same cover **filed under two or more different genres**. For example, the
  same Smokey Robinson cover appears as both *Soul* and *Reggae*. In reality genre is
  multi-label, and this noise puts a hard ceiling on single-label accuracy.
- 668 test covers (22%) have a train/val neighbour with cosine ≥ 0.90. Every pair
  I inspected at that threshold was the same album art. With those removed, the served model
  scores **59.7%**, so overlap doesn't inflate the headline number. The fine-tuned
  CNN *drops* to 29.9%, which suggests it partly memorised duplicates.

## Evaluation methodology

- **Splits** ([`data.py`](src/genre_classifier/data.py)). The original project split
  the data 85/15 (stratified, seed 42) and trained the baseline on the 85%. This
  project reproduces that split exactly and uses the 15% as the **test set**, so the old
  checkpoint can be scored fairly on images it never saw. A stratified 15% of the
  remaining data is the **validation set** for all model selection:
  14,450 train / 2,550 val / 3,000 test.
- **Checking that the split was reproduced:** the baseline scores about 41–47% on its
  own training images but 31% on test, which confirms the test images are unseen.
  The baseline's originally reported "32.4% val accuracy" was the best of 20 epochs
  scored on this same split. That selection makes it slightly optimistic, which
  accounts for the gap to 31.1%.
- **Selection on val only.** Logistic-regression C and the MLP's width, dropout and
  weight decay were tuned on val. The test set was used only for final reporting.
- **95% confidence intervals** come from a percentile bootstrap (2,000 resamples).
  Differences under about 2 points between models are not significant.
- **End-to-end check.** The served checkpoints were re-scored from raw images through
  the same `Predictor` the API uses, and they match the cached-feature numbers
  (58.80% vs 58.77%).

## How it works

```
cover image ──► CLIP ViT-L/14 image encoder (frozen) ──► 768-d embedding (L2-normalised)
                                                         │
                                                         ▼
                                     MLP head 768→512→20 (0.4M params) ──► softmax
```

The image features are computed once and cached, so training a head takes seconds
on a laptop CPU. The deployable checkpoint holds only the head (1.6 MB) and the name
of the backbone, and the backbone is downloaded from Hugging Face.

### In-browser demo

The [live demo](https://huggingface.co/spaces/johnsonnguyen78/album-genre-classifier)
is the same page as the FastAPI app, served as static files. When no server answers
`/health`, the page runs the model itself:

- **Encoder:** a 4-bit ONNX export of CLIP ViT-L/14
  ([`Xenova/clip-vit-large-patch14`](https://huggingface.co/Xenova/clip-vit-large-patch14),
  194 MB, cached after the first visit), run with
  [Transformers.js](https://huggingface.co/docs/transformers.js). It uses the GPU through
  WebGPU where the browser has it, and multi-threaded WebAssembly otherwise. Multi-threading
  relies on cross-origin isolation headers, which are set in the Space config.
- **Head:** `scripts/export_web.py` writes the trained MLP head to a 1.6 MB float32 file,
  and the page runs it in a few dozen lines of JavaScript. `tests/test_export_web.py` checks
  that this file format reproduces the PyTorch head's outputs.

**Choosing the encoder.** Each candidate ONNX export was measured with
`scripts/eval_onnx.py` on 600 test covers, alongside the full-precision encoder on the same covers (57.5%):

| ONNX encoder | Download | Top-1 |
|---|---|---|
| ViT-B/16, 8-bit | 88 MB | 47.0% |
| ViT-L/14, 8-bit | 307 MB | 53.3% |
| **ViT-L/14, 4-bit** | **194 MB** | **56.3%** |

8-bit quantization of weights *and* activations cost 3–4 points, while 4-bit
weight-only quantization cost about 1. On the full test set the 4-bit encoder scores
58.2% top-1, against 58.8% at full precision. The browser's own image resizing shifts
probabilities by a point or two compared with Python, without changing the ranking.

**Speed** (Apple M5, Chrome): 0.2–0.6 s per cover with WebGPU, and about 2 s with
multi-threaded WebAssembly (8 s without cross-origin isolation).

## Project structure

```text
├── src/genre_classifier/     # installable package, shared by training and serving
│   ├── data.py               #   dataset loading + fixed train/val/test split
│   ├── models.py             #   EfficientNet-B2, ClipProbe head, checkpoint I/O
│   ├── clip.py               #   frozen CLIP image/text encoders
│   ├── predictor.py          #   unified inference for any checkpoint
│   ├── metrics.py            #   top-k, per-class P/R/F1, confusion matrix, bootstrap CI
│   └── reporting.py          #   metrics.json + confusion-matrix plots
├── scripts/
│   ├── extract_features.py   # cache CLIP embeddings for every split
│   ├── train_probe.py        # zero-shot + linear probe + MLP head, selected on val
│   ├── train_cnn.py          # EfficientNet-B2 fine-tuning (the baseline recipe)
│   ├── evaluate.py           # end-to-end test-set evaluation of any checkpoint
│   ├── check_duplicates.py   # leakage / duplicate analysis
│   ├── make_report.py        # builds reports/RESULTS.md
│   ├── export_web.py         # exports the head for the in-browser demo
│   ├── eval_onnx.py          # accuracy of the quantized browser encoder
│   └── sync_space.py         # publishes the demo to its Hugging Face Space
├── models/
│   ├── clip_vit-l14_probe.pt         # served model (head only)
│   ├── clip_vit-b16_probe.pt         # smaller, ~3.6× faster alternative
│   └── efficientnet_b2_baseline.pt   # original fine-tuned CNN
├── reports/                  # metrics JSON + confusion matrices per model, RESULTS.md
├── app/                      # FastAPI server + web UI (also runs standalone in a browser)
├── space/README.md           # Hugging Face Space card and config for the demo
├── tests/                    # pytest suite (no network or real weights needed)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml  # lint, tests, Docker build + smoke test
```

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app]"
uvicorn app.main:app --port 8000
```

Open http://localhost:8000 for the UI or http://localhost:8000/docs for the API docs.
The first start downloads the CLIP ViT-L/14 weights (about 1.7 GB). The server uses
CUDA, then Apple MPS, then CPU, whichever is available first.

To serve the lighter model instead:
`MODEL_PATH=models/clip_vit-b16_probe.pt uvicorn app.main:app`.

### Docker

```bash
docker compose up --build      # or: docker build -t genre-api . && docker run -p 8000:8000 genre-api
```

The image uses CPU-only PyTorch and bakes in the CLIP weights at build time, so
containers start without network access.

## API

| Endpoint | Description |
|---|---|
| `POST /predict` | multipart `file` (JPEG/PNG/WebP, ≤ 10 MB) → `genre`, `confidence`, `top5`, `all_scores` |
| `GET /model` | served model name, backbone, val/test accuracy |
| `GET /genres` | the 20 class names |
| `GET /health` | status, device, model name |

```bash
curl -F "file=@cover.jpg" http://localhost:8000/predict
```

```json
{"genre": "Rock", "confidence": 0.4063,
 "top5": [{"genre": "Rock", "confidence": 0.4063}, {"genre": "Pop", "confidence": ...}, ...],
 "all_scores": {"Rock": 0.4063, "Pop": ..., ...}}
```

Uploads are checked by decoding the bytes, not by trusting the declared content type.
Uploads that are too large are rejected with 413, and undecodable ones with 400.

## Reproducing the results

```bash
pip install -e ".[app,train,dev]"

python scripts/extract_features.py --backbone vit-b16   # ~5 min on Apple M5
python scripts/extract_features.py --backbone vit-l14   # ~15 min on Apple M5
python scripts/train_probe.py --backbone vit-b16        # ~1 min, CPU
python scripts/train_probe.py --backbone vit-l14

python scripts/evaluate.py models/efficientnet_b2_baseline.pt --key efficientnet_b2
python scripts/evaluate.py models/clip_vit-l14_probe.pt     --key clip_vit-l14_mlp
python scripts/evaluate.py models/clip_vit-b16_probe.pt     --key clip_vit-b16_mlp
python scripts/check_duplicates.py
python scripts/make_report.py                           # → reports/RESULTS.md

# In-browser demo: measure the quantized encoder, then export the head
python scripts/eval_onnx.py models/clip_vit-l14_probe.pt \
    --onnx-repo Xenova/clip-vit-large-patch14 --file vision_model_q4   # → reports/browser_demo.json
python scripts/export_web.py models/clip_vit-l14_probe.pt \
    --onnx-repo Xenova/clip-vit-large-patch14 --dtype q4 --download-mb 194 \
    --test-top1 0.5817 --test-top5 0.9067 --name "CLIP ViT-L/14 (4-bit) + MLP head"
```

To try the in-browser mode locally, serve `app/static/` with any static file server,
for example `python -m http.server -d app/static`.

**Deploying the demo.** After CI passes on `main`, the `deploy-space` job runs
`scripts/sync_space.py`. It uploads the page, the exported head and `space/README.md`
(the Space's config) to the Hugging Face Space, and only when something actually
changed. It needs a repository secret, `HF_TOKEN`, holding a Hugging Face token
with write access to the Space. To preview without uploading, run
`python scripts/sync_space.py --dry-run`.

The dataset ([`eong/20k-Album-Covers-within-20-Genres`](https://huggingface.co/datasets/eong/20k-Album-Covers-within-20-Genres),
about 240 MB, 1,000 covers per genre, from a
[Kaggle dataset](https://www.kaggle.com/datasets/michaeljkerr/20k-album-covers-within-20-genres))
downloads automatically on first use.

To retrain the CNN baseline (a few hours on a laptop GPU), run
`python scripts/train_cnn.py --epochs 20`. Add `--limit 64 --epochs 2` for a quick
smoke test.

## Development

```bash
pip install -e ".[app,dev]"
ruff check .
pytest -q
```

## Possible next steps

- **Treat genre as multi-label:** merge duplicate covers into one image with several
  labels and train with a sigmoid/BCE head. This removes the label noise described above.
- **Deduplicate before splitting**, so the test set has no near-copies of training images.
- **Fine-tune CLIP end to end** (or with LoRA) instead of only training a head on top.
- **Try newer backbones** (SigLIP, EVA-CLIP) under the same probe protocol.
