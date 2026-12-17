# Results

Held-out test set: 3000 covers, 150 per genre, 20 genres (chance = 5.0% top-1 / 25.0% top-5).

| Model | Val top-1 | **Test top-1** (95% CI) | Test top-5 | Macro-F1 | Params | CPU latency |
|---|---|---|---|---|---|---|
| EfficientNet-B2 (fine-tuned) | – | **31.1%** (29.4%–32.7%) | 67.0% | 0.296 | 8.4M | 396 ms |
| CLIP ViT-B/16 zero-shot | 31.5% | **33.1%** (31.4%–34.9%) | 70.2% | 0.309 | – | – |
| CLIP ViT-L/14 zero-shot | 37.0% | **36.2%** (34.6%–37.9%) | 77.1% | 0.364 | – | – |
| CLIP ViT-B/16 + MLP head | 49.7% | **49.3%** (47.4%–51.1%) | 85.6% | 0.486 | 86.5M | 106 ms |
| CLIP ViT-B/16 + linear probe | 49.0% | **49.8%** (48.0%–51.6%) | 85.6% | 0.495 | – | – |
| CLIP ViT-L/14 + linear probe | 57.1% | **58.1%** (56.3%–59.9%) | 90.6% | 0.578 | – | – |
| CLIP ViT-L/14 + MLP head | 58.5% | **58.8%** (57.1%–60.6%) | 91.2% | 0.585 | 304.4M | 386 ms |

## Selected model (highest val top-1): CLIP ViT-L/14 + MLP head

![confusion matrix](clip_vit-l14_mlp/confusion_matrix.png)

### Per-genre F1 (test)

| Genre | Precision | Recall | F1 |
|---|---|---|---|
| Classical | 0.84 | 0.88 | 0.86 |
| Reggae | 0.76 | 0.72 | 0.74 |
| HeavyMetal | 0.72 | 0.75 | 0.74 |
| DeathMetal | 0.72 | 0.75 | 0.73 |
| Country | 0.69 | 0.75 | 0.72 |
| HipHop | 0.70 | 0.72 | 0.71 |
| Punk | 0.63 | 0.69 | 0.66 |
| Soul | 0.60 | 0.62 | 0.61 |
| Grime | 0.62 | 0.60 | 0.61 |
| DoomMetal | 0.58 | 0.63 | 0.61 |
| Jazz | 0.61 | 0.57 | 0.59 |
| DrumNBass | 0.60 | 0.52 | 0.56 |
| LoFi | 0.53 | 0.59 | 0.56 |
| Techno | 0.46 | 0.57 | 0.51 |
| Blues | 0.48 | 0.46 | 0.47 |
| PsychedelicRock | 0.43 | 0.47 | 0.45 |
| Folk | 0.50 | 0.40 | 0.45 |
| Rock | 0.44 | 0.39 | 0.41 |
| Electronic | 0.42 | 0.34 | 0.38 |
| Pop | 0.36 | 0.34 | 0.35 |

### Most common confusions (true → predicted)

- DrumNBass → Techno: 31 of 150
- Folk → Country: 26 of 150
- DeathMetal → DoomMetal: 26 of 150
- Electronic → Pop: 25 of 150
- DoomMetal → DeathMetal: 24 of 150
- Rock → PsychedelicRock: 23 of 150
- Electronic → Techno: 23 of 150
- PsychedelicRock → Rock: 19 of 150
- Pop → Electronic: 18 of 150
- Grime → DrumNBass: 16 of 150

## Leakage check

668 of 3000 test covers have a train/val neighbour with CLIP cosine ≥ 0.9 (381 with the same label, 287 with a different one). Inspected pairs at this threshold were the same album artwork.

Across the full dataset, 20,000 images contain only 19,226 unique files: 1,416 images belong to byte-identical groups that carry two or more *different* genres (the same album filed under several genres). That label noise caps achievable single-label accuracy.

| Model | Test top-1 | Test top-1 without near-duplicates |
|---|---|---|
| CLIP ViT-B/16 + linear probe | 49.8% | 49.2% |
| CLIP ViT-B/16 + MLP head | 49.3% | 49.3% |
| CLIP ViT-B/16 zero-shot | 33.1% | 33.4% |
| CLIP ViT-L/14 + linear probe | 58.1% | 58.5% |
| CLIP ViT-L/14 + MLP head | 58.8% | 59.7% |
| CLIP ViT-L/14 zero-shot | 36.2% | 36.0% |
| EfficientNet-B2 (fine-tuned) | 31.1% | 29.9% |
