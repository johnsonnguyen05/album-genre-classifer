---
title: Album Cover Genre Classifier
emoji: 💿
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: Guess a music genre from album cover art
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Guess the genre from the cover

Upload, drop or paste an album cover, and the model ranks 20 music genres by how well the artwork fits.

**Everything runs in your browser.** The page downloads a 4-bit CLIP ViT-L/14 image encoder (194 MB, cached after
the first visit) and runs it with [Transformers.js](https://huggingface.co/docs/transformers.js), on the GPU through
WebGPU where available. A small MLP head trained on CLIP embeddings then ranks the genres in plain JavaScript.
Your covers never leave your device.

On 3,000 held-out test covers this browser version gets **58.2% top-1** and **90.7% top-5** accuracy
(chance is 5% / 25%). The full-precision server version gets 58.8% / 91.2%, and a fine-tuned EfficientNet-B2
baseline gets 31.1% / 67.0%.

Trained on the [20k Album Covers within 20 Genres](https://huggingface.co/datasets/eong/20k-Album-Covers-within-20-Genres)
dataset. Code, evaluation methodology and full results:
https://github.com/johnsonnguyen05/album-genre-classifer
