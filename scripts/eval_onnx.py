"""Test-set accuracy of a browser (ONNX / Transformers.js) CLIP encoder + our trained head.

The in-browser demo cannot run the full-precision encoder (1.2 GB), so it uses a
quantised ONNX export. Quantisation changes the embeddings slightly; this script
measures what that costs, using the exact ONNX file the browser downloads.

    python scripts/eval_onnx.py models/clip_vit-l14_probe.pt \
        --onnx-repo Xenova/clip-vit-large-patch14 --file vision_model_q4 [--limit 600]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from transformers import CLIPImageProcessor

from genre_classifier.data import load_splits, to_rgb
from genre_classifier.metrics import summarize
from genre_classifier.models import ClipProbe, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--onnx-repo", required=True)
    ap.add_argument("--file", required=True, help="ONNX file name in onnx/, without .onnx")
    ap.add_argument("--limit", type=int, default=0, help="random subset of the test set")
    ap.add_argument("--out", default="reports/browser_demo.json")
    args = ap.parse_args()

    state, meta = load_checkpoint(args.checkpoint)
    head = ClipProbe(num_classes=len(meta["label_names"]), **meta["head"])
    head.load_state_dict(state)
    head.eval()

    test = load_splits().test
    if args.limit:
        idx = np.random.default_rng(0).choice(len(test), args.limit, replace=False)
        test = test.select(idx.tolist())
    y = np.array(test["label"])

    proc = CLIPImageProcessor.from_pretrained(args.onnx_repo)
    path = hf_hub_download(args.onnx_repo, f"onnx/{args.file}.onnx")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = next(o.name for o in sess.get_outputs() if "image_embeds" in o.name)

    t0, embs = time.time(), []
    for s in range(0, len(test), 32):
        batch = test[s : s + 32]
        pix = proc(images=[to_rgb(im) for im in batch["image"]], return_tensors="np")["pixel_values"]
        if "float16" in inp.type:
            pix = pix.astype(np.float16)
        embs.append(sess.run([out], {inp.name: pix})[0].astype(np.float32))
    x = np.concatenate(embs)

    with torch.no_grad():
        probs = torch.softmax(head(torch.from_numpy(x)), dim=1).numpy()
    m = summarize(probs, y, meta["label_names"])
    result = {
        "checkpoint": args.checkpoint,
        "onnx_repo": args.onnx_repo,
        "onnx_file": f"onnx/{args.file}.onnx",
        "onnx_mb": round(Path(path).stat().st_size / 1e6, 1),
        "n": m["n"],
        "top1": m["top1"],
        "top1_ci95": m["top1_ci95"],
        "top5": m["top5"],
        "macro_f1": m["macro_f1"],
        "seconds_per_image_cpu": round((time.time() - t0) / len(test), 3),
    }
    if not args.limit:
        Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
