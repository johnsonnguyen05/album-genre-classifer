"""Evaluate a checkpoint end-to-end (raw images → prediction) on the held-out test set.

    python scripts/evaluate.py models/efficientnet_b2_baseline.pt --key efficientnet_b2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from genre_classifier import Predictor
from genre_classifier.data import load_splits, to_rgb
from genre_classifier.metrics import summarize
from genre_classifier.reporting import write_report


def cpu_latency_ms(ckpt: str, image, n: int = 20) -> float:
    """Median single-image CPU latency, the setting the Docker image runs in."""
    torch.set_num_threads(4)
    p = Predictor.from_checkpoint(ckpt, device="cpu")
    for _ in range(3):
        p.predict(image)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        p.predict(image)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--key", required=True, help="report folder name under reports/")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out_dir", default="reports")
    args = ap.parse_args()

    splits = load_splits()
    ds = splits[args.split]
    predictor = Predictor.from_checkpoint(args.checkpoint)
    print(f"Evaluating {args.checkpoint} on {args.split} ({len(ds)}) — device {predictor.device}")

    probs = []
    for start in tqdm(range(0, len(ds), args.batch_size)):
        batch = ds[start : start + args.batch_size]
        probs.append(predictor.predict_proba([to_rgb(im) for im in batch["image"]]).numpy())
    probs = np.concatenate(probs)
    y = np.array(ds["label"])

    metrics = summarize(probs, y, splits.label_names)
    n_params = sum(p.numel() for p in predictor.model.parameters())
    info = {
        "name": predictor.meta.get("name", args.key),
        "checkpoint": args.checkpoint,
        "split": args.split,
        # Only v2 checkpoints have a true validation score; the legacy baseline's
        # "val_acc" was measured on what is now the test set, so it is not carried over.
        "val_top1": predictor.meta.get("val_top1"),
        "params_m": round(n_params / 1e6, 1),
        "cpu_latency_ms": round(cpu_latency_ms(args.checkpoint, to_rgb(ds[0]["image"])), 1),
    }
    out = write_report(args.out_dir, args.key, metrics, splits.label_names, info)
    if args.split == "test":
        Path("artifacts/probs").mkdir(parents=True, exist_ok=True)
        np.save(f"artifacts/probs/{args.key}.npy", probs)
    print(f"top1={metrics['top1']:.4f}  top5={metrics['top5']:.4f}  "
          f"macroF1={metrics['macro_f1']:.4f}  latency={info['cpu_latency_ms']}ms → {out}")


if __name__ == "__main__":
    main()
