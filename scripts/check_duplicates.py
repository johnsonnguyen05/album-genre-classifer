"""Leakage check: find test covers that (nearly) duplicate a training/validation cover.

Uses cached CLIP ViT-L/14 embeddings. On manual inspection, pairs with cosine
similarity ≥ 0.90 were the same artwork (re-encodes, crops, different scans).
Reports how many test images are affected and every model's test accuracy with them
removed. Also counts byte-identical images in the whole dataset and how many of
those carry conflicting genre labels (the same album filed under several genres).

    python scripts/check_duplicates.py --backbone vit-l14
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def exact_duplicates() -> dict:
    import hashlib
    from collections import defaultdict

    from datasets import Image, load_dataset

    from genre_classifier.data import DATASET_ID

    full = load_dataset(DATASET_ID, split="train").cast_column("image", Image(decode=False))
    labels, counts = defaultdict(set), defaultdict(int)
    for ex in full:
        h = hashlib.md5(ex["image"]["bytes"]).hexdigest()
        labels[h].add(ex["label"])
        counts[h] += 1
    return {
        "n_images": len(full),
        "n_unique": len(counts),
        "n_redundant_copies": len(full) - len(counts),
        "n_images_in_conflicting_label_groups": sum(
            c for h, c in counts.items() if len(labels[h]) > 1
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit-l14")
    ap.add_argument("--threshold", type=float, default=0.90)
    args = ap.parse_args()

    d = Path("artifacts/features") / args.backbone
    load = lambda s: np.load(d / f"{s}.npz")  # noqa: E731
    tr, va, te = load("train"), load("val"), load("test")
    ref_x = np.concatenate([tr["x"], va["x"]])
    ref_y = np.concatenate([tr["y"], va["y"]])
    sims = te["x"] @ ref_x.T
    nn_idx = sims.argmax(axis=1)
    nn_sim = sims[np.arange(len(te["x"])), nn_idx]

    result = {"backbone": args.backbone, "threshold": args.threshold, "n_test": len(nn_sim)}
    for t in (0.90, 0.95, 0.97, 0.99):
        result[f"n_test_with_neighbour_ge_{t}"] = int((nn_sim >= t).sum())
    dup = nn_sim >= args.threshold
    result["dup_same_label"] = int((dup & (ref_y[nn_idx] == te["y"])).sum())
    result["dup_diff_label"] = int((dup & (ref_y[nn_idx] != te["y"])).sum())

    keep = ~dup
    result["test_top1_deduplicated"] = {}
    for f in sorted(Path("artifacts/probs").glob("*.npy")):
        probs = np.load(f)
        correct = probs.argmax(1) == te["y"]
        result["test_top1_deduplicated"][f.stem] = {
            "all": float(correct.mean()),
            "deduplicated": float(correct[keep].mean()),
        }
    result["exact_duplicates"] = exact_duplicates()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/duplicates.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
