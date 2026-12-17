"""Embed every image once with a frozen CLIP image encoder and cache the result.

    python scripts/extract_features.py --backbone vit-b16
    python scripts/extract_features.py --backbone vit-l14

Writes artifacts/features/<backbone>/{train,val,test}.npz with arrays
``x`` (N × D, L2-normalised float32) and ``y`` (N,).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from genre_classifier.clip import BACKBONES, ClipImageEncoder
from genre_classifier.data import load_splits, to_rgb
from genre_classifier.device import best_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=BACKBONES, default="vit-b16")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out_dir", default="artifacts/features")
    args = ap.parse_args()

    device = best_device()
    encoder = ClipImageEncoder(BACKBONES[args.backbone]).to(device)
    splits = load_splits()
    out = Path(args.out_dir) / args.backbone
    out.mkdir(parents=True, exist_ok=True)

    for name in ("train", "val", "test"):
        ds = splits[name]
        feats = []
        for start in tqdm(range(0, len(ds), args.batch_size), desc=f"{args.backbone}/{name}"):
            batch = ds[start : start + args.batch_size]
            pix = encoder.preprocess([to_rgb(im) for im in batch["image"]]).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type != "cpu"):
                feats.append(encoder(pix).float().cpu().numpy())
        x = np.concatenate(feats).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        np.savez(out / f"{name}.npz", x=x, y=np.array(ds["label"], dtype=np.int64))
        print(f"  {name}: {x.shape} → {out / f'{name}.npz'}")


if __name__ == "__main__":
    main()
