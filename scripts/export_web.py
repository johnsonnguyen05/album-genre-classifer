"""Export a trained CLIP probe head for the in-browser demo.

    python scripts/export_web.py models/clip_vit-l14_probe.pt \
        --onnx-repo Xenova/clip-vit-large-patch14 --dtype q4 \
        --test-top1 0.58 --test-top5 0.91

Writes app/static/model/head.bin (float32, little-endian) and meta.json. In the
browser, Transformers.js computes the CLIP image embedding from the ONNX model in
--onnx-repo; the page then runs this head on it in plain JavaScript. Pass the test
accuracy measured with that ONNX variant (scripts/eval_onnx.py), since quantising
the encoder can change it slightly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from genre_classifier.models import CLIP_PROBE, load_checkpoint


def export_head(state: dict, out_dir: str | Path, info: dict) -> int:
    """Write head.bin + meta.json; return the number of float32 values written.

    Layout: for each Linear layer in order, its weight (out x in, row-major) then
    its bias. meta.json lists each layer's sizes and offset into head.bin.
    """
    # ClipProbe.net is [Dropout, Linear, (GELU, Dropout, Linear)]; keep the Linear layers in order.
    linear_keys = sorted({k.rsplit(".", 1)[0] for k in state if k.endswith(".weight")},
                         key=lambda k: int(k.split(".")[1]))
    layers, chunks, offset = [], [], 0
    for key in linear_keys:
        w = state[f"{key}.weight"].float().numpy()
        b = state[f"{key}.bias"].float().numpy()
        layers.append({"in": w.shape[1], "out": w.shape[0], "offset": offset})
        chunks += [w.ravel(), b]
        offset += w.size + b.size

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.concatenate(chunks).astype("<f4").tofile(out / "head.bin")
    (out / "meta.json").write_text(json.dumps({**info, "layers": layers, "activation": "gelu"}, indent=1))
    return offset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--onnx-repo", required=True, help="Transformers.js model repo on the Hub")
    ap.add_argument("--dtype", required=True, help="Transformers.js dtype, e.g. q8 or q4")
    ap.add_argument("--download-mb", type=float, required=True, help="encoder download size")
    ap.add_argument("--test-top1", type=float, required=True)
    ap.add_argument("--test-top5", type=float, required=True)
    ap.add_argument("--name", help="display name (default: the checkpoint's)")
    ap.add_argument("--out", default="app/static/model")
    args = ap.parse_args()

    state, meta = load_checkpoint(args.checkpoint)
    if meta["arch"] != CLIP_PROBE:
        raise SystemExit("only CLIP probe checkpoints can run in the browser")
    n_floats = export_head(state, args.out, {
        "name": args.name or meta["name"],
        "label_names": meta["label_names"],
        "onnx_repo": args.onnx_repo,
        "dtype": args.dtype,
        "download_mb": args.download_mb,
        "test_top1": args.test_top1,
        "test_top5": args.test_top5,
    })
    print(f"wrote {args.out}/head.bin ({n_floats * 4 / 1e6:.2f} MB) and meta.json")


if __name__ == "__main__":
    main()
