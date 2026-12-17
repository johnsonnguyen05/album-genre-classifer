"""Train classifier heads on cached CLIP features and compare against zero-shot CLIP.

    python scripts/train_probe.py --backbone vit-b16

Models (all selected on the validation split, reported on test):
  * zero-shot  — cosine similarity to prompt embeddings, no training at all
  * logreg     — multinomial logistic regression (linear probe), C tuned on val
  * mlp        — 1-hidden-layer MLP head, hyper-parameters tuned on val

The head with the best val accuracy is saved to models/clip_<backbone>_probe.pt.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from genre_classifier.clip import BACKBONES, text_embeddings
from genre_classifier.labels import GENRES
from genre_classifier.metrics import summarize
from genre_classifier.models import CLIP_PROBE, ClipProbe, save_checkpoint
from genre_classifier.reporting import write_report

PROMPTS = [
    "an album cover of a {} record.",
    "the cover art of a {} album.",
    "a {} music album cover.",
]
SPOKEN = {"DrumNBass": "drum and bass", "HipHop": "hip hop", "LoFi": "lo-fi"}


def spoken(genre: str) -> str:
    return SPOKEN.get(genre) or re.sub(r"(?<!^)(?=[A-Z])", " ", genre).lower()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load(feat_dir: Path, split: str):
    d = np.load(feat_dir / f"{split}.npz")
    return d["x"], d["y"]


def zero_shot(model_id: str, x: np.ndarray) -> np.ndarray:
    # Prompt ensembling: average the normalised text embedding over templates.
    t = text_embeddings(model_id, [[p.format(spoken(g)) for g in GENRES] for p in PROMPTS])
    t = t.mean(0)
    t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    return softmax(100.0 * x @ t.T)


def fit_logreg(xtr, ytr, xva, yva):
    best = None
    for C in [0.5, 1, 2, 5, 10, 20, 50]:
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(xtr, ytr)
        acc = (clf.predict(xva) == yva).mean()
        print(f"    logreg C={C:<5} val_acc={acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc, C, clf = best
    head = ClipProbe(xtr.shape[1], len(GENRES), hidden=0)
    with torch.no_grad():
        head.net[1].weight.copy_(torch.from_numpy(clf.coef_).float())
        head.net[1].bias.copy_(torch.from_numpy(clf.intercept_).float())
    return head.eval(), {"C": C}, float(acc)


def train_mlp(xtr, ytr, xva, yva, hidden, dropout, lr, wd, epochs=200, patience=20, seed=0):
    torch.manual_seed(seed)
    head = ClipProbe(xtr.shape[1], len(GENRES), hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr, Ytr = torch.from_numpy(xtr), torch.from_numpy(ytr)
    Xva = torch.from_numpy(xva)
    best_acc, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(Xtr)).split(256):
            opt.zero_grad()
            loss_fn(head(Xtr[idx]), Ytr[idx]).backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            acc = (head(Xva).argmax(1).numpy() == yva).mean()
        if acc > best_acc:
            best_acc, bad = acc, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    return head.eval(), float(best_acc)


def fit_mlp(xtr, ytr, xva, yva):
    best = None
    for hidden, dropout, lr, wd in itertools.product([512, 1024], [0.3, 0.5], [1e-3], [1e-2, 5e-2]):
        head, acc = train_mlp(xtr, ytr, xva, yva, hidden, dropout, lr, wd)
        cfg = {"hidden": hidden, "dropout": dropout, "lr": lr, "weight_decay": wd}
        print(f"    mlp {cfg} val_acc={acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, cfg, head)
    acc, cfg, head = best
    return head, cfg, float(acc)


@torch.no_grad()
def head_proba(head: ClipProbe, x: np.ndarray) -> np.ndarray:
    return torch.softmax(head(torch.from_numpy(x)), dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=BACKBONES, default="vit-b16")
    ap.add_argument("--feat_dir", default="artifacts/features")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()

    bb, model_id = args.backbone, BACKBONES[args.backbone]
    feat_dir = Path(args.feat_dir) / bb
    xtr, ytr = load(feat_dir, "train")
    xva, yva = load(feat_dir, "val")
    xte, yte = load(feat_dir, "test")
    print(f"[{bb}] train {xtr.shape}  val {xva.shape}  test {xte.shape}")
    pretty = {"vit-b16": "ViT-B/16", "vit-l14": "ViT-L/14"}[bb]
    probs_dir = Path("artifacts/probs")
    probs_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    def report(key, name, p_val, p_test, extra):
        val_top1 = float((p_val.argmax(1) == yva).mean())
        m = summarize(p_test, yte, GENRES)
        info = {"name": name, "split": "test", "val_top1": val_top1, **extra}
        write_report(args.reports, key, m, GENRES, info)
        np.save(probs_dir / f"{key}.npy", p_test)
        summary[key] = {"val_top1": val_top1, "test_top1": m["top1"], "test_top5": m["top5"]}
        print(f"  → {key}: val={val_top1:.4f}  test top1={m['top1']:.4f}  top5={m['top5']:.4f}")
        return val_top1

    print("Zero-shot …")
    report(f"clip_{bb}_zeroshot", f"CLIP {pretty} zero-shot",
           zero_shot(model_id, xva), zero_shot(model_id, xte), {"prompts": PROMPTS})

    print("Logistic regression …")
    lr_head, lr_cfg, _ = fit_logreg(xtr, ytr, xva, yva)
    lr_val = report(f"clip_{bb}_logreg", f"CLIP {pretty} + linear probe",
                    head_proba(lr_head, xva), head_proba(lr_head, xte), {"hparams": lr_cfg})

    print("MLP head …")
    mlp_head, mlp_cfg, _ = fit_mlp(xtr, ytr, xva, yva)
    mlp_val = report(f"clip_{bb}_mlp", f"CLIP {pretty} + MLP head",
                     head_proba(mlp_head, xva), head_proba(mlp_head, xte), {"hparams": mlp_cfg})

    # Model selection on validation accuracy only.
    if mlp_val > lr_val:
        head, kind, val_top1 = mlp_head, "mlp", mlp_val
    else:
        head, kind, val_top1 = lr_head, "logreg", lr_val
    key = f"clip_{bb}_{kind}"
    meta = {
        "arch": CLIP_PROBE,
        "name": f"CLIP {pretty} + {'MLP head' if kind == 'mlp' else 'linear probe'}",
        "report_key": key,
        "backbone": model_id,
        "head": head.config(),
        "label_names": GENRES,
        "val_top1": val_top1,
        "test_top1": summary[key]["test_top1"],
        "test_top5": summary[key]["test_top5"],
    }
    path = Path(args.models) / f"clip_{bb}_probe.pt"
    save_checkpoint(path, head.state_dict(), meta)
    (Path(args.reports) / f"probe_summary_{bb}.json").write_text(json.dumps(summary, indent=2))
    print(f"Selected {key} (val {val_top1:.4f}) → {path}")


if __name__ == "__main__":
    main()
