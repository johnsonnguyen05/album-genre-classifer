"""Fine-tune EfficientNet-B2 (ImageNet-pretrained) on album covers — the CNN baseline.

    python scripts/train_cnn.py --epochs 20

Recipe: warm up the new head with the backbone frozen, then unfreeze everything
and train with discriminative learning rates (backbone lr/10) and cosine decay.
The best epoch by validation accuracy is saved as a weights-only checkpoint
with metadata, readable by ``genre_classifier.Predictor``.

Note: ``models/efficientnet_b2_baseline.pt`` was produced by the original
version of this script, which trained on train+val (the 85% non-test part).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from genre_classifier.data import load_splits, to_rgb
from genre_classifier.device import best_device
from genre_classifier.models import EFFICIENTNET, build_efficientnet, save_checkpoint
from genre_classifier.transforms import IMG_SIZE, eval_transform, train_transform


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4, help="head lr; backbone uses lr/10")
    p.add_argument("--freeze_epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=5, help="early-stopping patience (epochs)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="models/efficientnet_b2.pt")
    p.add_argument("--limit", type=int, default=0, help="subsample train/val (smoke tests)")
    return p.parse_args()


class HFImageDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.data, self.transform = hf_dataset, transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return self.transform(to_rgb(item["image"])), item["label"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            with torch.autocast("cuda", enabled=scaler is not None):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def main():
    args = parse_args()
    device = best_device()
    set_seed(args.seed)
    print(f"EfficientNet-B2 fine-tuning | device: {device}")

    splits = load_splits(args.seed)
    labels = splits.label_names
    if args.limit:
        splits.train = splits.train.shuffle(seed=args.seed).select(range(args.limit))
        splits.val = splits.val.shuffle(seed=args.seed).select(range(args.limit))
    print(f"train {len(splits.train):,} | val {len(splits.val):,} | test {len(splits.test):,}")

    loader_kw = dict(
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(HFImageDataset(splits.train, train_transform()),
                              batch_size=args.batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(HFImageDataset(splits.val, eval_transform()),
                            batch_size=args.batch_size * 2, **loader_kw)

    model = build_efficientnet(len(labels), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Phase 1: head only.
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = None

    best_acc, bad_epochs, history = 0.0, 0, []
    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            print(f"→ unfreezing backbone at epoch {epoch}")
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.features.parameters(), "lr": args.lr / 10},
                {"params": model.classifier.parameters(), "lr": args.lr},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - args.freeze_epochs, eta_min=1e-6)

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        if scheduler:
            scheduler.step()

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch:>2}/{args.epochs}  train {tr_loss:.4f}/{tr_acc:.4f}  "
              f"val {va_loss:.4f}/{va_acc:.4f}  ({time.time() - t0:.0f}s)")

        if va_acc > best_acc:
            best_acc, bad_epochs = va_acc, 0
            save_checkpoint(args.output, model.state_dict(), {
                "arch": EFFICIENTNET, "name": "EfficientNet-B2 (fine-tuned)",
                "label_names": labels, "img_size": IMG_SIZE,
                "epoch": epoch, "val_top1": va_acc,
            })
        elif epoch > args.freeze_epochs:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping (no val improvement for {args.patience} epochs)")
                break

    Path(args.output).with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    print(f"best val_acc {best_acc:.4f} → {args.output}")


if __name__ == "__main__":
    main()
