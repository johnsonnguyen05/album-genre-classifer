"""
Album Cover Genre Classifier
==============================
Dataset : eong/20k-Album-Covers-within-20-Genres  (HuggingFace)
Model   : EfficientNet-B2  (pretrained on ImageNet, fine-tuned)
Task    : 20-class image classification
"""

import os
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image

# Optional but helpful for progress bars
try:
    from tqdm import tqdm
    TQDM = True
except ImportError:
    TQDM = False

# ── Hugging Face datasets ────────────────────────────────────────────────────
from datasets import load_dataset


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIG / ARGS
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train album-cover genre classifier")
    parser.add_argument("--epochs",      type=int,   default=20)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-4,
                        help="Learning rate for the fine-tuned head. "
                             "Backbone uses lr/10.")
    parser.add_argument("--val_split",   type=float, default=0.15,
                        help="Fraction of training data used for validation")
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--num_workers", type=int,   default=4)
    parser.add_argument("--output_dir",  type=str,   default="./checkpoints")
    parser.add_argument("--freeze_epochs", type=int, default=3,
                        help="Epochs to train only the head before unfreezing backbone")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  GENRE LABEL MAPPING
# ─────────────────────────────────────────────────────────────────────────────

GENRES = [
    "Blues", "Classical", "Country", "Electronic", "Folk",
    "Hip-Hop", "Jazz", "Latin", "Metal", "New Age",
    "Pop", "Punk", "R&B", "Reggae", "Rock",
    "Soul", "Soundtrack", "Vocal", "World", "Alternative"
]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATASET WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

class AlbumCoverDataset(Dataset):
    """
    Wraps a HuggingFace dataset split.
    Each example has keys: 'image' (PIL Image) and 'label' (int 0-19).
    """

    def __init__(self, hf_dataset, transform=None):
        self.data      = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item  = self.data[idx]
        image = item["image"]

        # Ensure RGB (some covers may be RGBA or grayscale)
        if image.mode != "RGB":
            image = image.convert("RGB")

        label = item["label"]

        if self.transform:
            image = self.transform(image)

        return image, label


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────

# EfficientNet-B2 expects 288×288 by default; 260 is also common.
IMG_SIZE = 288

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.3, hue=0.05),
    transforms.RandomRotation(15),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet stats
                         std =[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MODEL
# ─────────────────────────────────────────────────────────────────────────────

def build_model(num_classes: int = 20) -> nn.Module:
    """
    EfficientNet-B2 pretrained on ImageNet.
    Replace the classifier head for num_classes outputs.
    """
    weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1
    model   = models.efficientnet_b2(weights=weights)

    # Freeze backbone initially
    for param in model.parameters():
        param.requires_grad = False

    # Replace the classification head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes),
    )

    return model


def unfreeze_backbone(model: nn.Module):
    """Unfreeze all parameters after head warm-up."""
    for param in model.parameters():
        param.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# 6.  TRAINING / EVAL LOOPS
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train() if training else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()

    iterator = tqdm(loader, leave=False) if TQDM else loader

    with ctx:
        for images, labels in iterator:
            images, labels = images.to(device), labels.to(device)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss    = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# 7.  UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_optimizer(model, lr: float):
    """
    Different learning rates for backbone vs head.
    Backbone trains at lr/10 to preserve pretrained features.
    """
    head_params     = list(model.classifier.parameters())
    head_ids        = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters()
                       if id(p) not in head_ids]

    return optim.AdamW([
        {"params": backbone_params, "lr": lr / 10},
        {"params": head_params,     "lr": lr},
    ], weight_decay=1e-4)


def save_checkpoint(model, optimizer, epoch, val_acc, path):
    torch.save({
        "epoch":     epoch,
        "val_acc":   val_acc,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    print(f"  ✓ Checkpoint saved → {path}")


def load_checkpoint(model, optimizer, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    print(f"  Resumed from epoch {ckpt['epoch']}  (val_acc={ckpt['val_acc']:.4f})")
    return ckpt["epoch"], ckpt["val_acc"]


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps"  if torch.backends.mps.is_available()
                          else "cpu")
    print(f"\n{'='*60}")
    print(f"  Album Cover Genre Classifier  |  device: {device}")
    print(f"{'='*60}\n")

    set_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── 8a. Load dataset from Hugging Face ───────────────────────────────────
    print("Loading dataset from HuggingFace…")
    raw = load_dataset("eong/20k-Album-Covers-within-20-Genres",
                       trust_remote_code=True)

    # The dataset only has a 'train' split; we carve out validation ourselves.
    full_train = raw["train"]

    # Stratified split: keep class balance in val set
    print(f"  Total examples : {len(full_train):,}")

    # Use HF's train_test_split (shuffled, stratified by label)
    split      = full_train.train_test_split(
                     test_size=args.val_split,
                     seed=args.seed,
                     stratify_by_column="label")
    train_hf   = split["train"]
    val_hf     = split["test"]

    print(f"  Train : {len(train_hf):,}  |  Val : {len(val_hf):,}")

    # Infer genre names from dataset features if available
    if hasattr(full_train.features["label"], "names"):
        genre_names = full_train.features["label"].names
    else:
        genre_names = GENRES
    num_classes = len(genre_names)
    print(f"  Classes ({num_classes}): {', '.join(genre_names)}\n")

    # ── 8b. Datasets & DataLoaders ───────────────────────────────────────────
    train_ds = AlbumCoverDataset(train_hf, transform=TRAIN_TRANSFORMS)
    val_ds   = AlbumCoverDataset(val_hf,   transform=VAL_TRANSFORMS)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=True
    )

    # ── 8c. Model, loss, optimizer ───────────────────────────────────────────
    model     = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Warm-up optimizer (head only — backbone frozen)
    head_optimizer = optim.AdamW(
        model.classifier.parameters(), lr=args.lr, weight_decay=1e-4
    )
    # Full optimizer (used after unfreezing)
    full_optimizer = None

    # LR scheduler (cosine annealing over total epochs)
    scheduler = None  # created after unfreeze

    # ── 8d. Training loop ────────────────────────────────────────────────────
    best_val_acc  = 0.0
    best_ckpt     = os.path.join(args.output_dir, "best_model.pt")
    history       = {"train_loss": [], "val_loss": [],
                     "train_acc":  [], "val_acc":  []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ── Phase transition: unfreeze backbone after warm-up ─────────────
        if epoch == args.freeze_epochs + 1:
            print(f"\n  → Unfreezing backbone at epoch {epoch}")
            unfreeze_backbone(model)
            full_optimizer = get_optimizer(model, args.lr)
            scheduler      = optim.lr_scheduler.CosineAnnealingLR(
                                 full_optimizer,
                                 T_max=args.epochs - args.freeze_epochs,
                                 eta_min=1e-6)

        optimizer = full_optimizer if full_optimizer else head_optimizer

        # ── Train ─────────────────────────────────────────────────────────
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True
        )

        # ── Validate ──────────────────────────────────────────────────────
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, training=False
        )

        if scheduler:
            scheduler.step()

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:>3}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"({elapsed:.1f}s)")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_acc, best_ckpt)

        # Save periodic checkpoint every 5 epochs
        if epoch % 5 == 0:
            ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch:03d}.pt")
            save_checkpoint(model, optimizer, epoch, val_acc, ckpt_path)

    print(f"\n{'='*60}")
    print(f"  Training complete!  Best val_acc = {best_val_acc:.4f}")
    print(f"  Best model saved to: {best_ckpt}")
    print(f"{'='*60}\n")

    # ── 8e. Save genre label mapping alongside model ──────────────────────────
    label_map = {i: name for i, name in enumerate(genre_names)}
    label_map_path = os.path.join(args.output_dir, "label_map.txt")
    with open(label_map_path, "w") as f:
        for idx, name in label_map.items():
            f.write(f"{idx}\t{name}\n")
    print(f"  Label map saved to: {label_map_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  INFERENCE HELPER  (importable)
# ─────────────────────────────────────────────────────────────────────────────

def predict(image_path: str, checkpoint_path: str,
            num_classes: int = 20,
            label_map: dict = None,
            device: str = "cpu") -> dict:
    """
    Predict the genre of a single album cover image.

    Args:
        image_path      : path to a .jpg / .png image
        checkpoint_path : path to a saved .pt checkpoint
        num_classes     : number of output classes (default 20)
        label_map       : dict {int: genre_name}
        device          : 'cuda', 'mps', or 'cpu'

    Returns:
        {"genre": str, "confidence": float, "scores": dict}
    """
    device = torch.device(device)
    model  = build_model(num_classes).to(device)
    ckpt   = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = VAL_TRANSFORMS(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze()

    top_idx   = probs.argmax().item()
    top_prob  = probs[top_idx].item()
    genre_out = label_map[top_idx] if label_map else str(top_idx)

    scores = {}
    if label_map:
        for i, prob in enumerate(probs.tolist()):
            scores[label_map.get(i, str(i))] = round(prob, 4)

    return {"genre": genre_out, "confidence": round(top_prob, 4), "scores": scores}


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()