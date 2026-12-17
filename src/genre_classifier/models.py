"""Model definitions and checkpoint I/O.

Checkpoint format (v2)::

    {"meta": {"arch": ..., "label_names": [...], ...}, "state_dict": {...}}

The original baseline checkpoint ({"model", "optimizer", "epoch", "val_acc"})
is still readable via ``load_checkpoint``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from genre_classifier.labels import GENRES

EFFICIENTNET = "efficientnet_b2"
CLIP_PROBE = "clip_probe"


def build_efficientnet(num_classes: int, pretrained: bool = False) -> nn.Module:
    weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes),
    )
    return model


class ClipProbe(nn.Module):
    """Classifier head on top of frozen, L2-normalised CLIP image embeddings.

    ``hidden=0`` gives a linear (multinomial logistic regression) probe.
    """

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 0, dropout: float = 0.0):
        super().__init__()
        self.in_dim, self.num_classes, self.hidden, self.dropout = (
            in_dim, num_classes, hidden, dropout,
        )
        if hidden:
            self.net = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_classes))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(F.normalize(features, dim=-1))

    def config(self) -> dict:
        return {"in_dim": self.in_dim, "hidden": self.hidden, "dropout": self.dropout}


def save_checkpoint(path: str | Path, state_dict: dict, meta: dict) -> None:
    if "arch" not in meta or "label_names" not in meta:
        raise ValueError("meta needs at least 'arch' and 'label_names'")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state_dict": state_dict}, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> tuple[dict, dict]:
    """Return ``(state_dict, meta)`` for both v2 and legacy checkpoints."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if "meta" in ckpt:
        return ckpt["state_dict"], ckpt["meta"]
    # Legacy baseline checkpoint written by the original train.py.
    meta = {
        "arch": EFFICIENTNET,
        "label_names": list(GENRES),
        "img_size": 288,
        "name": "EfficientNet-B2 (fine-tuned)",
        "epoch": ckpt.get("epoch"),
        "val_acc": ckpt.get("val_acc"),
    }
    return ckpt["model"], meta
