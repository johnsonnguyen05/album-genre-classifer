"""Unified inference over any checkpoint produced by this project."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from genre_classifier.device import best_device
from genre_classifier.models import (
    CLIP_PROBE,
    EFFICIENTNET,
    ClipProbe,
    build_efficientnet,
    load_checkpoint,
)


class _ClipClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(pixel_values))


class Predictor:
    """Image(s) in, ranked ``(genre, probability)`` pairs out.

    Parameters
    ----------
    model:       maps a batch of preprocessed images to logits.
    preprocess:  maps a list of RGB PIL images to a batch tensor.
    label_names: class names in logit order.
    meta:        free-form model metadata (shown by the API).
    """

    def __init__(
        self,
        model: nn.Module,
        preprocess: Callable[[Sequence[Image.Image]], torch.Tensor],
        label_names: Sequence[str],
        meta: dict | None = None,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.label_names = list(label_names)
        self.meta = meta or {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: torch.device | str | None = None):
        device = torch.device(device) if device else best_device()
        state_dict, meta = load_checkpoint(path)
        labels = meta["label_names"]

        if meta["arch"] == EFFICIENTNET:
            from genre_classifier.transforms import eval_transform

            model = build_efficientnet(len(labels))
            model.load_state_dict(state_dict)
            tf = eval_transform(meta.get("img_size", 288))
            return cls(model, lambda imgs: torch.stack([tf(i) for i in imgs]), labels, meta, device)

        if meta["arch"] == CLIP_PROBE:
            from genre_classifier.clip import ClipImageEncoder

            head = ClipProbe(num_classes=len(labels), **meta["head"])
            head.load_state_dict(state_dict)
            encoder = ClipImageEncoder(meta["backbone"])
            return cls(_ClipClassifier(encoder, head), encoder.preprocess, labels, meta, device)

        raise ValueError(f"Unknown arch {meta['arch']!r} in {path}")

    @torch.no_grad()
    def predict_proba(self, images: Sequence[Image.Image]) -> torch.Tensor:
        images = [im if im.mode == "RGB" else im.convert("RGB") for im in images]
        batch = self.preprocess(images).to(self.device)
        return torch.softmax(self.model(batch).float(), dim=-1).cpu()

    def predict(self, image: Image.Image) -> list[tuple[str, float]]:
        probs = self.predict_proba([image])[0].tolist()
        return sorted(zip(self.label_names, probs, strict=True), key=lambda x: x[1], reverse=True)
