import io

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from genre_classifier import GENRES, Predictor


class _MeanColour(nn.Module):
    """Tiny deterministic 'model': logits from mean RGB, so tests need no weights."""

    def __init__(self, n):
        super().__init__()
        self.fc = nn.Linear(3, n)
        torch.manual_seed(0)
        nn.init.normal_(self.fc.weight)

    def forward(self, x):
        return self.fc(x.mean(dim=(2, 3)))


@pytest.fixture
def fake_predictor():
    def preprocess(images):
        return torch.stack([
            torch.from_numpy(np.asarray(im.resize((8, 8)), dtype=np.float32))
            .permute(2, 0, 1) / 255
            for im in images
        ])

    return Predictor(_MeanColour(len(GENRES)), preprocess, GENRES,
                     meta={"name": "fake", "arch": "test", "label_names": GENRES,
                           "test_top1": 0.5, "test_top5": 0.9})


def png_bytes(colour=(200, 30, 30), size=(64, 64), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format=fmt)
    return buf.getvalue()
