"""The in-browser demo reads head.bin with plain JavaScript; pin down that format."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from genre_classifier import GENRES
from genre_classifier.models import ClipProbe

spec = importlib.util.spec_from_file_location(
    "export_web", Path(__file__).parents[1] / "scripts" / "export_web.py"
)
export_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_web)


def js_style_forward(meta: dict, weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mirror of runHead() in app/static/index.html."""
    x = x / np.linalg.norm(x)
    for i, layer in enumerate(meta["layers"]):
        w_end = layer["offset"] + layer["in"] * layer["out"]
        w = weights[layer["offset"] : w_end].reshape(layer["out"], layer["in"])
        x = w @ x + weights[w_end : w_end + layer["out"]]
        if i < len(meta["layers"]) - 1:
            x = 0.5 * x * (1 + np.vectorize(math.erf)(x / np.sqrt(2)))
    e = np.exp(x - x.max())
    return e / e.sum()


@pytest.mark.parametrize("hidden", [0, 32])
def test_exported_head_matches_torch(tmp_path, hidden):
    torch.manual_seed(0)
    head = ClipProbe(16, len(GENRES), hidden=hidden).eval()
    export_web.export_head(head.state_dict(), tmp_path, {"label_names": GENRES})
    meta = json.loads((tmp_path / "meta.json").read_text())
    weights = np.fromfile(tmp_path / "head.bin", dtype="<f4")

    x = torch.randn(16)
    with torch.no_grad():
        expected = torch.softmax(head(x[None]), dim=1)[0].numpy()
    np.testing.assert_allclose(js_style_forward(meta, weights, x.numpy()), expected, atol=1e-5)
    assert len(meta["layers"]) == (2 if hidden else 1)
