import torch

from genre_classifier import GENRES, Predictor
from genre_classifier.models import (
    EFFICIENTNET,
    ClipProbe,
    build_efficientnet,
    load_checkpoint,
    save_checkpoint,
)


def test_genres_match_dataset_classlabel():
    assert len(GENRES) == 20 and len(set(GENRES)) == 20
    assert GENRES[0] == "Blues" and GENRES[-1] == "Techno"


def test_checkpoint_roundtrip(tmp_path):
    head = ClipProbe(16, len(GENRES), hidden=8, dropout=0.1)
    meta = {"arch": "clip_probe", "label_names": GENRES, "head": head.config()}
    save_checkpoint(tmp_path / "h.pt", head.state_dict(), meta)
    sd, meta2 = load_checkpoint(tmp_path / "h.pt")
    assert meta2 == meta
    clone = ClipProbe(num_classes=len(GENRES), **meta2["head"])
    clone.load_state_dict(sd)


def test_legacy_checkpoint_is_readable(tmp_path):
    model = build_efficientnet(len(GENRES))
    torch.save({"epoch": 7, "val_acc": 0.3, "model": model.state_dict(),
                "optimizer": {}}, tmp_path / "old.pt")
    _, meta = load_checkpoint(tmp_path / "old.pt")
    assert meta["arch"] == EFFICIENTNET and meta["label_names"] == GENRES


def test_efficientnet_predictor_from_checkpoint(tmp_path):
    from PIL import Image

    model = build_efficientnet(len(GENRES))
    save_checkpoint(tmp_path / "e.pt", model.state_dict(),
                    {"arch": EFFICIENTNET, "label_names": GENRES, "img_size": 64})
    p = Predictor.from_checkpoint(tmp_path / "e.pt", device="cpu")
    ranked = p.predict(Image.new("RGBA", (50, 40)))  # non-RGB input is converted
    assert [g for g, _ in ranked] != [] and len(ranked) == 20
    probs = [c for _, c in ranked]
    assert probs == sorted(probs, reverse=True)
    assert abs(sum(probs) - 1) < 1e-4


def test_probe_normalises_features():
    head = ClipProbe(4, 3).eval()
    x = torch.randn(2, 4)
    torch.testing.assert_close(head(x), head(10 * x))
