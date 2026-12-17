"""Dataset loading and the fixed train / val / test split.

Split design
------------
The original project split the 20k images 85/15 with
``train_test_split(test_size=0.15, seed=42, stratify_by_column="label")`` and
trained the EfficientNet baseline on the 85% part. We reproduce that split
exactly and use its 15% part (3,000 images) as the held-out **test** set, so the
baseline checkpoint can be evaluated on images it never trained on. A fresh,
stratified validation set is carved out of the remaining 17,000 images for model
selection; the test set is only touched for final reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

from genre_classifier.labels import GENRES

DATASET_ID = "eong/20k-Album-Covers-within-20-Genres"
SEED = 42
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15  # of the non-test part


@dataclass
class Splits:
    train: object  # datasets.Dataset
    val: object
    test: object
    label_names: list[str]

    def __getitem__(self, name: str):
        return getattr(self, name)


def load_splits(seed: int = SEED) -> Splits:
    from datasets import load_dataset

    full = load_dataset(DATASET_ID, split="train")
    label_names = list(full.features["label"].names)
    if label_names != GENRES:
        raise ValueError(f"Dataset labels changed: {label_names}")

    outer = full.train_test_split(
        test_size=TEST_FRACTION, seed=seed, stratify_by_column="label"
    )
    inner = outer["train"].train_test_split(
        test_size=VAL_FRACTION, seed=seed, stratify_by_column="label"
    )
    return Splits(
        train=inner["train"], val=inner["test"], test=outer["test"], label_names=label_names
    )


def to_rgb(image):
    """Album covers come as RGB, RGBA, L or P; normalise to RGB."""
    return image if image.mode == "RGB" else image.convert("RGB")
