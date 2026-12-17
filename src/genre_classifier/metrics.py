"""Classification metrics (numpy only, so they are cheap to unit-test)."""

from __future__ import annotations

import numpy as np


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y[:, None]).any(axis=1).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_prf(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.nan_to_num(tp / cm.sum(axis=0))
        recall = np.nan_to_num(tp / cm.sum(axis=1))
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    return {"precision": precision, "recall": recall, "f1": f1}


def bootstrap_ci(
    correct: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of a 0/1 vector (e.g. accuracy)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(probs: np.ndarray, y: np.ndarray, label_names: list[str]) -> dict:
    """All headline metrics for one model on one split."""
    n = len(label_names)
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(y, pred, n)
    prf = per_class_prf(cm)
    correct = (pred == y).astype(float)
    lo, hi = bootstrap_ci(correct)
    return {
        "n": int(len(y)),
        "top1": float(correct.mean()),
        "top1_ci95": [lo, hi],
        "top3": topk_accuracy(probs, y, 3),
        "top5": topk_accuracy(probs, y, 5),
        "macro_f1": float(prf["f1"].mean()),
        "per_class": {
            name: {k: float(v[i]) for k, v in prf.items()} for i, name in enumerate(label_names)
        },
        "confusion_matrix": cm.tolist(),
    }
