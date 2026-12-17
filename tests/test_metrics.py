import numpy as np
import pytest

from genre_classifier.metrics import (
    bootstrap_ci,
    confusion_matrix,
    per_class_prf,
    summarize,
    topk_accuracy,
)


def test_topk_accuracy():
    probs = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.5, 0.4, 0.1]])
    y = np.array([0, 1, 2])
    assert topk_accuracy(probs, y, 1) == pytest.approx(1 / 3)
    assert topk_accuracy(probs, y, 2) == pytest.approx(2 / 3)
    assert topk_accuracy(probs, y, 3) == 1.0


def test_confusion_and_prf():
    cm = confusion_matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    prf = per_class_prf(cm)
    assert prf["precision"].tolist() == pytest.approx([1.0, 2 / 3])
    assert prf["recall"].tolist() == pytest.approx([0.5, 1.0])


def test_prf_handles_never_predicted_class():
    cm = confusion_matrix(np.array([0, 1]), np.array([0, 0]), 3)
    prf = per_class_prf(cm)
    assert np.isfinite(prf["f1"]).all()
    assert prf["f1"][2] == 0.0


def test_bootstrap_ci_brackets_mean():
    correct = np.r_[np.ones(300), np.zeros(700)]
    lo, hi = bootstrap_ci(correct)
    assert lo < 0.3 < hi
    assert hi - lo < 0.07


def test_summarize_keys():
    probs = np.eye(3)[[0, 1, 2, 0]]
    m = summarize(probs, np.array([0, 1, 2, 1]), ["a", "b", "c"])
    assert m["top1"] == 0.75 and m["n"] == 4
    assert set(m["per_class"]) == {"a", "b", "c"}
