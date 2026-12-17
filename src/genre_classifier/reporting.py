"""Write per-model evaluation reports (metrics JSON + confusion-matrix plot)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def plot_confusion(cm: np.ndarray, label_names: list[str], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=max(cm_norm.max(), 1e-9))
    n = len(label_names)
    ax.set_xticks(range(n), label_names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), label_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=6,
                        color="white" if v > 0.5 * cm_norm.max() else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised rate")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(
    out_dir: str | Path, key: str, metrics: dict, label_names: list[str], info: dict
) -> Path:
    """Save ``reports/<key>/metrics.json`` and ``confusion_matrix.png``."""
    d = Path(out_dir) / key
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps({"info": info, **metrics}, indent=2))
    plot_confusion(
        np.array(metrics["confusion_matrix"]), label_names,
        f"{info.get('name', key)} — test top-1 {metrics['top1']:.1%}", d / "confusion_matrix.png",
    )
    return d
