"""Aggregate reports/*/metrics.json into reports/RESULTS.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from genre_classifier.labels import GENRES

REPORTS = Path("reports")


def pct(x):
    return f"{100 * x:.1f}%"


def exact_lines(d: dict) -> list[str]:
    e = d.get("exact_duplicates")
    if not e:
        return []
    return [
        f"Across the full dataset, {e['n_images']:,} images contain only {e['n_unique']:,} "
        f"unique files: {e['n_images_in_conflicting_label_groups']:,} images belong to byte-identical "
        "groups that carry two or more *different* genres (the same album filed under several genres). "
        "That label noise caps achievable single-label accuracy.", "",
    ]


def main():
    rows = []
    for f in sorted(REPORTS.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append((f.parent.name, m))
    rows.sort(key=lambda r: r[1]["top1"])

    out = ["# Results", "",
           f"Held-out test set: {rows[0][1]['n']} covers, 150 per genre, 20 genres "
           "(chance = 5.0% top-1 / 25.0% top-5).", "",
           "| Model | Val top-1 | **Test top-1** (95% CI) | Test top-5 | Macro-F1 | "
           "Params | CPU latency |",
           "|---|---|---|---|---|---|---|"]
    for _, m in rows:
        info = m["info"]
        lo, hi = m["top1_ci95"]
        val = pct(info["val_top1"]) if info.get("val_top1") is not None else "–"
        params = f"{info['params_m']}M" if "params_m" in info else "–"
        lat = f"{info['cpu_latency_ms']:.0f} ms" if "cpu_latency_ms" in info else "–"
        out.append(f"| {info['name']} | {val} | **{pct(m['top1'])}** ({pct(lo)}–{pct(hi)}) | "
                   f"{pct(m['top5'])} | {m['macro_f1']:.3f} | {params} | {lat} |")

    # The "best" model is chosen on validation accuracy, never on test.
    best_key, best = max(
        (r for r in rows if r[1]["info"].get("val_top1") is not None),
        key=lambda r: r[1]["info"]["val_top1"],
    )
    out += ["", f"## Selected model (highest val top-1): {best['info']['name']}", "",
            f"![confusion matrix]({best_key}/confusion_matrix.png)", "",
            "### Per-genre F1 (test)", "", "| Genre | Precision | Recall | F1 |", "|---|---|---|---|"]
    pcs = sorted(best["per_class"].items(), key=lambda kv: -kv[1]["f1"])
    for g, v in pcs:
        out.append(f"| {g} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |")

    cm = np.array(best["confusion_matrix"])
    off = [(cm[i, j], GENRES[i], GENRES[j]) for i in range(20) for j in range(20) if i != j]
    off.sort(reverse=True)
    out += ["", "### Most common confusions (true → predicted)", ""]
    out += [f"- {t} → {p}: {n} of {cm[GENRES.index(t)].sum()}" for n, t, p in off[:10]]

    dup_file = REPORTS / "duplicates.json"
    if dup_file.exists():
        d = json.loads(dup_file.read_text())
        out += ["", "## Leakage check", "",
                f"{d['n_test_with_neighbour_ge_' + str(d['threshold'])]} of {d['n_test']} test covers "
                f"have a train/val neighbour with CLIP cosine ≥ {d['threshold']} "
                f"({d['dup_same_label']} with the same label, {d['dup_diff_label']} with a "
                "different one). Inspected pairs at this threshold were the same album artwork.",
                "",
                *exact_lines(d),
                "| Model | Test top-1 | Test top-1 without near-duplicates |", "|---|---|---|"]
        names = {k: m["info"]["name"] for k, m in rows}
        for k, v in d["test_top1_deduplicated"].items():
            out.append(f"| {names.get(k, k)} | {pct(v['all'])} | {pct(v['deduplicated'])} |")

    (REPORTS / "RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
