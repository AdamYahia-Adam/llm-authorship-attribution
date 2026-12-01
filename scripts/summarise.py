"""Combine results.json files (one per model, or one per seed) into one table.

Usage:
    python scripts/summarise.py                # reads results/
    python scripts/summarise.py --root /content/drive/MyDrive/llm-attrib-results
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

COLUMNS = [
    ("in_distribution", "macro_f1", "In-dist"),
    ("in_distribution", "macro_f1_without_bloomz", "In-dist (no BLOOMZ)"),
    ("unseen_domain", "macro_f1", "Unseen domain"),
    ("unseen_domain", "macro_f1_without_bloomz", "Unseen (no BLOOMZ)"),
    ("unseen_domain", "auroc_human_vs_machine", "Unseen AUROC H/M"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    args = ap.parse_args()

    runs = defaultdict(dict)  # model -> seed -> run
    for path in sorted(Path(args.root).rglob("results.json")):
        rel = path.parent.relative_to(args.root)
        model = str(rel.parent) if rel.name.startswith("seed") else str(rel)
        for run in json.loads(path.read_text())["runs"]:
            runs[model][run["seed"]] = run  # later files win for the same seed

    header = ["Model", "Seeds"] + [c[2] for c in COLUMNS] + ["Train (min)"]
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for model, by_seed in runs.items():
        cells = [model, str(len(by_seed))]
        for split, metric, _ in COLUMNS:
            vals = [r[split].get(metric) for r in by_seed.values() if r.get(split)]
            vals = [v for v in vals if v is not None]
            cells.append(f"{np.mean(vals):.3f} ± {np.std(vals):.3f}" if vals else "–")
        cells.append(f"{np.mean([r['train_seconds'] for r in by_seed.values()]) / 60:.1f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
