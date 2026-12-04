"""Is one model's paraphrase drop significantly larger than another's?

Each model gives two prediction files on the same texts: originals and paraphrases.
The per-text drop (correct on original minus correct on paraphrase) is compared between
models with a paired bootstrap over texts (difference-in-differences).

Usage:
    python scripts/drop_significance.py \
        TF-IDF=orig.csv,para.csv RoBERTa=orig.csv,para.csv DeBERTa=orig.csv,para.csv
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from significance import load_aligned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=original.csv,paraphrase.csv")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    files = {}
    for m in args.models:
        name, paths = m.split("=", 1)
        orig, para = paths.split(",")
        files[f"{name}|o"], files[f"{name}|p"] = orig, para
    y, preds = load_aligned(files)
    names = list(dict.fromkeys(k.split("|")[0] for k in files))
    drop = {n: (preds[f"{n}|o"] == y).astype(float) - (preds[f"{n}|p"] == y).astype(float)
            for n in names}
    rng = np.random.default_rng(args.seed)
    out = {"n_texts": int(len(y)), "mean_drop": {n: round(float(d.mean()), 4) for n, d in drop.items()},
           "pairs": {}}
    for a, b in itertools.combinations(names, 2):
        obs = drop[a].mean() - drop[b].mean()
        diffs = np.array([drop[a][i].mean() - drop[b][i].mean()
                          for i in (rng.integers(0, len(y), len(y)) for _ in range(args.n))])
        p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        out["pairs"][f"{a} - {b}"] = {
            "drop_difference": round(float(obs), 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
            "p_value": round(float(min(1.0, max(p, 1 / args.n))), 4)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
