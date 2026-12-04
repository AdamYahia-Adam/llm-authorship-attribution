"""Paired bootstrap significance tests between models on the same test texts.

Predictions are aligned on (doc_id, true label); the few non-unique keys are dropped.
For every pair of models, test texts are resampled with replacement (default 1,000 times)
and the difference in the chosen metric is recomputed. Reports the mean difference,
a 95% confidence interval and a two-sided p-value.

Usage:
    python scripts/significance.py --metric macro_f1 \
        TF-IDF=results/tfidf_lr/pred_in_distribution_seed13.csv \
        RoBERTa=results/roberta_base/seed13/pred_in_distribution_seed13.csv
    python scripts/significance.py --metric accuracy --drop original=... paraphrase=...
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def load_aligned(named_paths: dict[str, str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frames = {}
    for name, path in named_paths.items():
        df = pd.read_csv(path).drop_duplicates(["doc_id", "true"], keep=False)
        frames[name] = df.set_index(["doc_id", "true"])["pred"]
    keys = None
    for s in frames.values():
        keys = s.index if keys is None else keys.intersection(s.index)
    keys = keys.sort_values()
    y = np.asarray([k[1] for k in keys])
    return y, {n: s.loc[keys].to_numpy() for n, s in frames.items()}


def score(y, pred, metric: str) -> float:
    if metric == "accuracy":
        return float((y == pred).mean())
    return float(f1_score(y, pred, average="macro", zero_division=0))


def bootstrap(y, a, b, metric: str, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    observed = score(y, a, metric) - score(y, b, metric)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = score(y[idx], a[idx], metric) - score(y[idx], b[idx], metric)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": round(observed, 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                     round(float(np.percentile(diffs, 97.5)), 4)],
            "p_value": round(float(min(1.0, max(p, 1 / n))), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path/to/predictions.csv")
    ap.add_argument("--metric", choices=["macro_f1", "accuracy"], default="macro_f1")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    named = dict(m.split("=", 1) for m in args.models)
    y, preds = load_aligned(named)
    out = {"n_texts": int(len(y)), "metric": args.metric,
           "scores": {n: round(score(y, p, args.metric), 4) for n, p in preds.items()},
           "pairs": {}}
    for a, b in itertools.combinations(preds, 2):
        out["pairs"][f"{a} - {b}"] = bootstrap(y, preds[a], preds[b], args.metric, args.n, args.seed)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
