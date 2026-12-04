"""Paired paraphrase comparison: each paraphrased text against its own original.

Usage:
    python scripts/paired_paraphrase.py \
        --original results/<model>/seed13/pred_in_distribution_seed13.csv \
        --paraphrase results/<model>/seed13/eval_paraphrase_seed13/pred_model_seed13.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd


def paired(original: pd.DataFrame, paraphrase: pd.DataFrame) -> dict:
    # (doc_id, label) is the pairing key; drop the few keys that are not unique
    o = original.drop_duplicates(["doc_id", "true"], keep=False)
    j = paraphrase.merge(o, on=["doc_id", "true"], suffixes=("_para", "_orig"))
    out = {
        "n_pairs": int(len(j)),
        "accuracy_original": round(float((j.pred_orig == j.true).mean()), 4),
        "accuracy_paraphrase": round(float((j.pred_para == j.true).mean()), 4),
        "mean_confidence_original": round(float(j.max_prob_orig.mean()), 4),
        "mean_confidence_paraphrase": round(float(j.max_prob_para.mean()), 4),
        "called_human_paraphrase": round(float((j.pred_para == "human").mean()), 4),
        "per_generator": {
            g: {"original": round(float((d.pred_orig == g).mean()), 4),
                "paraphrase": round(float((d.pred_para == g).mean()), 4)}
            for g, d in j.groupby("true")
        },
        "paraphrases_assigned_to": j.pred_para.value_counts(normalize=True).round(4).to_dict(),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--paraphrase", required=True)
    args = ap.parse_args()
    print(json.dumps(paired(pd.read_csv(args.original), pd.read_csv(args.paraphrase)), indent=2))


if __name__ == "__main__":
    main()
