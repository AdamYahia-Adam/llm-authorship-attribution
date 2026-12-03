"""Quality-filter the paraphrase test set before using it (paper Section 3.4).

Keeps a paraphrase only if it
  * means the same thing: embedding cosine similarity to the original >= --min-sim
    (sentence-transformers, all-MiniLM-L6-v2),
  * is a real rewrite, not a near-copy: word-sequence overlap <= --max-overlap,
  * has a similar length: 0.5 <= length ratio <= 1.5,
  * has not degenerated into repetition.

Writes the kept texts as a unified table plus a short report, and a random sample
of 50 kept pairs for a manual check.

Usage:
    pip install sentence-transformers
    python scripts/check_paraphrases.py --input data/processed/paraphrased_seed13.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def repetition(text: str) -> float:
    """Share of repeated words: 0 = all different, near 1 = one phrase looping."""
    words = text.lower().split()
    return 1 - len(set(words)) / max(1, len(words))


def similarity(a: list[str], b: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    ea = model.encode(a, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    eb = model.encode(b, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return (ea * eb).sum(1)


def apply_filters(df: pd.DataFrame, min_sim: float, max_overlap: float) -> pd.DataFrame:
    df = df.copy()
    df["repetition"] = df["text"].map(repetition)
    df["fail_meaning"] = df["similarity"] < min_sim
    df["fail_copy"] = df["word_overlap"] > max_overlap
    df["fail_length"] = ~df["len_ratio"].between(0.5, 1.5)
    df["fail_repetition"] = df["repetition"] > 0.7
    df["keep"] = ~(df.fail_meaning | df.fail_copy | df.fail_length | df.fail_repetition)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/paraphrased_seed13.jsonl")
    ap.add_argument("--min-sim", type=float, default=0.75)
    ap.add_argument("--max-overlap", type=float, default=0.8)
    ap.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    src = Path(args.input)
    df = pd.read_json(src, lines=True)
    df["similarity"] = similarity(df["original"].tolist(), df["text"].tolist(), args.embedder).round(4)
    df = apply_filters(df, args.min_sim, args.max_overlap)

    kept = df[df["keep"]]
    out = src.with_name(src.stem + "_filtered.parquet")
    kept[["text", "label", "domain", "doc_id", "source", "similarity", "word_overlap",
          "len_ratio"]].to_parquet(out, index=False)
    sample = kept.sample(min(50, len(kept)), random_state=0)[["label", "similarity", "original", "text"]]
    sample.to_csv(src.with_name(src.stem + "_manual_check.csv"), index=False)

    report = {
        "total": int(len(df)), "kept": int(len(kept)),
        "removed_by": {k: int(df[f"fail_{k}"].sum()) for k in
                       ("meaning", "copy", "length", "repetition")},
        "kept_per_label": kept["label"].value_counts().to_dict(),
        "median_kept": kept[["similarity", "word_overlap", "len_ratio"]].median().round(3).to_dict(),
        "settings": {"min_similarity": args.min_sim, "max_word_overlap": args.max_overlap,
                     "length_ratio": [0.5, 1.5], "max_repetition": 0.7,
                     "embedder": args.embedder},
    }
    src.with_name(src.stem + "_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nKept texts: {out}\nManual-check sample: {src.stem}_manual_check.csv")


if __name__ == "__main__":
    main()
