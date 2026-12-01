"""Loading, cleaning and splitting attribution data.

Every source benchmark is first converted (see scripts/prepare_*.py) into one
unified table with these columns:

    text     the passage
    label    canonical generator name, or "human"
    domain   text domain (e.g. wikipedia, reddit)
    doc_id   id of the source document/prompt; all texts sharing a doc_id
             stay on the same side of every split (prevents leakage)
    source   benchmark the row came from (m4, mage, raid, new)
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REQUIRED_COLUMNS = ["text", "label", "domain", "doc_id", "source"]


def normalise_text(text: str) -> str:
    """Unicode NFKC normalisation and whitespace cleaning. Keeps line breaks,
    since formatting is part of a model's style."""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_hash(text: str) -> str:
    """Hash of lower-cased, whitespace-collapsed text, for near-duplicate removal."""
    key = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a unified table from .csv, .jsonl or .parquet and check its columns."""
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df


def truncate_words(text: str, max_words: int) -> str:
    """Keep the first max_words whitespace tokens (line breaks inside are kept)."""
    parts = re.split(r"(\s+)", text)
    return "".join(parts[: 2 * max_words - 1]) if len(parts) > 2 * max_words - 1 else text


def clean(
    df: pd.DataFrame,
    min_words: int = 50,
    min_per_class: int = 0,
    max_words: int | None = None,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Normalise text, drop short texts and duplicates, optionally truncate long
    texts and keep only the given labels, then drop rare classes."""
    df = df.copy()
    if labels:
        df = df[df["label"].isin(labels)]
    df["text"] = df["text"].map(normalise_text)
    df = df[df["text"].str.split().str.len() >= min_words]
    if max_words:
        df["text"] = df["text"].map(lambda t: truncate_words(t, max_words))
    df["_hash"] = df["text"].map(text_hash)
    df = df.drop_duplicates("_hash").drop(columns="_hash")
    if min_per_class > 0:
        counts = df["label"].value_counts()
        df = df[df["label"].isin(counts[counts >= min_per_class].index)]
    return df.reset_index(drop=True)


def split_by_document(
    df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train/val/test split grouped by doc_id, so no document crosses a split."""
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, groups=df["doc_id"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]

    inner = GroupShuffleSplit(
        n_splits=1, test_size=val_size / (1 - test_size), random_state=seed
    )
    train_idx, val_idx = next(inner.split(trainval, groups=trainval["doc_id"]))
    return (
        trainval.iloc[train_idx].reset_index(drop=True),
        trainval.iloc[val_idx].reset_index(drop=True),
        test.reset_index(drop=True),
    )


def split_by_domain(
    df: pd.DataFrame, train_domains: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seen-domain rows vs unseen-domain rows, for the domain-shift setting."""
    seen = df[df["domain"].isin(train_domains)].reset_index(drop=True)
    unseen = df[~df["domain"].isin(train_domains)].reset_index(drop=True)
    return seen, unseen


def check_no_leakage(*splits: pd.DataFrame) -> None:
    """Raise if any doc_id or identical text appears in more than one split."""
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            shared_docs = set(a["doc_id"]) & set(b["doc_id"])
            if shared_docs:
                raise AssertionError(f"{len(shared_docs)} doc_ids shared across splits")
            shared_text = set(a["text"].map(text_hash)) & set(b["text"].map(text_hash))
            if shared_text:
                raise AssertionError(f"{len(shared_text)} texts shared across splits")


def cap_per_class(df: pd.DataFrame, total: int, seed: int) -> pd.DataFrame:
    """Balanced subsample: at most total // n_classes rows per label.
    (Avoids groupby.apply, which drops the group column in pandas >= 2.2.)"""
    per = max(1, total // df["label"].nunique())
    parts = [g.sample(min(len(g), per), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).reset_index(drop=True)
