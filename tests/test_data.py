import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.data import (  # noqa: E402
    check_no_leakage, clean, normalise_text, split_by_document, split_by_domain,
)


def make_df(n_docs: int = 50) -> pd.DataFrame:
    rows = []
    for d in range(n_docs):
        for label in ("human", "model_a", "model_b"):
            rows.append({
                "text": f"document {d} written by {label} " + "word " * 60,
                "label": label,
                "domain": "wiki" if d % 2 else "reddit",
                "doc_id": f"doc{d}",
                "source": "test",
            })
    return pd.DataFrame(rows)


def test_normalise_text_collapses_spaces_keeps_paragraphs():
    assert normalise_text("a   b\n\n\n\nc ") == "a b\n\nc"


def test_clean_drops_short_texts_and_duplicates():
    df = make_df(3)
    df = pd.concat([df, df.iloc[[0]]])  # exact duplicate
    df.loc[len(df)] = ["too short", "human", "wiki", "x", "test"]
    out = clean(df, min_words=50)
    assert len(out) == 9
    assert "too short" not in set(out["text"])


def test_split_by_document_has_no_leakage():
    train, val, test = split_by_document(make_df(), test_size=0.2, val_size=0.1, seed=1)
    check_no_leakage(train, val, test)
    assert len(train) + len(val) + len(test) == 150


def test_leakage_check_catches_shared_document():
    df = make_df(4)
    with pytest.raises(AssertionError):
        check_no_leakage(df.iloc[:3], df.iloc[2:])


def test_split_by_domain():
    seen, unseen = split_by_domain(make_df(10), ["wiki"])
    assert set(seen["domain"]) == {"wiki"}
    assert set(unseen["domain"]) == {"reddit"}


def test_truncate_and_label_filter():
    from llm_attrib.data import truncate_words
    assert truncate_words("a b\nc d e", 3) == "a b\nc"
    out = clean(make_df(3), min_words=50, max_words=10, labels=["human"])
    assert set(out["label"]) == {"human"}
    assert all(len(t.split()) <= 10 for t in out["text"])


def test_cap_per_class_keeps_label_column_and_balances():
    from llm_attrib.data import cap_per_class
    out = cap_per_class(make_df(50), total=30, seed=0)
    assert "label" in out.columns
    assert out["label"].value_counts().tolist() == [10, 10, 10]
