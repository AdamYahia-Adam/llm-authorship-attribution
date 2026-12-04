import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.metrics import (  # noqa: E402
    attribution_scores, human_vs_machine_auroc, paired_bootstrap,
)


def test_perfect_predictions():
    y = ["human", "a", "b", "a"]
    assert attribution_scores(y, y) == {"macro_f1": 1.0, "accuracy": 1.0}


def test_auroc_human_vs_machine():
    classes = ["a", "human"]
    y = ["human", "a", "human", "a"]
    proba = np.array([[0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])
    assert human_vs_machine_auroc(y, proba, classes) == 1.0


def test_bootstrap_prefers_better_model():
    y = ["a", "b"] * 50
    good = y
    bad = ["a"] * 100
    result = paired_bootstrap(y, good, bad, n=200)
    assert result["mean_diff"] > 0
    assert result["p_value"] < 0.05


def test_macro_f1_without_excluded_class():
    y = ["a", "b", "easy", "easy"]
    pred = ["a", "a", "easy", "easy"]
    out = attribution_scores(y, pred, classes=["a", "b", "easy"], exclude=["easy"])
    assert out["macro_f1_without_easy"] < out["macro_f1"]


def test_significance_alignment_and_bootstrap(tmp_path):
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from significance import bootstrap, load_aligned
    a = pd.DataFrame({"doc_id": list("abcd"), "true": list("xyxy"), "pred": list("xyxy")})
    b = pd.DataFrame({"doc_id": list("dcba"), "true": list("yxyx"), "pred": list("xxxx")})
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    y, preds = load_aligned({"A": tmp_path / "a.csv", "B": tmp_path / "b.csv"})
    assert len(y) == 4
    res = bootstrap(y, preds["A"], preds["B"], "accuracy", n=200, seed=0)
    assert res["diff"] == 0.5
