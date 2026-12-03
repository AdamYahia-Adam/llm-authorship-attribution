import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.baseline import SURFACE_FEATURES, SklearnModel, surface_features  # noqa: E402


def make(n=40):
    rows = []
    for i in range(n):
        rows.append({"text": f"short text number {i}...", "label": "short"})
        rows.append({"text": ("A much longer, wordier text, with commas, " * 5) + str(i) + ".",
                     "label": "long"})
    return pd.DataFrame(rows)


def test_surface_features_shape():
    X = surface_features(["one two three...", "Line one.\nLine two, with comma."])
    assert X.shape == (2, len(SURFACE_FEATURES))


def test_adapters_return_labels_and_aligned_proba():
    df = make()
    for name in ("surface_gb", "tfidf_lr"):
        m = SklearnModel(name, {"min_df": 1}, seed=0, classes=["long", "short"])
        m.fit(df, df)
        labels, proba = m.predict(df["text"])
        assert proba.shape == (len(df), 2)
        assert (pd.Series(labels) == df["label"]).mean() > 0.9
        # column order must follow `classes`
        assert proba[df["label"].eq("long").to_numpy(), 0].mean() > 0.5


def test_save_and_reload_round_trip(tmp_path):
    import json

    import joblib
    df = make()
    m = SklearnModel("surface_gb", {}, seed=0, classes=["long", "short"])
    m.fit(df, df)
    m.save(tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "attrib_meta.json").read_text())
    assert meta == {"kind": "sklearn", "classes": ["long", "short"]}
    again = joblib.load(tmp_path / "m" / "model.joblib")
    assert again.predict(df["text"])[0] == m.predict(df["text"])[0]
