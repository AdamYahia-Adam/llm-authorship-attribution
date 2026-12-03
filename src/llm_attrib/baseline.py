"""Family 1: stylometric baselines, plus a surface-feature sanity check."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer


def tfidf_features(cfg: dict) -> FeatureUnion:
    common = dict(max_features=cfg.get("max_features", 200_000), sublinear_tf=True,
                  min_df=cfg.get("min_df", 2))
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word",
                                 ngram_range=tuple(cfg.get("word_ngrams", (1, 2))), **common)),
        ("char", TfidfVectorizer(analyzer="char_wb",
                                 ngram_range=tuple(cfg.get("char_ngrams", (2, 5))), **common)),
    ])


SURFACE_FEATURES = ["words", "chars_per_word", "unique_word_ratio", "line_breaks",
                    "ends_with_ellipsis", "ends_with_punct", "commas", "digits", "curly_quotes"]


def surface_features(texts) -> np.ndarray:
    """Nine shallow statistics (length, punctuation, repetition). A model that
    does well with only these is exploiting format, not writing style."""
    t = pd.Series(list(texts), dtype=str)
    words = t.str.split().str.len().clip(lower=1)
    stripped = t.str.strip()
    return pd.DataFrame({
        "words": words,
        "chars_per_word": t.str.len() / words,
        "unique_word_ratio": t.map(lambda x: len(set(x.lower().split())) / max(1, len(x.split()))),
        "line_breaks": t.str.count("\n") / words,
        "ends_with_ellipsis": stripped.str.endswith("...").astype(int),
        "ends_with_punct": stripped.str[-1:].isin(list(".!?")).astype(int),
        "commas": t.str.count(",") / words,
        "digits": t.str.count(r"\d") / words,
        "curly_quotes": t.str.count("[“”’]") / words,
    })[SURFACE_FEATURES].to_numpy(dtype=float)


def build_pipeline(name: str, cfg: dict, seed: int) -> Pipeline:
    """'tfidf_lr', 'tfidf_xgb' or 'surface_gb'."""
    if name == "surface_gb":
        return Pipeline([
            ("features", FunctionTransformer(surface_features)),
            ("clf", HistGradientBoostingClassifier(random_state=seed)),
        ])
    if name == "tfidf_lr":
        clf = LogisticRegression(C=cfg.get("C", 4.0), max_iter=cfg.get("max_iter", 2000),
                                 class_weight="balanced", random_state=seed)
    elif name == "tfidf_xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError as e:  # optional dependency
            raise ImportError("pip install xgboost to use tfidf_xgb") from e
        clf = XGBClassifier(n_estimators=cfg.get("n_estimators", 400),
                            max_depth=cfg.get("max_depth", 6),
                            learning_rate=cfg.get("learning_rate", 0.1),
                            tree_method="hist", random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"Unknown baseline: {name}")
    return Pipeline([("features", tfidf_features(cfg)), ("clf", clf)])


class SklearnModel:
    """Adapter so scikit-learn pipelines fit the shared runner interface."""

    def __init__(self, name: str, cfg: dict, seed: int, classes: list[str]):
        self.pipe = build_pipeline(name, cfg, seed)
        self.classes = classes
        self.int_labels = name == "tfidf_xgb"  # XGBoost needs integer labels

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        y = train["label"]
        if self.int_labels:
            y = y.map({c: i for i, c in enumerate(self.classes)})
        self.pipe.fit(train["text"], y)

    def save(self, path) -> None:
        import json
        from pathlib import Path

        import joblib
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")
        (path / "attrib_meta.json").write_text(json.dumps(
            {"kind": "sklearn", "classes": self.classes}, indent=2))

    def predict(self, texts) -> tuple[list[str], np.ndarray]:
        proba = self.pipe.predict_proba(texts)
        if not self.int_labels:  # reorder columns to self.classes
            order = [list(self.pipe.classes_).index(c) for c in self.classes]
            proba = proba[:, order]
        return [self.classes[i] for i in proba.argmax(1)], proba
