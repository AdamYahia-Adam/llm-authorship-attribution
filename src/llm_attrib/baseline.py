"""Family 1: stylometric baselines (TF-IDF word + character n-grams)."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def tfidf_features(cfg: dict) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=tuple(cfg.get("word_ngrams", (1, 2))),
                    max_features=cfg.get("max_features", 200_000),
                    sublinear_tf=True,
                    min_df=cfg.get("min_df", 2),
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=tuple(cfg.get("char_ngrams", (2, 5))),
                    max_features=cfg.get("max_features", 200_000),
                    sublinear_tf=True,
                    min_df=cfg.get("min_df", 2),
                ),
            ),
        ]
    )


def build_model(name: str, cfg: dict, seed: int) -> Pipeline:
    """Return an untrained pipeline: 'tfidf_lr' or 'tfidf_xgb'."""
    if name == "tfidf_lr":
        clf = LogisticRegression(
            C=cfg.get("C", 4.0),
            max_iter=cfg.get("max_iter", 2000),
            class_weight="balanced",
            random_state=seed,
        )
    elif name == "tfidf_xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError as e:  # optional dependency
            raise ImportError("pip install xgboost to use tfidf_xgb") from e
        clf = XGBClassifier(
            n_estimators=cfg.get("n_estimators", 400),
            max_depth=cfg.get("max_depth", 6),
            learning_rate=cfg.get("learning_rate", 0.1),
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown baseline: {name}")
    return Pipeline([("features", tfidf_features(cfg)), ("clf", clf)])
