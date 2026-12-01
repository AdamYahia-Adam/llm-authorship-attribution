"""Evaluation metrics used in every experiment (paper Section 4.5)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def attribution_scores(y_true, y_pred, classes=None, exclude=None) -> dict:
    """Macro-F1 and accuracy. For each label in `exclude` (e.g. an easily
    separable class), also report macro-F1 over the remaining classes."""
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if classes and exclude:
        kept = [c for c in classes if c not in exclude]
        key = "macro_f1_without_" + "_".join(exclude)
        out[key] = float(f1_score(y_true, y_pred, labels=kept, average="macro", zero_division=0))
    return out


def human_vs_machine_auroc(y_true, proba: np.ndarray, classes: list[str]) -> float | None:
    """Collapse generators into 'machine'; score = 1 - P(human)."""
    if "human" not in classes:
        return None
    is_machine = np.array([y != "human" for y in y_true], dtype=int)
    if is_machine.min() == is_machine.max():
        return None
    score = 1.0 - proba[:, classes.index("human")]
    return float(roc_auc_score(is_machine, score))


def paired_bootstrap(y_true, pred_a, pred_b, n: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap on macro-F1: how often does A beat B on resampled test sets?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs[i] = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0) - f1_score(
            y_true[idx], pred_b[idx], average="macro", zero_division=0
        )
    return {
        "mean_diff": float(diffs.mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_value": float((diffs <= 0).mean()),  # one-sided: A not better than B
    }
