"""Shared experiment loop, so every model family is trained and evaluated
in exactly the same way (paper Sections 4.4-4.5).

A model is any object with:
    fit(train_df, val_df) -> None
    predict(texts) -> (labels: list[str], proba: np.ndarray[n, n_classes])
with probability columns in the order of `classes`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .data import check_no_leakage, clean, load_table, split_by_document, split_by_domain
from .metrics import attribution_scores, human_vs_machine_auroc


class Model(Protocol):
    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None: ...
    def predict(self, texts: pd.Series) -> tuple[list[str], np.ndarray]: ...


def evaluate(model: Model, df: pd.DataFrame, classes: list[str], exclude: list[str]) -> dict:
    df = df[df["label"].isin(classes)]  # closed set: only labels seen in training
    if df.empty:
        return {}
    start = time.perf_counter()
    pred, proba = model.predict(df["text"])
    secs = time.perf_counter() - start
    out = attribution_scores(df["label"], pred, classes=classes, exclude=exclude)
    out["auroc_human_vs_machine"] = human_vs_machine_auroc(df["label"], proba, classes)
    out["n"] = int(len(df))
    out["texts_per_second"] = round(len(df) / max(secs, 1e-9), 1)
    out["_pred"], out["_true"] = list(pred), list(df["label"])
    out["_doc_id"] = list(df["doc_id"])
    out["_max_prob"] = proba.max(1).round(5).tolist()
    out["_p_human"] = (proba[:, classes.index("human")].round(5).tolist()
                       if "human" in classes else [None] * len(df))
    return out


def run_experiment(cfg: dict, make_model: Callable[[dict, int, list[str]], Model], name: str) -> dict:
    df = clean(load_table(cfg["data"]), cfg.get("min_words", 50), cfg.get("min_per_class", 0),
               cfg.get("max_words"), cfg.get("labels"))
    print(f"{len(df):,} texts after cleaning")
    print(df.groupby(["domain", "label"]).size().unstack(fill_value=0).T.to_string())
    seen, unseen_domain = split_by_domain(df, cfg["train_domains"])
    exclude = cfg.get("report_without", [])

    out_dir = Path(cfg.get("out_dir", "results")) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in cfg["seeds"]:
        train, val, test = split_by_document(seen, cfg["test_size"], cfg["val_size"], seed)
        check_no_leakage(train, val, test)
        classes = sorted(train["label"].unique())

        model = make_model(cfg, seed, classes)
        start = time.perf_counter()
        model.fit(train, val)
        train_secs = time.perf_counter() - start
        if cfg.get("save_model") and hasattr(model, "save"):
            model.save(out_dir / f"model_seed{seed}")
            print(f"  saved model to {out_dir / f'model_seed{seed}'}", flush=True)

        res = {"seed": seed, "train_seconds": round(train_secs, 1), "n_train": getattr(model, "n_trained", len(train)),
               "classes": classes}
        if getattr(model, "history", None):
            res["epochs"] = model.history  # per-epoch validation scores
        wanted = cfg.get("eval_splits", ["validation", "in_distribution", "unseen_domain"])
        for split, part in (("validation", val), ("in_distribution", test),
                            ("unseen_domain", unseen_domain)):
            if split not in wanted:
                res[split] = {}
                continue
            res[split] = evaluate(model, part, classes, exclude)
            if res[split]:
                pd.DataFrame({"doc_id": res[split].pop("_doc_id"), "true": res[split].pop("_true"),
                              "pred": res[split].pop("_pred"),
                              "max_prob": res[split].pop("_max_prob"),
                              "p_human": res[split].pop("_p_human")}).to_csv(
                    out_dir / f"pred_{split}_seed{seed}.csv", index=False)

        runs.append(res)
        if not res["in_distribution"]:  # diagnostic run: validation only
            print(f"seed {seed}: validation macro-F1 {res['validation']['macro_f1']:.3f} | "
                  f"train {train_secs:.0f}s", flush=True)
            continue
        ind = pd.read_csv(out_dir / f"pred_in_distribution_seed{seed}.csv")
        (out_dir / f"report_seed{seed}.txt").write_text(
            classification_report(ind["true"], ind["pred"], zero_division=0))
        cm = confusion_matrix(ind["true"], ind["pred"], labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / f"confusion_seed{seed}.csv")

        msg = f"seed {seed}: in-dist macro-F1 {res['in_distribution']['macro_f1']:.3f}"
        if res["unseen_domain"]:
            msg += f" | unseen-domain {res['unseen_domain']['macro_f1']:.3f}"
        print(msg + f" | train {train_secs:.0f}s", flush=True)

    summary = {"train_seconds_mean": float(np.mean([r["train_seconds"] for r in runs]))}
    for split in ("validation", "in_distribution", "unseen_domain"):
        for metric in [k for k in runs[0][split] if k.startswith("macro_f1")]:
            vals = [r[split][metric] for r in runs if r[split]]
            summary[f"{split}/{metric}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    if "unseen_domain/macro_f1" in summary and "in_distribution/macro_f1" in summary:
        summary["drop_unseen_domain"] = (summary["in_distribution/macro_f1"]["mean"]
                                         - summary["unseen_domain/macro_f1"]["mean"])
    (out_dir / "results.json").write_text(json.dumps({"config": cfg, "runs": runs,
                                                      "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out_dir}")
    return summary
