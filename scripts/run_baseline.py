"""Train and evaluate a stylometric baseline (in-distribution + unseen domain).

Usage:
    python scripts/run_baseline.py --config configs/baseline_tfidf.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.baseline import build_model  # noqa: E402
from llm_attrib.data import (  # noqa: E402
    check_no_leakage, clean, load_table, split_by_document, split_by_domain,
)
from llm_attrib.metrics import attribution_scores, human_vs_machine_auroc  # noqa: E402


def evaluate(model, df: pd.DataFrame, classes: list[str]) -> dict:
    df = df[df["label"].isin(classes)]  # closed set: only known labels
    if df.empty:
        return {}
    start = time.perf_counter()
    pred = model.predict(df["text"])
    proba = model.predict_proba(df["text"])
    secs = time.perf_counter() - start
    pred = np.asarray(classes)[pred] if np.issubdtype(np.asarray(pred).dtype, np.integer) else pred
    out = attribution_scores(df["label"], pred)
    out["auroc_human_vs_machine"] = human_vs_machine_auroc(df["label"], proba, classes)
    out["n"] = int(len(df))
    out["texts_per_second"] = round(len(df) / secs, 1)
    out["_pred"] = list(pred)
    out["_true"] = list(df["label"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    df = clean(load_table(cfg["data"]), cfg.get("min_words", 50), cfg.get("min_per_class", 0),
               cfg.get("max_words"), cfg.get("labels"))
    print(f"{len(df):,} texts after cleaning")
    print(df.groupby(["domain", "label"]).size().unstack(fill_value=0).T.to_string())
    seen, unseen_domain = split_by_domain(df, cfg["train_domains"])
    out_dir = Path(cfg.get("out_dir", "results")) / cfg["model"]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = []
    for seed in cfg["seeds"]:
        train, val, test = split_by_document(seen, cfg["test_size"], cfg["val_size"], seed)
        check_no_leakage(train, val, test)
        classes = sorted(train["label"].unique())

        model = build_model(cfg["model"], cfg.get("params", {}), seed)
        y_train = train["label"]
        if cfg["model"] == "tfidf_xgb":  # XGBoost needs integer labels
            y_train = y_train.map({c: i for i, c in enumerate(classes)})
        start = time.perf_counter()
        model.fit(train["text"], y_train)
        train_secs = time.perf_counter() - start

        results = {
            "seed": seed,
            "train_seconds": round(train_secs, 1),
            "n_train": len(train),
            "classes": classes,
            "validation": evaluate(model, val, classes),
            "in_distribution": evaluate(model, test, classes),
            "unseen_domain": evaluate(model, unseen_domain, classes),
        }

        # Per-class report and confusion matrix for the in-distribution test set.
        ind = results["in_distribution"]
        report = classification_report(ind["_true"], ind["_pred"], zero_division=0)
        (out_dir / f"report_seed{seed}.txt").write_text(report)
        cm = confusion_matrix(ind["_true"], ind["_pred"], labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / f"confusion_seed{seed}.csv")

        for split in ("validation", "in_distribution", "unseen_domain"):
            results[split].pop("_pred", None)
            results[split].pop("_true", None)
        all_runs.append(results)
        print(f"seed {seed}: in-dist macro-F1 {results['in_distribution']['macro_f1']:.3f} | "
              f"unseen-domain macro-F1 {results['unseen_domain'].get('macro_f1', float('nan')):.3f}")

    summary = {}
    for split in ("in_distribution", "unseen_domain"):
        scores = [r[split]["macro_f1"] for r in all_runs if r[split]]
        if scores:
            summary[split] = {"macro_f1_mean": float(np.mean(scores)),
                              "macro_f1_std": float(np.std(scores))}
    if "unseen_domain" in summary:
        summary["drop_unseen_domain"] = (summary["in_distribution"]["macro_f1_mean"]
                                         - summary["unseen_domain"]["macro_f1_mean"])

    (out_dir / "results.json").write_text(json.dumps({"config": cfg, "runs": all_runs,
                                                      "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
