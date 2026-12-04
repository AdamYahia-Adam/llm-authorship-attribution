"""Evaluate saved models on new test sets (unseen generators, paraphrased texts).

Each test set is a unified table (text, label, domain, doc_id, source).
For every model and test set this writes per-text predictions and a metrics JSON.

  * Labels the model knows (e.g. paraphrased texts from training generators):
    closed-set macro-F1, accuracy, human-vs-machine AUROC.
  * Labels the model has never seen (new generators): how often the text is
    called human or machine, which known class absorbs it, and how well low
    confidence flags it as unknown (AUROC against a reference set of known
    generators, passed with --known).

Usage:
    python scripts/evaluate_saved.py \
        --models results/roberta_base/seed13/model_seed13 \
        --test data/processed/new_models.parquet --name unseen_models \
        --known results/roberta_base/seed13/pred_in_distribution_seed13.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.data import clean, load_table  # noqa: E402
from llm_attrib.metrics import attribution_scores, human_vs_machine_auroc  # noqa: E402


def load_model(path: Path):
    meta = json.loads((path / "attrib_meta.json").read_text())
    if meta["kind"] == "sklearn":
        import joblib
        return joblib.load(path / "model.joblib"), meta["classes"]
    if meta["kind"] == "lora":
        from llm_attrib.llm_lora import LoraLLMModel
        return LoraLLMModel(meta["params"], seed=0, classes=meta["classes"],
                            adapter_path=str(path)), meta["classes"]
    from llm_attrib.encoder import EncoderModel
    params = dict(meta["params"], model_name=str(path))
    return EncoderModel(params, seed=0, classes=meta["classes"]), meta["classes"]


def evaluate(model, classes: list[str], df: pd.DataFrame, known_csv: str | None) -> tuple[dict, pd.DataFrame]:
    pred, proba = model.predict(df["text"])
    preds = pd.DataFrame({
        "doc_id": df["doc_id"].values, "true": df["label"].values, "pred": pred,
        "max_prob": proba.max(1).round(5),
        "p_human": proba[:, classes.index("human")].round(5) if "human" in classes else np.nan,
    })
    known_mask = df["label"].isin(classes).to_numpy()
    out: dict = {"n": int(len(df)), "n_known_labels": int(known_mask.sum())}

    if known_mask.any():  # e.g. paraphrased texts from training generators
        out["known_labels"] = attribution_scores(
            df["label"][known_mask], np.asarray(pred)[known_mask], classes=classes,
            exclude=[c for c in ["bloomz"] if c in classes])
        out["known_labels"]["auroc_human_vs_machine"] = human_vs_machine_auroc(
            df["label"][known_mask], proba[known_mask], classes)
        out["known_labels"]["per_label_accuracy"] = (
            preds[known_mask].assign(ok=lambda d: d.true == d.pred).groupby("true").ok.mean()
            .round(4).to_dict())

    unknown = preds[~known_mask]
    if len(unknown):  # new generators
        out["unseen_generators"] = {}
        for gen, g in unknown.groupby("true"):
            out["unseen_generators"][gen] = {
                "n": int(len(g)),
                "called_human": round(float((g.pred == "human").mean()), 4),
                "called_machine": round(float((g.pred != "human").mean()), 4),
                "assigned_to": g.pred.value_counts(normalize=True).round(4).to_dict(),
                "mean_max_prob": round(float(g.max_prob.mean()), 4),
            }
        if known_csv:  # can low confidence flag an unknown generator?
            ref = pd.read_csv(known_csv)
            ref = ref[ref["true"] != "human"]  # compare machine texts with machine texts
            y = np.r_[np.zeros(len(ref)), np.ones(len(unknown))]
            score = np.r_[1 - ref["max_prob"].to_numpy(), 1 - unknown["max_prob"].to_numpy()]
            out["unknown_detection_auroc"] = round(float(roc_auc_score(y, score)), 4)
    return out, preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="saved model folders")
    ap.add_argument("--test", required=True, help="unified test table")
    ap.add_argument("--name", required=True, help="name for this test set, e.g. unseen_models")
    ap.add_argument("--known", default=None,
                    help="prediction CSV on known generators (with max_prob), for unknown detection")
    ap.add_argument("--min-words", type=int, default=50)
    ap.add_argument("--max-words", type=int, default=300)
    args = ap.parse_args()

    df = clean(load_table(args.test), min_words=args.min_words, max_words=args.max_words)
    print(f"{len(df):,} test texts after cleaning:\n{df['label'].value_counts().to_string()}")
    for m in args.models:
        path = Path(m)
        model, classes = load_model(path)
        metrics, preds = evaluate(model, classes, df, args.known)
        out_dir = path.parent / f"eval_{args.name}"
        out_dir.mkdir(exist_ok=True)
        preds.to_csv(out_dir / f"pred_{path.name}.csv", index=False)
        (out_dir / f"metrics_{path.name}.json").write_text(json.dumps(metrics, indent=2))
        print(f"\n== {path}\n{json.dumps(metrics, indent=2)}")


if __name__ == "__main__":
    main()
