"""Build the paraphrase test set (RQ3) with a local LLM on Apple silicon (MLX).

Takes machine-generated texts from the in-distribution TEST split of one seed
(exactly the split the models were evaluated on, so no model has trained on
them), asks an instruction-tuned LLM to paraphrase each one, and saves a
unified table whose labels are still the ORIGINAL generators. A robust
attribution model should still name the original generator.

Progress is written line by line, so the script can be stopped and restarted.

Usage (on the Mac, inside the project's .venv):
    pip install mlx-lm
    python scripts/make_paraphrases.py --config configs/encoder_roberta.yaml --seed 13 --per-class 200
    python scripts/make_paraphrases.py ... --limit 5      # quick check first
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.data import clean, load_table, split_by_document, split_by_domain  # noqa: E402

DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
PROMPT = (
    "Paraphrase the text below. Keep its meaning, its approximate length and its "
    "paragraph breaks, but change the wording and sentence structure. "
    "Reply with the paraphrased text only, with no introduction or comments.\n\n"
    "Text:\n{text}"
)
PREAMBLE = re.compile(
    r"^\s*(here('s| is)|sure|certainly|paraphrased( text)?|rewritten( text)?)\b[^\n]*:\s*\n+",
    re.IGNORECASE,
)


def select_texts(cfg: dict, seed: int, per_class: int) -> pd.DataFrame:
    """Same cleaning and split as the experiments; sample machine texts per generator."""
    df = clean(load_table(cfg["data"]), cfg.get("min_words", 50), cfg.get("min_per_class", 0),
               cfg.get("max_words"), cfg.get("labels"))
    seen, _ = split_by_domain(df, cfg["train_domains"])
    _, _, test = split_by_document(seen, cfg["test_size"], cfg["val_size"], seed)
    machine = test[test["label"] != "human"]
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in machine.groupby("label")]
    return pd.concat(parts).reset_index(drop=True)


def tidy(output: str) -> str:
    """Remove a chatty preamble ('Here is the paraphrased text:') and stray quotes."""
    out = PREAMBLE.sub("", output.strip())
    if len(out) > 2 and out[0] == out[-1] == '"':
        out = out[1:-1]
    return out.strip()


def quality(original: str, paraphrase: str) -> dict:
    o, p = original.split(), paraphrase.split()
    return {
        "len_ratio": round(len(p) / max(1, len(o)), 3),
        # word-sequence overlap: 1.0 = copied, low = heavily reworded
        "word_overlap": round(SequenceMatcher(None, o, p, autojunk=False).ratio(), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/encoder_roberta.yaml")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="MLX model on Hugging Face")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--out", default="data/processed/paraphrased_seed13.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="only do this many (for a quick check)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    todo = select_texts(cfg, args.seed, args.per_class)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.open() if line.strip()}
    todo["key"] = todo["doc_id"] + "|" + todo["label"]
    todo = todo[~todo["key"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(done)} already done, {len(todo)} to paraphrase with {args.model}")
    if todo.empty:
        return

    from mlx_lm import generate, load  # imported late so the rest works without MLX
    model, tokenizer = load(args.model)

    start = time.perf_counter()
    with out.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(todo.itertuples(), 1):
            messages = [{"role": "user", "content": PROMPT.format(text=row.text)}]
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                   tokenize=False)
            para = tidy(generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens))
            rec = {"key": row.key, "text": para, "label": row.label, "domain": row.domain,
                   "doc_id": row.doc_id, "source": f"paraphrase:{args.model}",
                   "original": row.text, **quality(row.text, para)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(todo):
                rate = (time.perf_counter() - start) / i
                print(f"  {i}/{len(todo)}  ~{rate:.1f}s per text, "
                      f"~{rate * (len(todo) - i) / 60:.0f} min left", flush=True)

    df = pd.read_json(out, lines=True)
    print(f"\nSaved {len(df)} paraphrases to {out}")
    print(df.groupby("label")[["len_ratio", "word_overlap"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
