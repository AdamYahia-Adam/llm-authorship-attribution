"""Convert the English M4 files into the unified table (data/processed/m4.parquet).

Download M4 from its official repository (https://github.com/mbzuai-nlp/M4) and
put the English .jsonl files in data/raw/m4/. Files are expected to be named
<domain>_<model>.jsonl (e.g. wikipedia_chatgpt.jsonl).

IMPORTANT: check the field names in your downloaded files and edit
HUMAN_FIELDS / MACHINE_FIELDS / PROMPT_FIELDS below if they differ.

Usage:
    python scripts/prepare_m4.py --raw data/raw/m4 --out data/processed/m4.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

HUMAN_FIELDS = ["human_text", "human"]
MACHINE_FIELDS = ["machine_text", "machine"]
PROMPT_FIELDS = ["prompt", "title", "question"]

# Map raw model names to canonical labels. Extend after inspecting your files.
LABEL_MAP = {
    "chatgpt": "gpt-3.5-turbo",
    "davinci": "text-davinci-003",
    "cohere": "cohere",
    "dolly": "dolly-v2",
    "bloomz": "bloomz",
    "flant5": "flan-t5",
}


def first_present(row: dict, fields: list[str]):
    for f in fields:
        value = row.get(f)
        if isinstance(value, list):
            value = value[0] if value else None
        if value:
            return str(value)
    return None


def doc_key(*parts: str | None) -> str:
    joined = "||".join(p for p in parts if p)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def convert(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        domain, _, model = path.stem.partition("_")
        label = LABEL_MAP.get(model.lower(), model.lower())
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                human = first_present(rec, HUMAN_FIELDS)
                machine = first_present(rec, MACHINE_FIELDS)
                prompt = first_present(rec, PROMPT_FIELDS)
                # Same prompt/human text => same document, across all model files.
                did = f"m4-{domain}-{doc_key(prompt, human)}"
                if human:
                    rows.append({"text": human, "label": "human", "domain": domain,
                                 "doc_id": did, "source": "m4"})
                if machine:
                    rows.append({"text": machine, "label": label, "domain": domain,
                                 "doc_id": did, "source": "m4"})
    if not rows:
        raise SystemExit(f"No .jsonl files with usable fields found in {raw_dir}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/m4")
    ap.add_argument("--out", default="data/processed/m4.parquet")
    args = ap.parse_args()

    df = convert(Path(args.raw))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.out.endswith(".jsonl"):
        df.to_json(args.out, orient="records", lines=True, force_ascii=False)
    else:
        df.to_parquet(args.out, index=False)  # needs pyarrow
    print(f"Wrote {len(df):,} rows to {args.out}")
    print(df.groupby(["domain", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
