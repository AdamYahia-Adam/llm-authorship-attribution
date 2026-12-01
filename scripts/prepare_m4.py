"""Convert the English M4 files into the unified table (data/processed/m4.parquet).

Download M4 from its official repository (https://github.com/mbzuai-nlp/M4) and
put the English .jsonl files in data/raw/m4/. Files are expected to be named
<domain>_<model>.jsonl (e.g. wikipedia_chatgpt.jsonl).

Field names differ between M4 files (checked against the official repo,
1 Dec 2026): most use human_text/machine_text, the BLOOMZ files keep the
human text in `text` or `abstract`, and the PeerRead files store lists of
reviews (BLOOMZ: human_reviews/bloom_reviews). All are handled below.

Usage:
    python scripts/prepare_m4.py --raw data/raw/m4 --out data/processed/m4.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ENGLISH_DOMAINS = {"arxiv", "peerread", "reddit", "wikihow", "wikipedia"}
HUMAN_FIELDS = ["human_text", "text", "abstract", "human_reviews"]
MACHINE_FIELDS = ["machine_text", "bloom_reviews"]

# Raw model names in M4 file names -> canonical labels.
LABEL_MAP = {
    "chatgpt": "gpt-3.5-turbo",
    "davinci": "text-davinci-003",
    "cohere": "cohere",
    "dolly": "dolly-v2",
    "dolly2": "dolly-v2",
    "bloomz": "bloomz",
    "flant5": "flan-t5",
    "llama": "llama",
}


def get_texts(rec: dict, fields: list[str]) -> list[str]:
    """Return the first non-empty field as a list of strings (lists are expanded)."""
    for f in fields:
        value = rec.get(f)
        if not value:
            continue
        values = value if isinstance(value, list) else [value]
        return [str(v) for v in values if v and str(v).strip()]
    return []


INSTRUCTION_START = re.compile(r"\s*(Write|Generate|Please write)\b", re.IGNORECASE)
ANSWER_MARKERS = ("Article content:\n", "Abstract:\n", "Answer:\n")


def template_regex(prompt: str) -> re.Pattern | None:
    """Turn a stored prompt template such as 'Title: "{title}".' into a regex."""
    if "{" not in prompt:
        return None
    pattern = re.sub(r"\\\{[^}]*\\\}", "(?:.*?)", re.escape(prompt.strip()))
    return re.compile(pattern, re.DOTALL)


def strip_prompt(machine: str, prompt: str | None) -> tuple[str, bool]:
    """Remove a copy of the prompt from the start of a generated text.

    Some M4 generators (BLOOMZ in arxiv/reddit/wikihow/wikipedia, LLaMA in
    peerread) echo the instruction before their answer. Left in, it lets a
    classifier identify the generator from the prompt template rather than
    from its writing, so it must be removed.
    Returns (cleaned_text, was_stripped).
    """
    text = machine.lstrip()
    if prompt and len(prompt.strip()) > 20:
        if text.startswith(prompt.strip()):
            return text[len(prompt.strip()):].lstrip(), True
        regex = template_regex(prompt)
        match = regex.match(text) if regex else None
        if match:
            return text[match.end():].lstrip(), True
    if INSTRUCTION_START.match(text):
        for marker in ANSWER_MARKERS:
            idx = text.find(marker)
            if idx != -1:
                return text[idx + len(marker):].lstrip(), True
        # No marker: drop leading instruction lines (e.g. LLaMA peer reviews).
        lines = text.split("\n")
        while lines and INSTRUCTION_START.match(lines[0]):
            lines.pop(0)
        return "\n".join(lines).lstrip(), True
    return machine, False


def doc_key(text: str) -> str:
    """Key a document by its normalised human text, so the same source document
    gets the same doc_id in every model's file (prompts differ between models)."""
    norm = re.sub(r"\s+", " ", text.lower()).strip()[:500]
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def convert(raw_dir: Path) -> pd.DataFrame:
    rows = []
    stripped: dict[str, int] = {}
    for path in sorted(raw_dir.glob("*.jsonl")):
        domain, _, model = path.stem.partition("_")
        if domain.lower() not in ENGLISH_DOMAINS:
            continue
        label = LABEL_MAP.get(model.lower(), model.lower())
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                humans = get_texts(rec, HUMAN_FIELDS)
                prompts = get_texts(rec, ["prompt", "prompts"])
                machines = []
                for i, m in enumerate(get_texts(rec, MACHINE_FIELDS)):
                    p = prompts[i] if i < len(prompts) else (prompts[0] if prompts else None)
                    m, was = strip_prompt(m, p)
                    stripped[path.name] = stripped.get(path.name, 0) + was
                    if m.strip():
                        machines.append(m)
                if not humans and not machines:
                    continue
                # One document per record (e.g. one paper with several reviews).
                did = f"m4-{domain}-{doc_key(humans[0] if humans else machines[0])}"
                for h in humans:
                    rows.append({"text": h, "label": "human", "domain": domain,
                                 "doc_id": did, "source": "m4"})
                for m in machines:
                    rows.append({"text": m, "label": label, "domain": domain,
                                 "doc_id": did, "source": "m4"})
    for name, n in stripped.items():
        if n:
            print(f"Removed echoed prompt from {n:,} texts in {name}")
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
        # Stream line by line: pandas.to_json builds the whole file in memory.
        with open(args.out, "w", encoding="utf-8") as fh:
            for rec in df.to_dict("records"):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        df.to_parquet(args.out, index=False)  # needs pyarrow
    print(f"Wrote {len(df):,} rows to {args.out}")
    print(df.groupby(["domain", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
