# Data

Raw and processed M4 data are **not committed** to this repository. Download M4 from its official source and run `scripts/prepare_m4.py`.

| Dataset | Official source | Put files in |
| --- | --- | --- |
| M4 (English) | https://github.com/mbzuai-nlp/M4 | `data/raw/m4/` |

Check the M4 repository's licence before redistributing any text.

## What is committed

- `release/paraphrased_test_set.csv`: the 967 paraphrased test texts (see `release/README.md`).
- `release/splits.csv.gz`: document-level train/validation/test split definitions for seeds 13, 42 and 2027, plus the unseen-domain set.

## Unified format

`scripts/prepare_m4.py` writes one table (`data/processed/m4.parquet`) with columns:

| Column | Meaning |
| --- | --- |
| `text` | the passage (BLOOMZ prompt echoes removed) |
| `label` | canonical generator name, or `human` |
| `domain` | arxiv, peerread, reddit, wikihow or wikipedia |
| `doc_id` | source document id; all texts with the same id stay in the same split |
| `source` | `m4` |

Texts from Flan-T5 and LLaMA (not in the training label set) are written to `data/processed/m4_unseen_models.parquet` and used as unseen generators.
