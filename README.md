# Which Model Wrote This?

**Robustness of LLM authorship attribution to unseen models, domains and paraphrasing.**

This repository contains the code for a study comparing three families of methods for identifying which large language model (LLM) wrote a text — stylometric baselines, fine-tuned encoders and a LoRA-fine-tuned LLM — under four settings: in-distribution, unseen domains, unseen newer models, and paraphrased text.

> Status: work in progress. Results will be added as experiments complete.

## Results

| Method | In-distribution macro-F1 | Unseen domain | Unseen model | Paraphrased | Train time |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | – | – | – | – | – |
| TF-IDF + XGBoost | – | – | – | – | – |
| RoBERTa-base | – | – | – | – | – |
| DeBERTa-v3-base | – | – | – | – | – |
| Mistral-7B (QLoRA) | – | – | – | – | – |

Means over 3 seeds. All experiments run on one Apple M1 MacBook Pro (32 GB).

## Quick start

```bash
git clone https://github.com/AdamYahia-Adam/llm-authorship-attribution.git
cd llm-authorship-attribution
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Put the English M4 .jsonl files in data/raw/m4/ (see data/README.md)
python scripts/prepare_m4.py

# 2. Train and evaluate the stylometric baseline
python scripts/run_baseline.py --config configs/baseline_tfidf.yaml

# 3. Run the tests
pytest
```

Results are written to `results/<model>/` (metrics as JSON, per-class reports and confusion matrices).

## Repository structure

```
configs/     experiment settings (one YAML per experiment)
data/        raw and processed data (not committed; see data/README.md)
scripts/     data preparation and experiment entry points
src/         reusable code: data loading/splitting, models, metrics
tests/       unit tests (pytest)
results/     outputs (not committed except final tables)
```

## Data

Built on three public benchmarks — [M4](https://arxiv.org/abs/2305.14902), [MAGE](https://github.com/yafuly/MAGE) and [RAID](https://aclanthology.org/2024.acl-long.674/) — plus a new test set from recent open LLMs. Splits are grouped by source document to prevent leakage. See `data/README.md`.

## Citation

A preprint will be linked here.

## Licence

Code: MIT (see `LICENSE`). Datasets remain under their original licences.
