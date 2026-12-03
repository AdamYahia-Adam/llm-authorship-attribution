# Which Model Wrote This?

**Robustness of LLM authorship attribution to unseen models, domains and paraphrasing.**

This repository contains the code for a study comparing three families of methods for identifying which large language model (LLM) wrote a text — stylometric baselines, fine-tuned encoders and a LoRA-fine-tuned LLM — under four settings: in-distribution, unseen domains, unseen newer models, and paraphrased text.

> Status: work in progress. Results will be added as experiments complete.

## Results

| Method | In-distribution macro-F1 | Unseen domain | Unseen model | Paraphrased | Train time |
| --- | --- | --- | --- | --- | --- |
| Surface features only (sanity check) | 0.754 ± 0.002 | 0.519 ± 0.001 | – | – | 5 s |
| TF-IDF + logistic regression | – | – | – | – | – |
| TF-IDF + XGBoost | – | – | – | – | – |
| RoBERTa-base | – | – | – | – | – |
| DeBERTa-v3-base | – | – | – | – | – |
| Mistral-7B (QLoRA) | – | – | – | – | – |

Means ± std over 3 seeds on English M4: 5 generators + human, trained on Wikipedia, WikiHow and Reddit; unseen domains are arXiv and PeerRead. All experiments run on one Apple M1 MacBook Pro (32 GB).

## Run on a free GPU (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdamYahia-Adam/llm-authorship-attribution/blob/main/notebooks/colab_encoders.ipynb)

The notebook fine-tunes RoBERTa and DeBERTa-v3 on a T4 GPU with mixed precision and saves every seed to Google Drive.

**Kaggle alternative:** `notebooks/kaggle_encoders.ipynb` (File → Import Notebook on Kaggle). It runs in the background with *Save & Run All*, within Kaggle's weekly GPU quota.

## Quick start

```bash
git clone https://github.com/AdamYahia-Adam/llm-authorship-attribution.git
cd llm-authorship-attribution
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Put the English M4 .jsonl files in data/raw/m4/ (see data/README.md)
python scripts/prepare_m4.py

# 2. Baselines
python scripts/run_baseline.py --config configs/baseline_surface.yaml   # ~1 min
python scripts/run_baseline.py --config configs/baseline_tfidf.yaml     # ~30 min

# 3. Fine-tuned encoders (quick timing run first, then the full run)
python scripts/train_encoder.py --config configs/encoder_roberta.yaml --max-train 2000 --seeds 13
python scripts/train_encoder.py --config configs/encoder_roberta.yaml
python scripts/train_encoder.py --config configs/encoder_deberta.yaml

# 4. Combine all results into one table
python scripts/summarise.py

# 5. Run the tests
pytest
```

Results are written to `results/<model>/`: metrics (`results.json`), per-text predictions for significance tests, per-class reports and confusion matrices.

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
