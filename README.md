# Which Model Wrote This?

**Robustness of LLM authorship attribution to unseen models, domains and paraphrasing.**

This repository contains the code for a study comparing three families of methods for identifying which large language model (LLM) wrote a text — stylometric baselines, fine-tuned encoders and a LoRA-fine-tuned LLM — under four settings: in-distribution, unseen domains, unseen newer models, and paraphrased text.

> Status: experiments complete; paper in preparation. A preprint will be linked here.

## Results

English M4, six classes (human + GPT-3.5-turbo, text-davinci-003, Cohere, Dolly-v2, BLOOMZ). Trained on Wikipedia, WikiHow and Reddit; unseen domains are arXiv and PeerRead. Mean ± std over 3 seeds (13, 42, 2027); Mistral-7B 1 seed.

### 1. In-distribution and unseen domains (macro-F1)

![Figure 1: seen vs unseen domains](figures/fig1_domain_shift.png)

| Model | Training texts | Seen domains | Unseen domains | Unseen, without BLOOMZ | Human-vs-machine AUROC (unseen) |
| --- | --- | --- | --- | --- | --- |
| Surface features (9, sanity check) | 35,591 | 0.754 ± 0.002 | 0.519 ± 0.001 | 0.460 | – |
| TF-IDF + logistic regression | 35,591 | 0.880 ± 0.003 | 0.495 ± 0.005 | 0.458 | 0.802 |
| RoBERTa-base | 35,591 | 0.935 ± 0.008 | 0.633 ± 0.017 | 0.597 | 0.938 |
| DeBERTa-v3-base (+ line-break marker) | 35,591 | 0.945 ± 0.007 | 0.581 ± 0.031 | 0.565 | 0.920 |
| Mistral-7B-Instruct-v0.3 (QLoRA) | 6,000 | 0.970 | 0.630 | 0.582 | 0.950 |

### 2. Unseen generators (seed 13)

Flan-T5 on Reddit (n = 1,624) and LLaMA on PeerRead (n = 1,500), neither seen in training.

| Model | Training texts | Flan-T5 → Cohere | Mean confidence (Flan-T5) | LLaMA called machine | Unknown-detection AUROC |
| --- | --- | --- | --- | --- | --- |
| TF-IDF | 35,591 | 85% | 0.79 | 99.7% | 0.56 |
| RoBERTa | 35,591 | 97.5% | 0.995 | 99.2% | 0.50 |
| DeBERTa | 35,591 | 98.3% | 0.994 | 98.2% | 0.52 |
| RoBERTa | 6,000 | 96.1% | 0.968 | 95.5% | 0.52 |
| DeBERTa | 6,000 | 73.6% | 0.871 | 97.9% | 0.69 |
| Mistral-7B | 6,000 | 85.2% | 0.958 | 93.0% | 0.76 |

### 3. Paraphrasing (accuracy, 954 paired texts, seed 13)

Paraphrases by Qwen2.5-7B-Instruct; the label stays the original generator. Released in [`release/paraphrased_test_set.csv`](release/).

![Figure 2: paraphrase convergence](figures/fig2_paraphrase_convergence.png)

| Model | Training texts | Original | Paraphrased | Drop |
| --- | --- | --- | --- | --- |
| TF-IDF | 35,591 | 0.845 | 0.528 | −31.7 |
| RoBERTa | 35,591 | 0.925 | 0.569 | −35.5 |
| DeBERTa | 35,591 | 0.951 | 0.563 | −38.8 |
| RoBERTa | 6,000 | 0.849 | 0.519 | −33.0 |
| DeBERTa | 6,000 | 0.829 | 0.479 | −35.0 |
| Mistral-7B | 6,000 | 0.961 | 0.513 | −44.9 |

### 4. Cost (6,000 training texts, one NVIDIA T4)

![Figure 3: cost vs robustness](figures/fig3_cost_vs_robustness.png)

| Model | Training time | Seen macro-F1 | Unseen macro-F1 |
| --- | --- | --- | --- |
| RoBERTa-base | 8 min | 0.860 | 0.584 |
| DeBERTa-v3-base | 21 min | 0.860 | 0.501 |
| Mistral-7B (QLoRA) | 272 min | 0.970 | 0.630 |

### 5. Significance (paired bootstrap, seed 13)

- **Seen domains:** RoBERTa > TF-IDF by 6.2 points (p < 0.001); DeBERTa > RoBERTa by 1.1 (p < 0.001); Mistral-7B > both 6,000-text encoders by 11.0 (p < 0.001).
- **Every paraphrase drop is significant** (all p < 0.001), and stronger models lose more: DeBERTa loses 7.1 points more than TF-IDF (p < 0.001); Mistral-7B loses 11.8 more than RoBERTa-6k and 9.9 more than DeBERTa-6k (both p < 0.001).
- **After paraphrasing, no fine-tuned model is reliably better than TF-IDF** (RoBERTa +2.7, p = 0.17; DeBERTa +0.1, p = 0.92), and Mistral-7B's 11-point lead disappears (vs RoBERTa-6k p = 0.56).

Full outputs: [`results/significance/`](results/significance/). Scripts: `scripts/significance.py`, `scripts/drop_significance.py`.

### Hardware

TF-IDF and surface baselines: Apple M1 Pro CPU. Encoders and Mistral-7B: one NVIDIA T4 (16 GB) on Google Colab or Kaggle. Paraphrases: Qwen2.5-7B-Instruct (4-bit) with MLX-LM on the M1 Pro.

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
results/     outputs (only significance outputs are committed)
release/     paraphrased test set and split definitions
figures/     paper figures (PNG and PDF; scripts/make_figures.py)
notebooks/   Colab and Kaggle notebooks
```

## Data

Built on the English portion of [M4](https://aclanthology.org/2024.eacl-long.83/) (Wang et al., EACL 2024), plus a new quality-filtered paraphrased test set. Splits are grouped by source document to prevent leakage; the split definitions and the paraphrased test set are in [`release/`](release/). See `data/README.md`.

## Citation

A preprint will be linked here.

## Licence

Code: MIT (see `LICENSE`). Datasets remain under their original licences.
