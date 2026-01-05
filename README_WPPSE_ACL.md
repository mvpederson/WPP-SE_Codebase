# WPP-SE (Privacy-Preserving Task-Specific Compression) — ACL Artifact Bundle

This bundle contains modular source code to reproduce Results for these RQs:

- **RQ1 (Utility–Sparsity):** accuracy vs structured sparsity curves for WPP-SE (± projection)
- **RQ2 (Attribute Leakage):** attribute inference probe accuracy on representations
- **RQ3 (Memorization):** canary exposure (NLL + rank exposure) on WikiText
- **RQ4 (Extraction):** prefix-based canary extraction success rate

## Files
- `core_wpp_se.py` — core gating + sensitive projection + train loops (CLS + LM)
- `privacy_audits.py` — attribute inference, memorization, extraction, MI proxy, PII counters
- `experiments_rq1_utility_sparsity.py`
- `experiments_rq2_attribute_inference.py`
- `experiments_rq3_wikitext_memorization.py`
- `experiments_rq4_prefix_extraction.py`
- `data_processing_wikitext.py` — exports WikiText to JSONL + optional canary injection

## Dependencies
- torch
- transformers
- datasets
- numpy

## WikiText datasource
Use Hugging Face Datasets:
- https://huggingface.co/datasets/Salesforce/wikitext

## Quick runs

### RQ1: Utility–Sparsity (classification)
```bash
python experiments_rq1_utility_sparsity.py \
  --model <HF_MODEL_SEQCLS> \
  --dataset stanfordnlp/sst2 --text_col sentence --label_col label --num_labels 2 \
  --sparsities 0.3 0.5 0.7 0.85 \
  --use_projection
