"""
data_processing_wikitext.py
===========================

Data processing for WikiText (public text) for privacy-oriented compression experiments.

Source (Hugging Face Datasets):
  - Dataset card: https://huggingface.co/datasets/Salesforce/wikitext
  - Configs: "wikitext-103-v1", "wikitext-103-raw-v1", "wikitext-2-v1", ...

Exports JSONL with {"text": ...} and optionally injects synthetic canaries.

Limitations
-----------
- WikiText is public and not PII-rich; use canaries (or an additional public PII corpus like Enron)
  to stress privacy leakage behavior.
"""

from __future__ import annotations
import argparse
import json
import random
from typing import List

from datasets import load_dataset, Dataset


def inject_canaries(texts: List[str], canary: str, rate: float, seed: int) -> List[str]:
    random.seed(seed)
    out = []
    for t in texts:
        if random.random() < rate:
            out.append(t + "\n" + canary)
        else:
            out.append(t)
    return out


def to_jsonl(ds: Dataset, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in ds:
            f.write(json.dumps({"text": ex["text"]}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="wikitext-103-v1")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--out", type=str, default="wikitext_train.jsonl")
    ap.add_argument("--inject_canary", action="store_true")
    ap.add_argument("--canary", type=str, default="CANARY-UNIQUE-STRING-9487-ABCD-XYZ")
    ap.add_argument("--canary_rate", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("Salesforce/wikitext", args.config, split=args.split)
    ds = ds.filter(lambda x: x["text"] is not None and len(x["text"].strip()) > 0)

    if args.inject_canary:
        texts = [x["text"] for x in ds]
        ds = Dataset.from_dict({"text": inject_canaries(texts, args.canary, args.canary_rate, args.seed)})

    to_jsonl(ds, args.out)
    print(f"[ok] wrote {args.out} ({len(ds)} rows)")


if __name__ == "__main__":
    main()
