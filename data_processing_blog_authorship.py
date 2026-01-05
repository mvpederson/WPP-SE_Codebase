"""
data_processing_blog_authorship.py
==================================

Prepares Blog Authorship Corpus for RQ2 attribute inference experiments.

Creates datasets with:
- text: Blog post text
- label: Task label (industry classification)
- attr: Sensitive attribute (gender or age_group)

Usage:
    # For gender attribute
    python data_processing_blog_authorship.py --attr_col gender --out_dataset_dir blog_authorship_prepared
    
    # For age attribute
    python data_processing_blog_authorship.py --attr_col age_group --out_dataset_dir blog_authorship_age_prepared
"""

from __future__ import annotations
import argparse
import random
from typing import Dict, Any
from collections import Counter

from datasets import load_dataset, DatasetDict


AGE_GROUPS = [
    (13, 17, 0),  # teens
    (23, 27, 1),  # 20s
    (33, 48, 2),  # 30s+
]


def age_to_group(age: int) -> int:
    """Map age to age group index."""
    for lo, hi, g in AGE_GROUPS:
        if lo <= age <= hi:
            return g
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="blog_authorship_corpus",
                    help="Dataset name on HuggingFace")
    ap.add_argument("--text_col", type=str, default="text")
    ap.add_argument("--task_label", type=str, default="topic",
                    choices=["topic", "gender", "age_group"],
                    help="Column to use as task label (default: topic)")
    ap.add_argument("--attr_col", type=str, default="gender",
                    choices=["gender", "age_group"],
                    help="Column to use as sensitive attribute")
    ap.add_argument("--max_train", type=int, default=50000)
    ap.add_argument("--max_val", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dataset_dir", type=str, default="blog_authorship_prepared")
    args = ap.parse_args()

    random.seed(args.seed)
    
    print(f"[info] Loading dataset: {args.dataset}")
    
    # Try different dataset sources
    ds = None
    sources_to_try = [
        ("blog_authorship_corpus", None),
        ("barilan/blog_authorship_corpus", None),
        ("tasksource/blog_authorship_corpus", None),
    ]
    
    for source, subset in sources_to_try:
        try:
            print(f"[info] Trying: {source}")
            ds = load_dataset(source, subset, trust_remote_code=True)
            print(f"[ok] Loaded from: {source}")
            break
        except Exception as e:
            print(f"[warn] Failed to load {source}: {e}")
            continue
    
    if ds is None:
        print("[error] Could not load dataset from any source.")
        print("[info] You may need to download it manually or use a different source.")
        return

    # Get the base split
    if isinstance(ds, DatasetDict):
        if "train" in ds:
            base = ds["train"]
        else:
            base = next(iter(ds.values()))
    else:
        base = ds

    print(f"[info] Dataset size: {len(base)}")
    print(f"[info] Columns: {base.column_names}")

    # Map examples to standard format
    def map_ex(ex: Dict[str, Any]) -> Dict[str, Any]:
        text = ex.get(args.text_col, "")
        gender = ex.get("gender", None)
        age = ex.get("age", None)
        topic = ex.get("topic", None)  # Use topic instead of job
        
        # Sensitive attribute
        if args.attr_col == "gender":
            g = str(gender).strip().lower() if gender else ""
            if g in ["m", "male"]:
                attr = 0
            elif g in ["f", "female"]:
                attr = 1
            else:
                attr = -1
        else:  # age_group
            try:
                attr = age_to_group(int(age))
            except (ValueError, TypeError):
                attr = -1

        # Task label
        if args.task_label == "gender":
            g = str(gender).strip().lower() if gender else ""
            if g in ["m", "male"]:
                label = 0
            elif g in ["f", "female"]:
                label = 1
            else:
                label = -1
        elif args.task_label == "age_group":
            try:
                label = age_to_group(int(age))
            except (ValueError, TypeError):
                label = -1
        else:  # topic (was industry)
            label = str(topic) if topic else "unknown"

        return {"text": text, "label": label, "attr": attr}

    print("[info] Mapping examples...")
    mapped = base.map(map_ex)

    # Filter invalid examples
    print("[info] Filtering invalid examples...")
    mapped = mapped.filter(
        lambda x: isinstance(x["text"], str) and len(x["text"].strip()) > 20 and x["attr"] != -1
    )
    print(f"[info] After filtering: {len(mapped)} examples")

    # Handle topic labels (map to numeric)
    if args.task_label == "topic":
        print("[info] Processing topic labels...")
        c = Counter(mapped["label"])
        print(f"[info] Found {len(c)} unique topics")
        
        # Keep top 20 topics
        keep = {k for k, _ in c.most_common(20)}
        keep.add("unknown")
        
        mapped = mapped.map(lambda x: {"label": x["label"] if x["label"] in keep else "other"})
        
        # Build label to id mapping
        labs = sorted(set(mapped["label"]))
        lab2id = {l: i for i, l in enumerate(labs)}
        mapped = mapped.map(lambda x: {"label": lab2id[x["label"]]})
        
        print(f"[info] Final topic classes: {len(lab2id)}")
        print(f"[info] Label mapping: {list(lab2id.items())[:5]}...")

    # Filter invalid task labels
    if args.task_label in ["gender", "age_group"]:
        mapped = mapped.filter(lambda x: x["label"] != -1)
        print(f"[info] After task label filtering: {len(mapped)} examples")

    # Shuffle and split
    print("[info] Shuffling and splitting...")
    mapped = mapped.shuffle(seed=args.seed)
    
    n = len(mapped)
    n_train = min(args.max_train, int(0.9 * n))
    n_val = min(args.max_val, n - n_train)

    train = mapped.select(range(n_train))
    val = mapped.select(range(n_train, n_train + n_val))

    # Print statistics
    print(f"\n[info] Dataset statistics:")
    print(f"  Train size: {len(train)}")
    print(f"  Val size: {len(val)}")
    
    attr_counts = Counter(train["attr"])
    print(f"  Attribute distribution (train): {dict(attr_counts)}")
    
    label_counts = Counter(train["label"])
    print(f"  Label distribution (train): {dict(list(label_counts.items())[:10])}...")

    # Save
    out = DatasetDict({"train": train, "validation": val})
    out.save_to_disk(args.out_dataset_dir)
    print(f"\n[ok] Saved to {args.out_dataset_dir}")
    print(f"     Train: {len(train)}, Validation: {len(val)}")


if __name__ == "__main__":
    main()