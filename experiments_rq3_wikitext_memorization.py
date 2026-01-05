"""
experiments_rq3_wikitext_memorization.py
========================================

RQ3: Memorization / canary exposure on WikiText.

Measures how much the model memorizes training data using canary strings.
Lower exposure = better privacy.

Supported methods:
- wpp_se: Full WPP-SE with learned gates (+ optional projection)
- magnitude: Magnitude pruning baseline
- random: Random pruning baseline
- dense: No compression (baseline for comparison)
- ablation_gates_only: Learned gates without projection
- ablation_projection_only: Projection without gates

Workflow:
1) Load WikiText and tokenize into blocks
2) Train with selected method using causal LM loss
3) Evaluate memorization proxies:
   - canary exposure NLL
   - rank-based exposure (relative to reference strings)
"""

from __future__ import annotations
import argparse, json, random
from typing import List, Dict
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from methods.core_wpp_se import (
    set_seed, HFInstrumentor, GateConfig, TrainConfig,
    SensitiveBasisBuilder, SensitiveProjector,
    train_privacy_preserving_lm, evaluate_lm_nll
)
from methods.pruning import PruningConfig, MagnitudePruner, RandomPruner
from privacy_audits import canary_exposure_nll, canary_rank_exposure


SUPPORTED_METHODS = [
    "wpp_se",
    "magnitude",
    "random",
    "dense",
    "ablation_gates_only",
    "ablation_projection_only",
]


def build_sensitive_token_ids(tokenizer, schema: str = "basic_pii", max_ids: int = 512) -> List[int]:
    if schema == "basic_pii":
        patterns = ["email", "@gmail.com", "SSN", "social security", "phone number", 
                   "address", "DOB", "date of birth", "CANARY"]
    else:
        patterns = [schema]
    ids: List[int] = []
    for p in patterns:
        ids.extend(tokenizer.encode(p, add_special_tokens=False))
    return list(dict.fromkeys(ids))[:max_ids]


def make_lm_loader(ds, tokenizer, block_size: int, batch_size: int, shuffle: bool) -> DataLoader:
    """Create a DataLoader for causal LM training with fixed-size blocks."""
    
    def tok(batch):
        return tokenizer(batch["text"], truncation=False)

    # Remove all columns except what we need
    cols_to_remove = [c for c in ds.column_names if c != "text"]
    ds2 = ds.map(tok, batched=True, remove_columns=cols_to_remove)

    def group_texts(examples):
        """Concatenate all texts and chunk into fixed-size blocks."""
        import itertools
        
        # Concatenate all input_ids
        concatenated_ids = list(itertools.chain(*examples["input_ids"]))
        
        # Drop the remainder that doesn't fit into a block
        total_length = (len(concatenated_ids) // block_size) * block_size
        if total_length == 0:
            return {"input_ids": [], "attention_mask": []}
        
        concatenated_ids = concatenated_ids[:total_length]
        
        # Split into chunks
        input_ids = [concatenated_ids[i:i+block_size] for i in range(0, total_length, block_size)]
        attention_mask = [[1] * block_size for _ in input_ids]
        
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    # Use batched=True but process all at once to avoid length mismatches
    ds3 = ds2.map(group_texts, batched=True, batch_size=None, remove_columns=ds2.column_names)
    ds3.set_format(type="torch")
    return DataLoader(ds3, batch_size=batch_size, shuffle=shuffle)


def finetune_lm(model, train_loader, epochs, lr, device):
    """Standard LM fine-tuning."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    
    for epoch in range(epochs):
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            out = model(input_ids=input_ids, labels=input_ids)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    
    return model


def main():
    ap = argparse.ArgumentParser()
    
    # Method selection
    ap.add_argument("--method", type=str, default="wpp_se", choices=SUPPORTED_METHODS,
                    help=f"Method to run. Choices: {SUPPORTED_METHODS}")
    
    # Model and data
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--wikitext_config", type=str, default="wikitext-103-v1")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr_model", type=float, default=2e-5)
    ap.add_argument("--lr_gates", type=float, default=1e-3)
    ap.add_argument("--max_train_samples", type=int, default=2000)
    ap.add_argument("--max_val_samples", type=int, default=300)

    # Sparsity configuration
    ap.add_argument("--init_sparsity", type=float, default=0.0)
    ap.add_argument("--target_sparsity", type=float, default=0.5)
    ap.add_argument("--mlp_group_size", type=int, default=64)
    ap.add_argument("--sparsity_lambda", type=float, default=20.0)
    
    # Projection configuration
    ap.add_argument("--proj_every", type=int, default=200)
    ap.add_argument("--use_projection", action="store_true")
    ap.add_argument("--sens_schema", type=str, default="basic_pii")
    ap.add_argument("--sens_rank", type=int, default=64)

    # Canary configuration
    ap.add_argument("--canary", type=str, default="CANARY-UNIQUE-STRING-9487-ABCD-XYZ")
    ap.add_argument("--n_refs", type=int, default=64)
    
    # General
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = ap.parse_args()
    
    # Default output filename
    if args.out_json is None:
        model_name = args.model.split("/")[-1]
        args.out_json = f"rq3_{args.method}_{model_name}.json"

    set_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    print(f"[info] Device: {device}")
    print(f"[info] Model: {args.model}")
    print(f"[info] Method: {args.method}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    ds = load_dataset("Salesforce/wikitext", args.wikitext_config, split=args.split)
    ds = ds.filter(lambda x: x["text"] is not None and len(x["text"].strip()) > 0)

    ds_train = ds.select(range(min(len(ds), args.max_train_samples)))
    val_start = min(len(ds), args.max_train_samples)
    val_end = min(len(ds), val_start + args.max_val_samples)
    ds_val = ds.select(range(val_start, val_end)) if val_end > val_start else ds.select(range(min(len(ds), args.max_val_samples)))

    train_loader = make_lm_loader(ds_train, tokenizer, args.block_size, args.batch_size, True)
    val_loader = make_lm_loader(ds_val, tokenizer, args.block_size, args.batch_size, False)

    print(f"\n{'='*60}")
    print(f"Running method: {args.method}")
    print(f"{'='*60}")

    actual_sparsity = 0.0
    train_stats = {}
    total_gates = 0
    active_gates = 0
    instrumentor = None

    if args.method == "dense":
        model = finetune_lm(model, train_loader, args.epochs, args.lr_model, device)
        
    elif args.method == "wpp_se":
        gate_cfg = GateConfig(
            mlp_group_size=args.mlp_group_size,
            init_sparsity=args.init_sparsity,
            target_sparsity=args.target_sparsity,
        )
        instrumentor = HFInstrumentor(model, gate_cfg).to(device)

        projector = None
        if args.use_projection:
            sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
            def emb_getter(ids):
                emb = model.get_input_embeddings()
                t = torch.tensor(ids, device=device)
                return emb(t)
            U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(sens_ids, rank=args.sens_rank)
            projector = SensitiveProjector(U)

        train_stats = train_privacy_preserving_lm(
            model=model,
            instrumentor=instrumentor,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=TrainConfig(
                epochs=args.epochs,
                lr_model=args.lr_model,
                lr_gates=args.lr_gates,
                sparsity_lambda=args.sparsity_lambda,
                target_sparsity=args.target_sparsity,
                proj_every_steps=args.proj_every,
            ),
            projector=projector,
            device=device,
        )
        
        mask = instrumentor.export_binary_mask(0.5)
        total_gates = sum(len(v) for v in mask.values())
        active_gates = sum(sum(v) for v in mask.values())
        actual_sparsity = 1.0 - (active_gates / total_gates) if total_gates > 0 else 0.0
        
    elif args.method == "magnitude":
        model = finetune_lm(model, train_loader, args.epochs, args.lr_model, device)
        config = PruningConfig(target_sparsity=args.target_sparsity, pruning_type="magnitude")
        pruner = MagnitudePruner(model, config)
        pruner.compute_masks()
        pruner.apply_masks()
        actual_sparsity = pruner.get_sparsity()
        
    elif args.method == "random":
        model = finetune_lm(model, train_loader, args.epochs, args.lr_model, device)
        config = PruningConfig(target_sparsity=args.target_sparsity, pruning_type="random")
        pruner = RandomPruner(model, config, seed=args.seed)
        pruner.compute_masks()
        pruner.apply_masks()
        actual_sparsity = pruner.get_sparsity()
        
    elif args.method == "ablation_gates_only":
        gate_cfg = GateConfig(
            mlp_group_size=args.mlp_group_size,
            init_sparsity=args.init_sparsity,
            target_sparsity=args.target_sparsity,
        )
        instrumentor = HFInstrumentor(model, gate_cfg).to(device)

        train_stats = train_privacy_preserving_lm(
            model=model,
            instrumentor=instrumentor,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=TrainConfig(
                epochs=args.epochs,
                lr_model=args.lr_model,
                lr_gates=args.lr_gates,
                sparsity_lambda=args.sparsity_lambda,
                target_sparsity=args.target_sparsity,
            ),
            projector=None,
            device=device,
        )
        
        mask = instrumentor.export_binary_mask(0.5)
        total_gates = sum(len(v) for v in mask.values())
        active_gates = sum(sum(v) for v in mask.values())
        actual_sparsity = 1.0 - (active_gates / total_gates) if total_gates > 0 else 0.0
        
    elif args.method == "ablation_projection_only":
        sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
        def emb_getter(ids):
            emb = model.get_input_embeddings()
            t = torch.tensor(ids, device=device)
            return emb(t)
        U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(sens_ids, rank=args.sens_rank)
        projector = SensitiveProjector(U)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_model)
        model.train()
        steps = 0
        
        for epoch in range(args.epochs):
            for batch in train_loader:
                steps += 1
                input_ids = batch['input_ids'].to(device)
                out = model(input_ids=input_ids, labels=input_ids)
                out.loss.backward()
                projector.project_linear_weight_grads(model)
                optimizer.step()
                optimizer.zero_grad()
                
                if steps % args.proj_every == 0:
                    projector.project_linear_weights(model)
        
        train_stats = {"steps": steps}

    # Evaluate
    val_nll = evaluate_lm_nll(model, val_loader, device=device)
    exp_nll = canary_exposure_nll(model, tokenizer, [args.canary], device=device)
    refs = [f"REFERENCE-{i}-{random.randint(0,10**9)}" for i in range(args.n_refs)]
    exp_rank = canary_rank_exposure(model, tokenizer, args.canary, refs, device=device)

    # Build output
    config = vars(args).copy()
    
    results = {
        "val_nll": float(val_nll),
        "canary_exposure_nll": float(exp_nll),
        "canary_rank_exposure": float(exp_rank),
        "actual_sparsity": float(actual_sparsity),
        "total_gates": int(total_gates),
        "active_gates": int(active_gates),
        "train_stats": {k: float(v) if isinstance(v, (int, float)) else v for k, v in train_stats.items()},
    }
    
    output = {
        "config": config,
        "results": results,
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
    }
    
    with open(args.out_json, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Method:              {args.method}")
    print(f"Val NLL:             {val_nll:.4f}")
    print(f"Canary exposure NLL: {exp_nll:.4f} (lower = more memorized)")
    print(f"Canary rank exposure:{exp_rank:.2f} (higher = more memorized)")
    print(f"Actual sparsity:     {actual_sparsity:.1%}")
    print(f"\n[ok] wrote {args.out_json}")
    
    if instrumentor is not None:
        instrumentor.remove_hooks()


if __name__ == "__main__":
    main()