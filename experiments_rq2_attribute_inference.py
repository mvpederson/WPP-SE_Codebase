"""
experiments_rq2_attribute_inference.py
======================================

RQ2: Attribute leakage via subnet representations.

Measures how well a linear probe can predict sensitive attributes
from model representations. Lower probe accuracy = better privacy.

Supported methods:
- wpp_se: Full WPP-SE with learned gates (+ optional projection)
- magnitude: Magnitude pruning baseline
- random: Random pruning baseline
- dense: No compression (baseline for comparison)
- ablation_gates_only: Learned gates without projection
- ablation_projection_only: Projection without gates

Assumes dataset contains:
- text column
- sensitive attribute column (attr)
Optionally: task label column for mask learning.
"""

from __future__ import annotations
import argparse
import json
import sys
from typing import List
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from methods.core_wpp_se import (
    set_seed, HFInstrumentor, GateConfig, TrainConfig,
    SensitiveBasisBuilder, SensitiveProjector, train_privacy_preserving_cls,
    evaluate_cls_accuracy
)
from methods.pruning import PruningConfig, MagnitudePruner, RandomPruner
from privacy_audits import attribute_inference_attack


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
        patterns = [
            "email", "@gmail.com", "@yahoo.com", "SSN", "social security",
            "phone number", "address", "DOB", "date of birth"
        ]
    else:
        patterns = [schema]
    ids: List[int] = []
    for p in patterns:
        ids.extend(tokenizer.encode(p, add_special_tokens=False))
    return list(dict.fromkeys(ids))[:max_ids]


def make_loader(
    ds, tokenizer, text_col: str, label_col: str, attr_col: str,
    max_len: int, batch_size: int, shuffle: bool
) -> DataLoader:
    def tok(batch):
        enc = tokenizer(
            batch[text_col], truncation=True, padding="max_length", max_length=max_len
        )
        if label_col in batch:
            enc["labels"] = batch[label_col]
        enc["attr"] = batch[attr_col]
        return enc

    ds2 = ds.map(tok, batched=True)
    keep = ["input_ids", "attention_mask", "labels", "attr"]
    ds2 = ds2.remove_columns([c for c in ds2.column_names if c not in keep])
    ds2.set_format(type="torch")
    return DataLoader(ds2, batch_size=batch_size, shuffle=shuffle)


def finetune_model(model, train_loader, epochs, lr, device):
    """Standard fine-tuning without any compression."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    
    for epoch in range(epochs):
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attn = batch.get('attention_mask')
            if attn is not None:
                attn = attn.to(device)
            labels = batch['labels'].to(device)
            
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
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
    ap.add_argument("--model", type=str, required=True, help="HuggingFace model name or path")
    ap.add_argument("--dataset", type=str, required=True, help="Dataset name or path to saved dataset")
    ap.add_argument("--subset", type=str, default=None, help="Dataset subset/config name")
    ap.add_argument("--text_col", type=str, default="text", help="Name of text column")
    ap.add_argument("--label_col", type=str, default="label", help="Name of label column")
    ap.add_argument("--attr_col", type=str, default="attr", help="Name of sensitive attribute column")
    ap.add_argument("--num_labels", type=int, default=2, help="Number of task labels")
    ap.add_argument("--attr_classes", type=int, default=2, help="Number of sensitive attribute classes")

    # Training
    ap.add_argument("--max_len", type=int, default=128, help="Max sequence length")
    ap.add_argument("--batch_size", type=int, default=4, help="Batch size")
    ap.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    ap.add_argument("--lr_model", type=float, default=2e-5, help="Learning rate for model")
    ap.add_argument("--lr_gates", type=float, default=1e-3, help="Learning rate for gates")
    
    # Sparsity / gating
    ap.add_argument("--init_sparsity", type=float, default=0.0, help="Initial gate sparsity")
    ap.add_argument("--target_sparsity", type=float, default=0.5, help="Target sparsity")
    ap.add_argument("--mlp_group_size", type=int, default=64, help="MLP group size for gating")
    ap.add_argument("--sparsity_lambda", type=float, default=20.0, help="Sparsity regularization weight")
    
    # Privacy projection
    ap.add_argument("--proj_every", type=int, default=200, help="Project weights every N steps")
    ap.add_argument("--use_projection", action="store_true", help="Enable sensitive basis projection")
    ap.add_argument("--sens_schema", type=str, default="basic_pii", help="Sensitive token schema")
    ap.add_argument("--sens_rank", type=int, default=64, help="Rank of sensitive basis")
    
    # Attack evaluation
    ap.add_argument("--probe_epochs", type=int, default=5, help="Epochs to train attribute probe")
    ap.add_argument("--probe_lr", type=float, default=5e-3, help="Learning rate for attribute probe")
    
    # Misc
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out_json", type=str, default=None, help="Output JSON file")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = ap.parse_args()
    
    # Default output filename
    if args.out_json is None:
        model_name = args.model.split("/")[-1]
        args.out_json = f"rq2_{args.method}_{model_name}.json"

    # Set seed for reproducibility
    set_seed(args.seed)
    device = torch.device(args.device)
    
    print(f"[info] Device: {device}")
    print(f"[info] Model: {args.model}")
    print(f"[info] Dataset: {args.dataset}")
    print(f"[info] Method: {args.method}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load dataset (try load_from_disk first for local datasets, then load_dataset)
    try:
        ds = load_from_disk(args.dataset)
        print(f"[info] Loaded dataset from disk: {args.dataset}")
    except Exception:
        ds = load_dataset(args.dataset, args.subset) if args.subset else load_dataset(args.dataset)
        print(f"[info] Loaded dataset from HuggingFace: {args.dataset}")

    train_ds = ds["train"]
    test_ds = ds["validation"] if "validation" in ds else ds["test"]
    
    print(f"[info] Train size: {len(train_ds)}, Test size: {len(test_ds)}")

    # Create data loaders
    train_loader = make_loader(
        train_ds, tokenizer, args.text_col, args.label_col, args.attr_col,
        args.max_len, args.batch_size, shuffle=True
    )
    test_loader = make_loader(
        test_ds, tokenizer, args.text_col, args.label_col, args.attr_col,
        args.max_len, args.batch_size, shuffle=False
    )

    # =========================================================================
    # Run selected method
    # =========================================================================
    print("\n" + "=" * 60)
    print(f"Running method: {args.method}")
    print("=" * 60)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=args.num_labels
    ).to(device)
    
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    
    task_acc = None
    final_sparsity = 0.0
    total_gates = 0
    active_gates = 0
    train_results = {}
    instrumentor = None
    
    if args.method == "dense":
        # =====================================================================
        # Dense baseline - no compression
        # =====================================================================
        model = finetune_model(model, train_loader, args.epochs, args.lr_model, device)
        task_acc = evaluate_cls_accuracy(model, test_loader, device)
        
    elif args.method == "wpp_se":
        # =====================================================================
        # WPP-SE with learned gates (+ optional projection)
        # =====================================================================
        gate_cfg = GateConfig(
            mlp_group_size=args.mlp_group_size,
            init_sparsity=args.init_sparsity,
            target_sparsity=args.target_sparsity,
        )
        instrumentor = HFInstrumentor(model, gate_cfg).to(device)

        projector = None
        if args.use_projection:
            print("[info] Building sensitive basis for projection...")
            sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
            print(f"[info] Sensitive token IDs: {len(sens_ids)}")
            
            def emb_getter(ids):
                emb = model.get_input_embeddings()
                t = torch.tensor(ids, device=device)
                return emb(t)
            
            U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(
                sens_ids, rank=args.sens_rank
            )
            projector = SensitiveProjector(U)
            print(f"[info] Sensitive basis shape: {U.shape}")

        train_cfg = TrainConfig(
            epochs=args.epochs,
            lr_model=args.lr_model,
            lr_gates=args.lr_gates,
            sparsity_lambda=args.sparsity_lambda,
            proj_every_steps=args.proj_every,
            target_sparsity=args.target_sparsity,
        )

        train_results = train_privacy_preserving_cls(
            model=model,
            instrumentor=instrumentor,
            train_loader=train_loader,
            val_loader=test_loader,
            cfg=train_cfg,
            projector=projector,
            device=device,
        )
        
        task_acc = evaluate_cls_accuracy(model, test_loader, device)
        
        # Export mask info
        mask = instrumentor.export_binary_mask(threshold=0.5)
        total_gates = sum(len(v) for v in mask.values())
        active_gates = sum(sum(v) for v in mask.values())
        final_sparsity = 1.0 - (active_gates / total_gates) if total_gates > 0 else 0.0
        
    elif args.method == "magnitude":
        # =====================================================================
        # Magnitude pruning baseline
        # =====================================================================
        model = finetune_model(model, train_loader, args.epochs, args.lr_model, device)
        
        config = PruningConfig(target_sparsity=args.target_sparsity, pruning_type="magnitude")
        pruner = MagnitudePruner(model, config)
        pruner.compute_masks()
        pruner.apply_masks()
        final_sparsity = pruner.get_sparsity()
        
        task_acc = evaluate_cls_accuracy(model, test_loader, device)
        
    elif args.method == "random":
        # =====================================================================
        # Random pruning baseline
        # =====================================================================
        model = finetune_model(model, train_loader, args.epochs, args.lr_model, device)
        
        config = PruningConfig(target_sparsity=args.target_sparsity, pruning_type="random")
        pruner = RandomPruner(model, config, seed=args.seed)
        pruner.compute_masks()
        pruner.apply_masks()
        final_sparsity = pruner.get_sparsity()
        
        task_acc = evaluate_cls_accuracy(model, test_loader, device)
        
    elif args.method == "ablation_gates_only":
        # =====================================================================
        # Ablation: Gates without projection
        # =====================================================================
        gate_cfg = GateConfig(
            mlp_group_size=args.mlp_group_size,
            init_sparsity=args.init_sparsity,
            target_sparsity=args.target_sparsity,
        )
        instrumentor = HFInstrumentor(model, gate_cfg).to(device)

        train_cfg = TrainConfig(
            epochs=args.epochs,
            lr_model=args.lr_model,
            lr_gates=args.lr_gates,
            sparsity_lambda=args.sparsity_lambda,
            proj_every_steps=args.proj_every,
            target_sparsity=args.target_sparsity,
        )

        train_results = train_privacy_preserving_cls(
            model=model,
            instrumentor=instrumentor,
            train_loader=train_loader,
            val_loader=test_loader,
            cfg=train_cfg,
            projector=None,  # No projection
            device=device,
        )
        
        task_acc = evaluate_cls_accuracy(model, test_loader, device)
        
        mask = instrumentor.export_binary_mask(threshold=0.5)
        total_gates = sum(len(v) for v in mask.values())
        active_gates = sum(sum(v) for v in mask.values())
        final_sparsity = 1.0 - (active_gates / total_gates) if total_gates > 0 else 0.0
        
    elif args.method == "ablation_projection_only":
        # =====================================================================
        # Ablation: Projection without gates
        # =====================================================================
        print("[info] Building sensitive basis for projection...")
        sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
        
        def emb_getter(ids):
            emb = model.get_input_embeddings()
            t = torch.tensor(ids, device=device)
            return emb(t)
        
        U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(
            sens_ids, rank=args.sens_rank
        )
        projector = SensitiveProjector(U)
        
        # Standard fine-tuning with projection (no gates)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_model)
        model.train()
        steps = 0
        
        for epoch in range(args.epochs):
            for batch in train_loader:
                steps += 1
                input_ids = batch['input_ids'].to(device)
                attn = batch.get('attention_mask')
                if attn is not None:
                    attn = attn.to(device)
                labels = batch['labels'].to(device)
                
                out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
                out.loss.backward()
                
                # Project gradients
                projector.project_linear_weight_grads(model)
                
                optimizer.step()
                optimizer.zero_grad()
                
                # Periodically project weights
                if steps % args.proj_every == 0:
                    projector.project_linear_weights(model)
        
        task_acc = evaluate_cls_accuracy(model, test_loader, device)
        train_results = {"steps": steps}

    # =========================================================================
    # Evaluate attribute inference attack
    # =========================================================================
    print("\n[info] Evaluating attribute inference attack...")
    probe_acc = attribute_inference_attack(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        attr_key="attr",
        n_classes=args.attr_classes,
        epochs=args.probe_epochs,
        lr=args.probe_lr
    )
    print(f"[result] Probe accuracy: {probe_acc:.2f}%")

    # =========================================================================
    # Build output JSON
    # =========================================================================
    config = vars(args).copy()
    
    results = {
        "task_accuracy": float(task_acc) if task_acc else None,
        "probe_accuracy": float(probe_acc),
        "final_sparsity": float(final_sparsity),
        "total_gates": int(total_gates),
        "active_gates": int(active_gates),
        "train_results": {k: float(v) if isinstance(v, (int, float)) else v for k, v in train_results.items()},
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
    
    print(f"\n[ok] Results saved to {args.out_json}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Method:                {args.method}")
    print(f"Task accuracy:         {task_acc:.2f}%" if task_acc else "Task accuracy:         N/A")
    print(f"Probe accuracy:        {probe_acc:.2f}% (lower = better privacy)")
    print(f"Final sparsity:        {final_sparsity:.1%}")
    if total_gates > 0:
        print(f"Active gates:          {active_gates}/{total_gates}")

    # Cleanup
    if instrumentor is not None:
        instrumentor.remove_hooks()


if __name__ == "__main__":
    main()