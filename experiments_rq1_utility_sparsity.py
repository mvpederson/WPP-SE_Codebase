"""
experiments_rq1_utility_sparsity.py
===================================

RQ1: Utility–Sparsity tradeoff
- Train WPP-SE gates at multiple sparsity levels on a classification dataset
- Compare: WPP-SE (± projection) vs baselines
- Report: accuracy vs sparsity curves, mask size, and MI proxy (optional)

Supported methods:
- wpp_se: Full WPP-SE with learned gates (+ optional projection)
- magnitude: Magnitude pruning baseline
- random: Random pruning baseline
- structured: Structured magnitude pruning
- factorization: Low-rank SVD factorization
- distillation: Knowledge distillation
- ablation_gates_only: Learned gates without projection
- ablation_projection_only: Projection without gates
- ablation_random_gates: Random fixed gates
- ablation_no_privacy: Standard fine-tuning (upper bound)
"""

from __future__ import annotations
import argparse, json
from typing import List, Dict, Callable

import torch
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig

from methods.core_wpp_se import (
    set_seed, HFInstrumentor, GateConfig, TrainConfig,
    SensitiveBasisBuilder, SensitiveProjector,
    train_privacy_preserving_cls, evaluate_cls_accuracy, evaluate_cls_metrics
)
from methods.pruning import PruningConfig, MagnitudePruner, RandomPruner, StructuredMagnitudePruner
from methods.factorization import FactorizationConfig, FactorizedModel
from methods.knowledge_distil import DistillationConfig, KnowledgeDistiller, get_student_config
from methods.ablation import (
    AblationConfig, run_ablation_gates_only, run_ablation_projection_only,
    run_ablation_random_gates, run_ablation_no_privacy
)
from privacy_audits import membership_inference_proxy_cls


SUPPORTED_METHODS = [
    "wpp_se",
    "magnitude",
    "random", 
    "structured",
    "factorization",
    "distillation",
    "ablation_gates_only",
    "ablation_projection_only",
    "ablation_random_gates",
    "ablation_no_privacy",
]


def build_sensitive_token_ids(tokenizer, schema: str = "basic_pii", max_ids: int = 512) -> List[int]:
    if schema == "basic_pii":
        patterns = ["email", "@gmail.com", "@yahoo.com", "SSN", "social security", "phone number", "address", "DOB", "date of birth"]
    else:
        patterns = [schema]
    ids: List[int] = []
    for p in patterns:
        ids.extend(tokenizer.encode(p, add_special_tokens=False))
    return list(dict.fromkeys(ids))[:max_ids]


def make_loader(ds, tokenizer, text_col: str, label_col: str, max_len: int, batch_size: int, shuffle: bool) -> DataLoader:
    def tok(batch):
        enc = tokenizer(batch[text_col], truncation=True, padding="max_length", max_length=max_len)
        enc["labels"] = batch[label_col]
        return enc

    ds2 = ds.map(tok, batched=True)
    keep = ["input_ids", "attention_mask", "labels"]
    ds2 = ds2.remove_columns([c for c in ds2.column_names if c not in keep])
    ds2.set_format(type="torch")
    return DataLoader(ds2, batch_size=batch_size, shuffle=shuffle)


def run_wpp_se(model, tokenizer, instrumentor, train_loader, val_loader, args, device, projector=None):
    """Run WPP-SE training."""
    stats = train_privacy_preserving_cls(
        model=model,
        instrumentor=instrumentor,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=TrainConfig(
            epochs=args.epochs,
            lr_model=2e-5,
            lr_gates=1e-3,
            sparsity_lambda=args.sparsity_lambda,
            target_sparsity=float(args.current_sparsity),
            sparsity_schedule=args.sparsity_schedule,
            sparsity_loss_type=args.sparsity_loss_type,
            gate_nudge_strength=args.gate_nudge_strength,
            proj_every_steps=args.proj_every,
            log_every_steps=args.log_every_steps,
        ),
        projector=projector,
        device=device,
    )
    return stats


def run_magnitude_pruning(model, train_loader, val_loader, target_sparsity, args, device):
    """Run magnitude pruning baseline."""
    # Fine-tune first
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    
    for epoch in range(args.epochs):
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
    
    # Apply pruning
    config = PruningConfig(target_sparsity=target_sparsity, pruning_type="magnitude")
    pruner = MagnitudePruner(model, config)
    pruner.compute_masks()
    pruner.apply_masks()
    
    return {"actual_sparsity": pruner.get_sparsity()}


def run_random_pruning(model, train_loader, val_loader, target_sparsity, args, device):
    """Run random pruning baseline."""
    # Fine-tune first
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    
    for epoch in range(args.epochs):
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
    
    # Apply pruning
    config = PruningConfig(target_sparsity=target_sparsity, pruning_type="random")
    pruner = RandomPruner(model, config, seed=args.seed)
    pruner.compute_masks()
    pruner.apply_masks()
    
    return {"actual_sparsity": pruner.get_sparsity()}


def run_structured_pruning(model, train_loader, val_loader, target_sparsity, args, device):
    """Run structured magnitude pruning baseline."""
    # Fine-tune first
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    
    for epoch in range(args.epochs):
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
    
    # Apply pruning
    config = PruningConfig(target_sparsity=target_sparsity, pruning_type="structured_magnitude")
    pruner = StructuredMagnitudePruner(model, config)
    pruner.compute_head_mask()
    
    return {"actual_sparsity": pruner.get_sparsity()}


def run_factorization(model, train_loader, val_loader, rank_ratio, args, device):
    """Run low-rank factorization baseline."""
    # Fine-tune first
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    
    for epoch in range(args.epochs):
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
    
    # Apply factorization
    config = FactorizationConfig(rank_ratio=rank_ratio)
    factorized = FactorizedModel(model, config).to(device)
    
    return factorized, {
        "compression_ratio": factorized.factorizer.get_compression_ratio(),
        "equivalent_sparsity": factorized.factorizer.get_equivalent_sparsity(),
    }


def run_distillation(teacher, train_loader, val_loader, args, device):
    """Run knowledge distillation baseline."""
    # Fine-tune teacher first
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=2e-5)
    teacher.train()
    
    print("  Training teacher...")
    for epoch in range(args.epochs):
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attn = batch.get('attention_mask')
            if attn is not None:
                attn = attn.to(device)
            labels = batch['labels'].to(device)
            
            out = teacher(input_ids=input_ids, attention_mask=attn, labels=labels)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    
    teacher_acc = evaluate_cls_accuracy(teacher, val_loader, device)
    print(f"  Teacher accuracy: {teacher_acc:.2f}%")
    
    # Create student
    teacher_config = teacher.config
    student_config = get_student_config(teacher_config, reduction='half_layers')
    student = AutoModelForSequenceClassification.from_config(student_config).to(device)
    student.config.pad_token_id = teacher.config.pad_token_id
    
    # Distill
    config = DistillationConfig(
        temperature=args.kd_temperature,
        alpha=args.kd_alpha,
        epochs=args.kd_epochs,
    )
    distiller = KnowledgeDistiller(teacher, student, config, device)
    
    print("  Training student...")
    train_stats = distiller.train(train_loader, val_loader)
    
    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    
    return student, {
        "teacher_accuracy": teacher_acc,
        "compression_ratio": student_params / teacher_params,
        "equivalent_sparsity": 1.0 - (student_params / teacher_params),
        "train_stats": train_stats,
    }


def main():
    ap = argparse.ArgumentParser()
    
    # Method selection
    ap.add_argument("--method", type=str, default="wpp_se", choices=SUPPORTED_METHODS,
                    help=f"Method to run. Choices: {SUPPORTED_METHODS}")
    
    # Model and data
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--dataset", type=str, default="stanfordnlp/sst2")
    ap.add_argument("--subset", type=str, default=None)
    ap.add_argument("--text_col", type=str, default="sentence")
    ap.add_argument("--label_col", type=str, default="label")
    ap.add_argument("--num_labels", type=int, default=2)

    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)

    # Sparsity configuration
    ap.add_argument("--sparsities", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.85])
    ap.add_argument("--mlp_group_size", type=int, default=64)
    ap.add_argument("--sparsity_lambda", type=float, default=50.0)
    ap.add_argument("--sparsity_schedule", type=str, default="fixed", choices=["fixed", "gradual"])
    ap.add_argument("--sparsity_loss_type", type=str, default="quadratic",
                    choices=["quadratic", "hinge", "asymmetric"])
    ap.add_argument("--init_at_target", action="store_true")
    ap.add_argument("--gate_nudge_strength", type=float, default=0.1)
    
    # Projection configuration
    ap.add_argument("--proj_every", type=int, default=200)
    ap.add_argument("--use_projection", action="store_true")
    ap.add_argument("--sens_schema", type=str, default="basic_pii")
    ap.add_argument("--sens_rank", type=int, default=64)
    
    # Factorization configuration
    ap.add_argument("--rank_ratios", type=float, nargs="+", default=[0.9, 0.7, 0.5, 0.3])
    
    # Distillation configuration
    ap.add_argument("--kd_temperature", type=float, default=4.0)
    ap.add_argument("--kd_alpha", type=float, default=0.5)
    ap.add_argument("--kd_epochs", type=int, default=3)
    
    # General configuration
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log_every_steps", type=int, default=500)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    
    args = ap.parse_args()
    
    # Default output filename
    if args.out_json is None:
        model_name = args.model.split("/")[-1]
        args.out_json = f"rq1_{args.method}_{model_name}.json"

    set_seed(args.seed)
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ds = load_dataset(args.dataset, args.subset) if args.subset else load_dataset(args.dataset)
    train_ds = ds["train"]
    val_ds = ds["validation"] if "validation" in ds else ds["test"]

    train_loader = make_loader(train_ds, tokenizer, args.text_col, args.label_col, args.max_len, args.batch_size, True)
    val_loader = make_loader(val_ds, tokenizer, args.text_col, args.label_col, args.max_len, args.batch_size, False)

    results: List[Dict] = []
    
    # Handle methods that don't iterate over sparsities
    if args.method == "distillation":
        print(f"\n{'='*60}")
        print(f"Method: {args.method}")
        print(f"{'='*60}")
        
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=args.num_labels).to(device)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        
        student, stats = run_distillation(model, train_loader, val_loader, args, device)
        metrics = evaluate_cls_metrics(student, val_loader, device=device, num_classes=args.num_labels)
        mi = membership_inference_proxy_cls(student, train_loader, val_loader, device=device)
        
        results.append({
            "method": args.method,
            "val_acc": float(metrics["accuracy"]),
            "mi_proxy_abs_entropy_gap": float(mi),
            "metrics": metrics,
            **stats,
        })
    
    elif args.method == "ablation_no_privacy":
        print(f"\n{'='*60}")
        print(f"Method: {args.method}")
        print(f"{'='*60}")
        
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=args.num_labels).to(device)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        
        config = AblationConfig(epochs=args.epochs, seed=args.seed)
        result = run_ablation_no_privacy(model, train_loader, val_loader, config, device)
        metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
        mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
        result['mi_proxy_abs_entropy_gap'] = float(mi)
        result['metrics'] = metrics
        results.append(result)
    
    elif args.method == "ablation_projection_only":
        print(f"\n{'='*60}")
        print(f"Method: {args.method}")
        print(f"{'='*60}")
        
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=args.num_labels).to(device)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        
        sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
        config = AblationConfig(epochs=args.epochs, sens_rank=args.sens_rank, seed=args.seed)
        result = run_ablation_projection_only(model, train_loader, val_loader, config, sens_ids, device)
        metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
        mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
        result['mi_proxy_abs_entropy_gap'] = float(mi)
        result['metrics'] = metrics
        results.append(result)
    
    elif args.method == "factorization":
        # Iterate over rank ratios instead of sparsities
        for rr in args.rank_ratios:
            print(f"\n{'='*60}")
            print(f"Method: {args.method}, rank_ratio: {rr}")
            print(f"{'='*60}")
            
            model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=args.num_labels).to(device)
            if model.config.pad_token_id is None:
                model.config.pad_token_id = tokenizer.pad_token_id
            
            factorized, stats = run_factorization(model, train_loader, val_loader, rr, args, device)
            metrics = evaluate_cls_metrics(factorized, val_loader, device=device, num_classes=args.num_labels)
            mi = membership_inference_proxy_cls(factorized, train_loader, val_loader, device=device)
            
            results.append({
                "rank_ratio": float(rr),
                "val_acc": float(metrics["accuracy"]),
                "mi_proxy_abs_entropy_gap": float(mi),
                "metrics": metrics,
                **stats,
            })
            
            print(f"[RESULT] rank_ratio={rr}, acc={metrics['accuracy']:.2f}%, equiv_sparsity={stats['equivalent_sparsity']:.1%}")
            factorized.remove_hooks()
    
    else:
        # Methods that iterate over sparsities
        for sp in args.sparsities:
            print(f"\n{'='*60}")
            print(f"Method: {args.method}, target_sparsity: {sp}")
            print(f"{'='*60}")
            
            model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=args.num_labels).to(device)
            if model.config.pad_token_id is None:
                model.config.pad_token_id = tokenizer.pad_token_id
            
            if args.gradient_checkpointing:
                model.gradient_checkpointing_enable()
            
            args.current_sparsity = sp  # Pass current sparsity to helper functions
            
            if args.method == "wpp_se":
                init_sparsity = float(sp) if args.init_at_target else 0.0
                instrumentor = HFInstrumentor(model, GateConfig(
                    mlp_group_size=args.mlp_group_size,
                    init_sparsity=init_sparsity,
                    target_sparsity=float(sp)
                )).to(device)
                
                projector = None
                if args.use_projection:
                    sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
                    def emb_getter(ids):
                        emb = model.get_input_embeddings()
                        t = torch.tensor(ids, device=device)
                        return emb(t)
                    U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(sens_ids, rank=args.sens_rank)
                    projector = SensitiveProjector(U)
                
                stats = run_wpp_se(model, tokenizer, instrumentor, train_loader, val_loader, args, device, projector)
                
                mask = instrumentor.export_binary_mask(0.5)
                kept = sum(sum(v) for v in mask.values())
                total = sum(len(v) for v in mask.values())
                actual_sparsity = 1.0 - (kept / total) if total > 0 else 0.0
                
                metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
                mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
                
                results.append({
                    "target_sparsity": float(sp),
                    "actual_sparsity": float(actual_sparsity),
                    "val_acc": float(metrics["accuracy"]),
                    "mi_proxy_abs_entropy_gap": float(mi),
                    "mask_kept": int(kept),
                    "mask_total": int(total),
                    "train_stats": stats,
                    "metrics": metrics,
                })
                
                instrumentor.remove_hooks()
            
            elif args.method == "magnitude":
                stats = run_magnitude_pruning(model, train_loader, val_loader, sp, args, device)
                metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
                mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
                
                results.append({
                    "target_sparsity": float(sp),
                    "actual_sparsity": float(stats["actual_sparsity"]),
                    "val_acc": float(metrics["accuracy"]),
                    "mi_proxy_abs_entropy_gap": float(mi),
                    "metrics": metrics,
                })
            
            elif args.method == "random":
                stats = run_random_pruning(model, train_loader, val_loader, sp, args, device)
                metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
                mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
                
                results.append({
                    "target_sparsity": float(sp),
                    "actual_sparsity": float(stats["actual_sparsity"]),
                    "val_acc": float(metrics["accuracy"]),
                    "mi_proxy_abs_entropy_gap": float(mi),
                    "metrics": metrics,
                })
            
            elif args.method == "structured":
                stats = run_structured_pruning(model, train_loader, val_loader, sp, args, device)
                metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
                mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
                
                results.append({
                    "target_sparsity": float(sp),
                    "actual_sparsity": float(stats["actual_sparsity"]),
                    "val_acc": float(metrics["accuracy"]),
                    "mi_proxy_abs_entropy_gap": float(mi),
                    "metrics": metrics,
                })
            
            elif args.method == "ablation_gates_only":
                config = AblationConfig(
                    epochs=args.epochs,
                    sparsity_lambda=args.sparsity_lambda,
                    target_sparsity=sp,
                    mlp_group_size=args.mlp_group_size,
                    seed=args.seed,
                )
                result, instrumentor = run_ablation_gates_only(model, train_loader, val_loader, config, device)
                # Evaluate with gates still active
                metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
                mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
                # Now remove hooks
                instrumentor.remove_hooks()
                
                result['mi_proxy_abs_entropy_gap'] = float(mi)
                result['target_sparsity'] = float(sp)
                result['metrics'] = metrics
                result['val_acc'] = float(metrics['accuracy'])
                results.append(result)
            
            elif args.method == "ablation_random_gates":
                config = AblationConfig(
                    target_sparsity=sp,
                    mlp_group_size=args.mlp_group_size,
                    seed=args.seed,
                )
                result = run_ablation_random_gates(model, val_loader, config, device)
                metrics = evaluate_cls_metrics(model, val_loader, device=device, num_classes=args.num_labels)
                mi = membership_inference_proxy_cls(model, train_loader, val_loader, device=device)
                result['mi_proxy_abs_entropy_gap'] = float(mi)
                result['target_sparsity'] = float(sp)
                result['metrics'] = metrics
                results.append(result)
            
            print(f"[RESULT] target={sp:.0%}, acc={results[-1]['val_acc']:.2f}%")

    # Build output
    output = {
        "config": {
            "method": args.method,
            "model": args.model,
            "dataset": args.dataset,
            "subset": args.subset,
            "text_col": args.text_col,
            "label_col": args.label_col,
            "num_labels": args.num_labels,
            "max_len": args.max_len,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "sparsities": args.sparsities,
            "mlp_group_size": args.mlp_group_size,
            "sparsity_lambda": args.sparsity_lambda,
            "sparsity_schedule": args.sparsity_schedule,
            "sparsity_loss_type": args.sparsity_loss_type,
            "init_at_target": args.init_at_target,
            "gate_nudge_strength": args.gate_nudge_strength,
            "use_projection": args.use_projection,
            "proj_every": args.proj_every,
            "sens_schema": args.sens_schema,
            "sens_rank": args.sens_rank,
            "rank_ratios": args.rank_ratios,
            "kd_temperature": args.kd_temperature,
            "kd_alpha": args.kd_alpha,
            "kd_epochs": args.kd_epochs,
            "seed": args.seed,
            "device": args.device,
            "log_every_steps": args.log_every_steps,
            "gradient_checkpointing": args.gradient_checkpointing,
        },
        "results": results,
    }

    with open(args.out_json, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[ok] wrote {args.out_json}")


if __name__ == "__main__":
    main()