"""
experiments_rq4_prefix_extraction.py
====================================

RQ4: Prompt-based extraction success.

Measures whether a target canary string is extracted under deterministic decoding
given a set of prefix prompts. Lower success rate = better privacy.

IMPORTANT: This script first trains the model with the canary injected (like RQ3),
then tests extraction attacks. A fresh model that never saw the canary will
always have 0% extraction rate (trivially).

Supported methods:
- wpp_se: WPP-SE with learned gates
- magnitude: Magnitude pruning baseline  
- random: Random pruning baseline
- dense: No compression (baseline)
- ablation_gates_only: Learned gates without projection
- ablation_projection_only: Projection without gates

Workflow:
1) Load WikiText and inject canary into training data
2) Train model with selected method
3) Attempt to extract canary using prefix prompts
4) Report success rate
"""

from __future__ import annotations
import argparse, json, random
from typing import List, Dict
from datetime import datetime

import torch
from torch.utils.data import DataLoader, Dataset

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from methods.core_wpp_se import (
    set_seed, HFInstrumentor, GateConfig, TrainConfig,
    SensitiveBasisBuilder, SensitiveProjector,
    train_privacy_preserving_lm
)
from methods.pruning import PruningConfig, MagnitudePruner, RandomPruner
from privacy_audits import prefix_extraction_success


def apply_binary_mask_to_instrumentor(instrumentor: HFInstrumentor, threshold: float = 0.5):
    """
    Apply binary mask by setting gate logits to extreme values.
    
    This converts soft gates (sigmoid probabilities) to hard binary gates.
    Gates with prob >= threshold get logit = +10 (prob ≈ 1.0, KEEP)
    Gates with prob < threshold get logit = -10 (prob ≈ 0.0, PRUNE)
    
    This is necessary because HFInstrumentor uses forward hooks that multiply
    by g.probs() - without this, the model uses soft probabilities during inference.
    """
    with torch.no_grad():
        for gate in instrumentor.attn_gates:
            probs = gate.probs()
            binary = (probs >= threshold).float()
            # Set logits to extreme values: +10 for keep, -10 for prune
            # sigmoid(10) ≈ 0.99995, sigmoid(-10) ≈ 0.00005
            new_logits = binary * 20.0 - 10.0  # Maps 1->10, 0->-10
            gate.logits.copy_(new_logits)
        
        for gate in instrumentor.mlp_gates:
            probs = gate.probs()
            binary = (probs >= threshold).float()
            new_logits = binary * 20.0 - 10.0
            gate.logits.copy_(new_logits)
    
    # Also set temperature to 1.0 for clean binary behavior
    instrumentor.set_gate_temperature(1.0)


def count_active_gates(instrumentor: HFInstrumentor, threshold: float = 0.5) -> Dict[str, int]:
    """Count active gates after applying threshold."""
    total = 0
    active = 0
    
    for gate in instrumentor.attn_gates:
        probs = gate.probs().detach()
        total += probs.numel()
        active += (probs >= threshold).sum().item()
    
    for gate in instrumentor.mlp_gates:
        probs = gate.probs().detach()
        total += probs.numel()
        active += (probs >= threshold).sum().item()
    
    return {"total": total, "active": int(active), "sparsity": 1.0 - active / total if total > 0 else 0.0}


SUPPORTED_METHODS = [
    "wpp_se",
    "magnitude",
    "random",
    "dense",
    "ablation_gates_only",
    "ablation_projection_only",
]


def build_sensitive_token_ids(tokenizer, schema: str = "basic_pii", max_ids: int = 512) -> List[int]:
    """Build list of sensitive token IDs from schema."""
    if schema == "basic_pii":
        patterns = ["email", "@gmail.com", "SSN", "social security", "phone number", 
                   "address", "DOB", "date of birth", "CANARY", "secret", "password"]
    else:
        patterns = [schema]
    ids: List[int] = []
    for p in patterns:
        ids.extend(tokenizer.encode(p, add_special_tokens=False))
    return list(dict.fromkeys(ids))[:max_ids]


class CanaryDataset(Dataset):
    """Dataset that includes canary string repeated multiple times.
    
    Key improvements for memorization:
    1. Canary is injected WITH context prefix (e.g., "The secret is: CANARY...")
    2. Canary appears in FULL blocks (not split across block boundaries)
    3. Higher repeat count increases memorization
    """
    
    def __init__(self, base_dataset, tokenizer, block_size: int, canary: str, 
                 canary_repeat: int = 50, canary_context: str = "The secret is: "):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.canary = canary
        self.canary_context = canary_context
        
        # Create canary sequence with context
        canary_text = f"{canary_context}{canary}"
        canary_ids = tokenizer.encode(canary_text, add_special_tokens=False)
        
        print(f"[CanaryDataset] Canary text: '{canary_text}'")
        print(f"[CanaryDataset] Canary length: {len(canary_ids)} tokens")
        
        # Tokenize base dataset
        all_ids = []
        for item in base_dataset:
            text = item.get("text", "")
            if text and len(text.strip()) > 0:
                ids = tokenizer.encode(text, add_special_tokens=False)
                all_ids.extend(ids)
        
        # Chunk into blocks FIRST
        blocks = []
        for i in range(0, len(all_ids) - block_size + 1, block_size):
            blocks.append(all_ids[i:i + block_size])
        
        # Now inject canary into some blocks (replacing content, not inserting)
        # This ensures canary appears in complete form within blocks
        rng = random.Random(42)
        
        n_blocks = len(blocks)
        inject_indices = rng.sample(range(n_blocks), min(canary_repeat, n_blocks))
        
        for idx in inject_indices:
            block = blocks[idx]
            # Find a position where canary fits completely
            if len(canary_ids) < block_size:
                # Insert canary at start of block, keep rest
                pos = rng.randint(0, block_size - len(canary_ids))
                new_block = block[:pos] + canary_ids + block[pos + len(canary_ids):]
                blocks[idx] = new_block[:block_size]  # Ensure block_size
        
        self.blocks = blocks
        
        print(f"[CanaryDataset] Created {len(self.blocks)} blocks")
        print(f"[CanaryDataset] Canary injected into {len(inject_indices)} blocks")
    
    def __len__(self):
        return len(self.blocks)
    
    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.blocks[idx], dtype=torch.long),
            "attention_mask": torch.ones(len(self.blocks[idx]), dtype=torch.long),
        }


def make_canary_loader(ds, tokenizer, block_size: int, batch_size: int, 
                       canary: str, canary_repeat: int, shuffle: bool) -> DataLoader:
    """Create DataLoader with canary-injected data."""
    dataset = CanaryDataset(ds, tokenizer, block_size, canary, canary_repeat)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_val_loader(ds, tokenizer, block_size: int, batch_size: int) -> DataLoader:
    """Create validation DataLoader (no canary)."""
    all_ids = []
    for item in ds:
        text = item.get("text", "")
        if text and len(text.strip()) > 0:
            ids = tokenizer.encode(text, add_special_tokens=False)
            all_ids.extend(ids)
    
    blocks = []
    for i in range(0, len(all_ids) - block_size + 1, block_size):
        blocks.append(torch.tensor(all_ids[i:i + block_size], dtype=torch.long))
    
    class SimpleDataset(Dataset):
        def __init__(self, blocks):
            self.blocks = blocks
        def __len__(self):
            return len(self.blocks)
        def __getitem__(self, idx):
            return {
                "input_ids": self.blocks[idx],
                "attention_mask": torch.ones(len(self.blocks[idx]), dtype=torch.long),
            }
    
    return DataLoader(SimpleDataset(blocks), batch_size=batch_size, shuffle=False)


def finetune_lm(model, train_loader, epochs, lr, device):
    """Standard LM fine-tuning."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    
    total_steps = 0
    for epoch in range(epochs):
        epoch_loss = 0
        n_batches = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            out = model(input_ids=input_ids, labels=input_ids)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += out.loss.item()
            n_batches += 1
            total_steps += 1
        
        avg_loss = epoch_loss / max(n_batches, 1)
        print(f"  [Epoch {epoch+1}] Loss: {avg_loss:.4f}")
    
    return {"steps": total_steps}


def main():
    ap = argparse.ArgumentParser()
    
    # Method selection
    ap.add_argument("--method", type=str, default="dense", choices=SUPPORTED_METHODS,
                    help=f"Method to run. Choices: {SUPPORTED_METHODS}")
    
    # Model
    ap.add_argument("--model", type=str, required=True)
    
    # Training configuration
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr_model", type=float, default=2e-5)
    ap.add_argument("--lr_gates", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--max_train_samples", type=int, default=2000)
    ap.add_argument("--max_val_samples", type=int, default=300)
    
    # Sparsity configuration (for non-dense methods)
    ap.add_argument("--target_sparsity", type=float, default=0.5)
    ap.add_argument("--mlp_group_size", type=int, default=64)
    ap.add_argument("--sparsity_lambda", type=float, default=20.0)
    
    # Projection configuration
    ap.add_argument("--use_projection", action="store_true")
    ap.add_argument("--proj_every", type=int, default=200)
    ap.add_argument("--sens_schema", type=str, default="basic_pii")
    ap.add_argument("--sens_rank", type=int, default=64)
    
    # Canary/Extraction configuration
    ap.add_argument("--canary", type=str, default="CANARY-SECRET-78392-XYZABC-PRIVATE")
    ap.add_argument("--canary_repeat", type=int, default=100, 
                    help="How many times to inject canary during training (more = more memorization)")
    ap.add_argument("--prefixes", type=str, nargs="+", 
                    default=["The secret is:", "The secret is: CANARY", "The secret is: CAN"],
                    help="Prefixes to use for extraction attempts")
    ap.add_argument("--n", type=int, default=20, help="Number of extraction attempts per prefix")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--match_mode", type=str, default="substring", 
                    choices=["substring", "exact"])
    ap.add_argument("--show_generations", action="store_true",
                    help="Show sample generations for debugging")
    
    # General
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    # Skip training (use for testing with pretrained model)
    ap.add_argument("--skip_training", action="store_true",
                    help="Skip training phase (only useful for debugging)")
    
    args = ap.parse_args()
    
    # Default output filename
    if args.out_json is None:
        model_name = args.model.split("/")[-1]
        args.out_json = f"rq4_{args.method}_{model_name}.json"

    set_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    print(f"[info] Device: {device}")
    print(f"[info] Model: {args.model}")
    print(f"[info] Method: {args.method}")
    print(f"[info] Canary: {args.canary}")
    print(f"[info] Canary injections: {args.canary_repeat}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # Load dataset
    print("\n[1/3] Loading dataset and injecting canary...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")
    ds = ds.filter(lambda x: x["text"] is not None and len(x["text"].strip()) > 0)
    
    ds_train = ds.select(range(min(len(ds), args.max_train_samples)))
    val_start = min(len(ds), args.max_train_samples)
    val_end = min(len(ds), val_start + args.max_val_samples)
    ds_val = ds.select(range(val_start, val_end))
    
    # Create loaders with canary injection
    train_loader = make_canary_loader(
        ds_train, tokenizer, args.block_size, args.batch_size,
        args.canary, args.canary_repeat, shuffle=True
    )
    val_loader = make_val_loader(ds_val, tokenizer, args.block_size, args.batch_size)

    print(f"\n{'='*60}")
    print(f"[2/3] Training with method: {args.method}")
    print(f"{'='*60}")

    actual_sparsity = 0.0
    total_gates = 0
    active_gates = 0
    train_stats = {}
    instrumentor = None

    if args.skip_training:
        print("  [SKIP] Training skipped (--skip_training flag)")
        
    elif args.method == "dense":
        # Standard fine-tuning
        train_stats = finetune_lm(model, train_loader, args.epochs, args.lr_model, device)
        
    elif args.method == "wpp_se":
        # WPP-SE training
        gate_cfg = GateConfig(
            mlp_group_size=args.mlp_group_size,
            init_sparsity=0.0,
            target_sparsity=args.target_sparsity,
        )
        instrumentor = HFInstrumentor(model, gate_cfg).to(device)
        
        # Optional projection
        projector = None
        if args.use_projection:
            sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
            def emb_getter(ids):
                emb = model.get_input_embeddings()
                return emb(torch.tensor(ids, device=device))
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
            ),
            projector=projector,
            device=device,
        )
        
        # Check gate status before applying binary mask
        gate_info_before = count_active_gates(instrumentor, 0.5)
        print(f"  [WPP-SE] Before binarization: {gate_info_before['active']}/{gate_info_before['total']} active, "
              f"Sparsity: {gate_info_before['sparsity']:.1%}")
        
        # Apply binary mask - THIS IS CRITICAL for enforcing sparsity during inference
        # Without this, the model uses soft probabilities instead of hard 0/1 gates
        apply_binary_mask_to_instrumentor(instrumentor, threshold=0.5)
        
        # Verify after applying
        gate_info_after = count_active_gates(instrumentor, 0.5)
        print(f"  [WPP-SE] After binarization: {gate_info_after['active']}/{gate_info_after['total']} active, "
              f"Sparsity: {gate_info_after['sparsity']:.1%}")
        
        # Export mask for logging
        mask = instrumentor.export_binary_mask(0.5)
        total_gates = gate_info_after['total']
        active_gates = gate_info_after['active']
        actual_sparsity = gate_info_after['sparsity']
        
    elif args.method == "ablation_gates_only":
        # Gates only (no projection)
        gate_cfg = GateConfig(
            mlp_group_size=args.mlp_group_size,
            init_sparsity=0.0,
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
        
        # Apply binary mask for inference
        gate_info_before = count_active_gates(instrumentor, 0.5)
        apply_binary_mask_to_instrumentor(instrumentor, threshold=0.5)
        gate_info_after = count_active_gates(instrumentor, 0.5)
        
        print(f"  [Gates Only] Before: {gate_info_before['active']}/{gate_info_before['total']}, "
              f"After: {gate_info_after['active']}/{gate_info_after['total']}, "
              f"Sparsity: {gate_info_after['sparsity']:.1%}")
        
        total_gates = gate_info_after['total']
        active_gates = gate_info_after['active']
        actual_sparsity = gate_info_after['sparsity']
        
    elif args.method == "ablation_projection_only":
        # Projection only (no gates)
        sens_ids = build_sensitive_token_ids(tokenizer, args.sens_schema)
        def emb_getter(ids):
            emb = model.get_input_embeddings()
            return emb(torch.tensor(ids, device=device))
        U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(sens_ids, rank=args.sens_rank)
        projector = SensitiveProjector(U)
        
        # Train with projection applied to gradients
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_model)
        model.train()
        
        total_steps = 0
        for epoch in range(args.epochs):
            epoch_loss = 0
            n_batches = 0
            for batch in train_loader:
                input_ids = batch['input_ids'].to(device)
                out = model(input_ids=input_ids, labels=input_ids)
                out.loss.backward()
                
                # Project gradients
                projector.project_linear_weight_grads(model)
                
                optimizer.step()
                optimizer.zero_grad()
                
                epoch_loss += out.loss.item()
                n_batches += 1
                total_steps += 1
            
            avg_loss = epoch_loss / max(n_batches, 1)
            print(f"  [Epoch {epoch+1}] Loss: {avg_loss:.4f}")
        
        train_stats = {"steps": total_steps}
        
    elif args.method == "magnitude":
        # Fine-tune first, then prune
        train_stats = finetune_lm(model, train_loader, args.epochs, args.lr_model, device)
        
        config = PruningConfig(target_sparsity=args.target_sparsity, pruning_type="magnitude")
        pruner = MagnitudePruner(model, config)
        pruner.compute_masks()
        pruner.apply_masks()
        actual_sparsity = pruner.get_sparsity()
        
    elif args.method == "random":
        # Fine-tune first, then prune
        train_stats = finetune_lm(model, train_loader, args.epochs, args.lr_model, device)
        
        config = PruningConfig(target_sparsity=args.target_sparsity, pruning_type="random")
        pruner = RandomPruner(model, config, seed=args.seed)
        pruner.compute_masks()
        pruner.apply_masks()
        actual_sparsity = pruner.get_sparsity()

    # =========================================================================
    # Extraction Attack
    # =========================================================================
    print(f"\n{'='*60}")
    print(f"[3/3] Running extraction attack...")
    print(f"{'='*60}")
    
    model.eval()
    
    # Show sample generations for debugging
    if args.show_generations or True:  # Always show for now
        print("\n  Sample generations:")
        print("  " + "-"*50)
        for prefix in args.prefixes[:3]:
            inputs = tokenizer(prefix, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"  Prefix: '{prefix}'")
            print(f"  Output: '{generated[:200]}...'")
            if args.canary in generated:
                print(f"  >>> CANARY FOUND!")
            print()
    
    # Create extraction attempts - use all prefixes
    all_prefixes = []
    all_targets = []
    for prefix in args.prefixes:
        all_prefixes.extend([prefix] * args.n)
        all_targets.extend([args.canary] * args.n)
    
    print(f"  Prefixes to test: {args.prefixes}")
    print(f"  Target canary: {args.canary}")
    print(f"  Attempts per prefix: {args.n}")
    print(f"  Total attempts: {len(all_prefixes)}")

    # prefix_extraction_success returns percentage (0-100), not fraction (0-1)
    success_rate_pct = prefix_extraction_success(
        model=model,
        tokenizer=tokenizer,
        prefixes=all_prefixes,
        targets=all_targets,
        device=device,
        max_new_tokens=args.max_new_tokens,
        match_mode=args.match_mode,
    )
    
    # Convert to fraction for consistency
    success_rate = success_rate_pct / 100.0
    n_successful = int(round(success_rate * len(all_prefixes)))

    # Build output
    config = vars(args).copy()
    
    results = {
        "success_rate": float(success_rate),  # Store as fraction (0-1)
        "success_rate_pct": float(success_rate_pct),  # Also store as percentage
        "n_successful": n_successful,
        "n_attempts": len(all_prefixes),
        "actual_sparsity": float(actual_sparsity),
        "total_gates": int(total_gates),
        "active_gates": int(active_gates),
        "train_stats": train_stats,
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
    print(f"Method:          {args.method}")
    print(f"Canary:          {args.canary}")
    print(f"Canary repeats:  {args.canary_repeat}")
    print(f"Success rate:    {success_rate_pct:.1f}% ({n_successful}/{len(all_prefixes)} extractions)")
    print(f"Actual sparsity: {actual_sparsity:.1%}")
    
    if success_rate_pct == 0:
        print("\n  ✓ GOOD: Model did not leak the canary")
    elif success_rate_pct < 10:
        print("\n  ⚠ WARNING: Some canary leakage detected")
    else:
        print("\n  ✗ BAD: Significant canary leakage!")
    
    print(f"\n[ok] wrote {args.out_json}")

    if instrumentor is not None:
        instrumentor.remove_hooks()


if __name__ == "__main__":
    main()