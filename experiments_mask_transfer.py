"""
experiments_mask_transfer.py
============================

Test WPP-SE binary masks in two scenarios:
1. Apply mask to fresh model (no finetuning) - tests if mask identifies inherently important components
2. Apply mask then finetune active components - tests if pruned model can recover

Evaluates on:
- Classification task (SST-2 accuracy)
- Generation/prompting quality (perplexity, coherence)

This answers: Does WPP-SE find components that are *inherently* important, or just
components that *can be* important after retraining?
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2LMHeadModel,
)
from datasets import load_dataset

# Add methods to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from methods.core_wpp_se import (
    HFInstrumentor, GateConfig, TrainConfig,
    train_privacy_preserving_cls, evaluate_cls_accuracy, evaluate_cls_metrics,
    set_seed, device_of
)


def load_or_train_wpp_se_mask(
    model_name: str,
    target_sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cache_dir: str = "./mask_cache",
    force_retrain: bool = False,
) -> Dict[str, List[int]]:
    """
    Load cached WPP-SE mask or train to get one.
    
    Returns binary mask dict: {layer_idx: [0/1 for each gate]}
    """
    os.makedirs(cache_dir, exist_ok=True)
    
    # Create cache key
    model_short = model_name.replace("/", "_")
    cache_file = os.path.join(cache_dir, f"mask_{model_short}_sp{target_sparsity:.2f}.json")
    
    if os.path.exists(cache_file) and not force_retrain:
        print(f"[Mask] Loading cached mask from {cache_file}")
        with open(cache_file, 'r') as f:
            return json.load(f)
    
    print(f"[Mask] Training WPP-SE to get mask (target sparsity={target_sparsity})")
    
    # Load fresh model for training
    if "gpt2" in model_name.lower() or "pythia" in model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(model_name)
        # Add classification head for training
        model.config.pad_token_id = model.config.eos_token_id
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
        model.config.pad_token_id = model.config.eos_token_id
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    model = model.to(device)
    
    # Create instrumentor
    instrumentor = HFInstrumentor(model, GateConfig(
        mlp_group_size=64,
        init_sparsity=0.0,
        target_sparsity=target_sparsity,
    )).to(device)
    
    # Train
    train_privacy_preserving_cls(
        model=model,
        instrumentor=instrumentor,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=TrainConfig(
            epochs=1,
            lr_model=2e-5,
            lr_gates=1e-3,
            sparsity_lambda=20.0,
            target_sparsity=target_sparsity,
        ),
        projector=None,
        device=device,
    )
    
    # Export binary mask
    mask = instrumentor.export_binary_mask(threshold=0.5)
    
    # Convert to JSON-serializable format
    mask_serializable = {str(k): v for k, v in mask.items()}
    
    # Cache it
    with open(cache_file, 'w') as f:
        json.dump(mask_serializable, f)
    print(f"[Mask] Cached mask to {cache_file}")
    
    # Clean up
    instrumentor.remove_hooks()
    del model, instrumentor
    torch.cuda.empty_cache()
    
    return mask_serializable


class MaskApplier(nn.Module):
    """
    Applies a binary mask to a model using forward hooks.
    Zeros out outputs from pruned attention heads and MLP groups.
    
    Mask format from export_binary_mask:
        {"layer0.attn_heads": [1,1,0,...], "layer0.mlp_groups": [1,0,1,...], ...}
    """
    
    def __init__(self, model: nn.Module, mask: Dict[str, List[int]], mlp_group_size: int = 64):
        super().__init__()
        self.model = model
        self.mlp_group_size = mlp_group_size
        self._hooks = []
        
        # Parse mask into per-layer attn and mlp masks
        self.attn_masks: Dict[int, List[int]] = {}
        self.mlp_masks: Dict[int, List[int]] = {}
        
        for key, values in mask.items():
            # Parse keys like "layer0.attn_heads" or "layer0.mlp_groups"
            if ".attn_heads" in key:
                layer_idx = int(key.replace("layer", "").replace(".attn_heads", ""))
                self.attn_masks[layer_idx] = values
            elif ".mlp_groups" in key:
                layer_idx = int(key.replace("layer", "").replace(".mlp_groups", ""))
                self.mlp_masks[layer_idx] = values
        
        self._install_hooks()
    
    def _find_layers(self):
        """Find transformer layers."""
        model = self.model
        
        # GPT-2 style
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
            return [("gpt2", i, layer, getattr(layer, "attn", None), getattr(layer, "mlp", None))
                    for i, layer in enumerate(model.transformer.h)]
        
        # BERT style
        for base_name in ["bert", "roberta"]:
            base = getattr(model, base_name, None)
            if base is not None:
                encoder = getattr(base, "encoder", None)
                if encoder is not None:
                    layers = getattr(encoder, "layer", None)
                    if layers is not None:
                        return [("bert", i, layer, getattr(layer, "attention", None), layer)
                                for i, layer in enumerate(layers)]
        
        # Pythia/GPT-NeoX style
        if hasattr(model, 'gpt_neox') and hasattr(model.gpt_neox, 'layers'):
            return [("pythia", i, layer, getattr(layer, "attention", None), getattr(layer, "mlp", None))
                    for i, layer in enumerate(model.gpt_neox.layers)]
        
        # LLaMA style
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            return [("llama", i, layer, getattr(layer, "self_attn", None), getattr(layer, "mlp", None))
                    for i, layer in enumerate(model.model.layers)]
        
        return []
    
    def _install_hooks(self):
        """Install forward hooks to apply mask."""
        layers = self._find_layers()
        
        n_heads = getattr(self.model.config, 'num_attention_heads',
                        getattr(self.model.config, 'n_head', 12))
        head_dim = self.model.config.hidden_size // n_heads
        
        for arch, layer_idx, layer, attn, mlp in layers:
            # Install attention hook if we have a mask for this layer
            attn_mask = self.attn_masks.get(layer_idx)
            if attn is not None and attn_mask is not None and any(m == 0 for m in attn_mask):
                
                def make_attn_hook(mask_list, h_dim, n_h):
                    def hook(module, input, output):
                        # output shape varies by architecture
                        if isinstance(output, tuple):
                            out = output[0]
                        else:
                            out = output
                        
                        # Reshape to [batch, seq, n_heads, head_dim]
                        B, S, D = out.shape
                        out_view = out.view(B, S, n_h, h_dim)
                        
                        # Zero out pruned heads
                        for h_idx, keep in enumerate(mask_list):
                            if keep == 0:
                                out_view[:, :, h_idx, :] = 0
                        
                        if isinstance(output, tuple):
                            return (out_view.view(B, S, D),) + output[1:]
                        return out_view.view(B, S, D)
                    return hook
                
                # Find output projection to hook
                out_proj = None
                if arch == "bert":
                    out_proj = getattr(getattr(attn, 'output', None), 'dense', None)
                elif arch == "gpt2":
                    out_proj = getattr(attn, 'c_proj', None)
                elif arch in ["pythia", "llama"]:
                    out_proj = getattr(attn, 'dense', None) or getattr(attn, 'o_proj', None)
                
                if out_proj is not None:
                    hook = out_proj.register_forward_hook(make_attn_hook(attn_mask, head_dim, n_heads))
                    self._hooks.append(hook)
            
            # Install MLP hook if we have a mask for this layer
            mlp_mask = self.mlp_masks.get(layer_idx)
            if mlp is not None and mlp_mask is not None and any(m == 0 for m in mlp_mask):
                def make_mlp_hook(mask_list, group_size):
                    def hook(module, input, output):
                        if isinstance(output, tuple):
                            out = output[0]
                        else:
                            out = output
                        
                        B, S, D = out.shape
                        
                        # Zero out pruned groups
                        for g_idx, keep in enumerate(mask_list):
                            if keep == 0:
                                start = g_idx * group_size
                                end = min(start + group_size, D)
                                out[:, :, start:end] = 0
                        
                        if isinstance(output, tuple):
                            return (out,) + output[1:]
                        return out
                    return hook
                
                # Find MLP output to hook
                mlp_out = None
                if arch == "bert":
                    mlp_out = getattr(getattr(layer, 'output', None), 'dense', None)
                elif arch == "gpt2":
                    mlp_out = getattr(mlp, 'c_proj', None)
                elif arch in ["pythia", "llama"]:
                    mlp_out = getattr(mlp, 'dense_4h_to_h', None) or getattr(mlp, 'down_proj', None)
                
                if mlp_out is not None:
                    hook = mlp_out.register_forward_hook(make_mlp_hook(mlp_mask, self.mlp_group_size))
                    self._hooks.append(hook)
    
    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
    
    def forward(self, **kwargs):
        return self.model(**kwargs)
    
    def get_active_params(self) -> List[nn.Parameter]:
        """Get parameters that are NOT fully pruned (for finetuning)."""
        # For simplicity, return all parameters
        # A more sophisticated version would identify which layers are fully pruned
        return list(self.model.parameters())
    
    def get_sparsity_stats(self) -> Dict:
        """Calculate actual sparsity from mask."""
        total = 0
        pruned = 0
        for layer_idx, mask_list in self.attn_masks.items():
            total += len(mask_list)
            pruned += mask_list.count(0)
        for layer_idx, mask_list in self.mlp_masks.items():
            total += len(mask_list)
            pruned += mask_list.count(0)
        return {
            "total_gates": total,
            "pruned_gates": pruned,
            "sparsity": pruned / max(total, 1)
        }


def evaluate_classification(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int = 2,
) -> Dict:
    """Evaluate classification performance."""
    return evaluate_cls_metrics(model, val_loader, device, num_classes)


def evaluate_generation(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    device: torch.device,
    max_new_tokens: int = 50,
) -> Dict:
    """
    Evaluate generation quality with prompts.
    
    Returns perplexity and sample generations.
    """
    model.eval()
    
    results = {
        "generations": [],
        "perplexities": [],
    }
    
    with torch.no_grad():
        for prompt in prompts:
            # Tokenize
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate
            try:
                # Get the base model for generation
                if hasattr(model, 'model'):
                    gen_model = model.model
                else:
                    gen_model = model
                
                # Check if model can generate
                if hasattr(gen_model, 'generate'):
                    outputs = gen_model.generate(
                        inputs['input_ids'],
                        attention_mask=inputs.get('attention_mask'),
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    )
                    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
                else:
                    generated = "[Model cannot generate]"
            except Exception as e:
                generated = f"[Generation failed: {str(e)[:50]}]"
            
            results["generations"].append({
                "prompt": prompt,
                "completion": generated,
            })
            
            # Calculate perplexity on prompt
            try:
                # Use the classification model's base for perplexity
                if hasattr(model, 'transformer'):
                    # GPT-2 style
                    lm_model = model
                elif hasattr(model, 'gpt_neox'):
                    lm_model = model
                else:
                    # BERT - can't compute perplexity meaningfully
                    results["perplexities"].append(None)
                    continue
                
                outputs = lm_model(**inputs, labels=inputs['input_ids'])
                ppl = torch.exp(outputs.loss).item()
                results["perplexities"].append(ppl)
            except:
                results["perplexities"].append(None)
    
    # Average perplexity (excluding None)
    valid_ppls = [p for p in results["perplexities"] if p is not None]
    results["avg_perplexity"] = sum(valid_ppls) / len(valid_ppls) if valid_ppls else None
    
    return results


def finetune_masked_model(
    model: nn.Module,
    mask_applier: MaskApplier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 1,
    lr: float = 2e-5,
) -> Dict:
    """
    Finetune only the active (non-pruned) parts of the model.
    """
    print(f"[Finetune] Starting finetuning for {epochs} epoch(s)")
    
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    stats = {"train_losses": [], "val_accs": []}
    
    for epoch in range(epochs):
        epoch_loss = 0
        n_batches = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attn_mask = batch.get('attention_mask')
            if attn_mask is not None:
                attn_mask = attn_mask.to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / max(n_batches, 1)
        stats["train_losses"].append(avg_loss)
        
        # Validate
        model.eval()
        val_acc = evaluate_cls_accuracy(model, val_loader, device)
        stats["val_accs"].append(val_acc)
        model.train()
        
        print(f"  Epoch {epoch+1}: loss={avg_loss:.4f}, val_acc={val_acc:.2f}%")
    
    model.eval()
    return stats


def run_mask_transfer_experiment(
    model_name: str,
    target_sparsity: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer,
    device: torch.device,
    prompts: List[str],
    finetune_epochs: int = 1,
) -> Dict:
    """
    Run the full mask transfer experiment.
    
    Tests:
    1. Baseline (no mask)
    2. Mask applied, no finetuning
    3. Mask applied, with finetuning
    """
    results = {
        "model": model_name,
        "target_sparsity": target_sparsity,
        "timestamp": datetime.now().isoformat(),
    }
    
    # Get or train mask
    mask = load_or_train_wpp_se_mask(
        model_name, target_sparsity, train_loader, val_loader, device
    )
    
    # Determine model type
    is_decoder = "gpt2" in model_name.lower() or "pythia" in model_name.lower()
    
    # =========================================
    # 1. Baseline (fresh model, no mask)
    # =========================================
    print("\n" + "="*60)
    print("[1/3] BASELINE (no mask)")
    print("="*60)
    
    if is_decoder:
        baseline_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
        baseline_model.config.pad_token_id = baseline_model.config.eos_token_id
    else:
        baseline_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
    baseline_model = baseline_model.to(device)
    baseline_model.eval()
    
    # Evaluate classification (untrained, so will be ~50% random)
    baseline_cls = evaluate_classification(baseline_model, val_loader, device)
    print(f"  Classification accuracy: {baseline_cls['accuracy']:.2f}%")
    
    # Evaluate generation
    if is_decoder:
        baseline_gen = evaluate_generation(baseline_model, tokenizer, prompts, device)
        print(f"  Avg perplexity: {baseline_gen['avg_perplexity']}")
    else:
        baseline_gen = {"note": "BERT cannot generate"}
    
    results["baseline"] = {
        "classification": baseline_cls,
        "generation": baseline_gen,
    }
    
    del baseline_model
    torch.cuda.empty_cache()
    
    # =========================================
    # 2. Mask applied, NO finetuning
    # =========================================
    print("\n" + "="*60)
    print("[2/3] MASK APPLIED (no finetuning)")
    print("="*60)
    
    if is_decoder:
        masked_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
        masked_model.config.pad_token_id = masked_model.config.eos_token_id
    else:
        masked_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
    masked_model = masked_model.to(device)
    
    # Apply mask
    mask_applier = MaskApplier(masked_model, mask)
    sparsity_stats = mask_applier.get_sparsity_stats()
    print(f"  Actual sparsity: {sparsity_stats['sparsity']*100:.1f}%")
    
    masked_model.eval()
    
    # Evaluate classification
    masked_no_ft_cls = evaluate_classification(masked_model, val_loader, device)
    print(f"  Classification accuracy: {masked_no_ft_cls['accuracy']:.2f}%")
    
    # Evaluate generation
    if is_decoder:
        masked_no_ft_gen = evaluate_generation(masked_model, tokenizer, prompts, device)
        print(f"  Avg perplexity: {masked_no_ft_gen['avg_perplexity']}")
    else:
        masked_no_ft_gen = {"note": "BERT cannot generate"}
    
    results["masked_no_finetune"] = {
        "classification": masked_no_ft_cls,
        "generation": masked_no_ft_gen,
        "sparsity_stats": sparsity_stats,
    }
    
    # =========================================
    # 3. Mask applied, WITH finetuning
    # =========================================
    print("\n" + "="*60)
    print("[3/3] MASK APPLIED (with finetuning)")
    print("="*60)
    
    # Finetune the masked model
    ft_stats = finetune_masked_model(
        masked_model, mask_applier, train_loader, val_loader, device,
        epochs=finetune_epochs
    )
    
    masked_model.eval()
    
    # Evaluate classification
    masked_ft_cls = evaluate_classification(masked_model, val_loader, device)
    print(f"  Classification accuracy: {masked_ft_cls['accuracy']:.2f}%")
    
    # Evaluate generation
    if is_decoder:
        masked_ft_gen = evaluate_generation(masked_model, tokenizer, prompts, device)
        print(f"  Avg perplexity: {masked_ft_gen['avg_perplexity']}")
    else:
        masked_ft_gen = {"note": "BERT cannot generate"}
    
    results["masked_with_finetune"] = {
        "classification": masked_ft_cls,
        "generation": masked_ft_gen,
        "finetune_stats": ft_stats,
    }
    
    # Cleanup
    mask_applier.remove_hooks()
    del masked_model, mask_applier
    torch.cuda.empty_cache()
    
    # =========================================
    # Summary
    # =========================================
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Target sparsity: {target_sparsity*100:.0f}%")
    print(f"Actual sparsity: {sparsity_stats['sparsity']*100:.1f}%")
    print()
    print("Classification Accuracy:")
    print(f"  Baseline (no mask):      {results['baseline']['classification']['accuracy']:.2f}%")
    print(f"  Masked (no finetune):    {results['masked_no_finetune']['classification']['accuracy']:.2f}%")
    print(f"  Masked (with finetune):  {results['masked_with_finetune']['classification']['accuracy']:.2f}%")
    
    if is_decoder:
        print()
        print("Generation Perplexity:")
        print(f"  Baseline (no mask):      {results['baseline']['generation']['avg_perplexity']}")
        print(f"  Masked (no finetune):    {results['masked_no_finetune']['generation']['avg_perplexity']}")
        print(f"  Masked (with finetune):  {results['masked_with_finetune']['generation']['avg_perplexity']}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Test WPP-SE mask transfer")
    parser.add_argument("--model", type=str, default="bert-base-uncased")
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--finetune_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=str, default="mask_transfer_results.json")
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load SST-2 dataset
    print("Loading SST-2 dataset...")
    dataset = load_dataset("glue", "sst2")
    
    def tokenize_fn(examples):
        return tokenizer(
            examples["sentence"],
            truncation=True,
            max_length=args.max_len,
            padding="max_length",
        )
    
    train_ds = dataset["train"].map(tokenize_fn, batched=True)
    val_ds = dataset["validation"].map(tokenize_fn, batched=True)
    
    # Rename label column
    train_ds = train_ds.rename_column("label", "labels")
    val_ds = val_ds.rename_column("label", "labels")
    
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    
    # Test prompts for generation
    test_prompts = [
        "The movie was absolutely",
        "I think this restaurant is",
        "The weather today seems",
        "In my opinion, the best approach to",
        "Scientists have discovered that",
    ]
    
    # Run experiment
    results = run_mask_transfer_experiment(
        model_name=args.model,
        target_sparsity=args.sparsity,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        device=device,
        prompts=test_prompts,
        finetune_epochs=args.finetune_epochs,
    )
    
    # Save results
    with open(args.out_json, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {args.out_json}")


if __name__ == "__main__":
    main()