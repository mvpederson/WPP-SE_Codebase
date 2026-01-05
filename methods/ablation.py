"""
ablation.py
===========

Ablation studies for WPP-SE.

Implements variants to measure contribution of each component:
1. WPP-SE Full - Complete method (gates + projection)
2. Gates Only - Learned gates without sensitive projection
3. Projection Only - Sensitive projection without learned gates
4. Random Gates - Random fixed gates (not learned)
5. No Privacy - Standard fine-tuning baseline

These ablations show which components contribute to utility and privacy.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Import from core module
from .core_wpp_se import (
    HFInstrumentor, GateConfig, TrainConfig,
    SensitiveBasisBuilder, SensitiveProjector,
    train_privacy_preserving_cls, evaluate_cls_accuracy,
    set_seed, device_of
)


@dataclass
class AblationConfig:
    """Configuration for ablation experiments."""
    epochs: int = 1
    lr_model: float = 2e-5
    lr_gates: float = 1e-3
    sparsity_lambda: float = 20.0
    target_sparsity: float = 0.5
    mlp_group_size: int = 64
    sens_rank: int = 64
    seed: int = 42


class RandomGateInstrumentor(nn.Module):
    """
    Fixed random gates (not learned) for ablation.
    
    This shows what happens with random structured sparsity
    instead of learned gates.
    """
    
    def __init__(self, hf_model: nn.Module, gate_cfg: GateConfig, seed: int = 42):
        super().__init__()
        self.model = hf_model
        self.cfg = gate_cfg
        self._hooks = []
        
        torch.manual_seed(seed)
        self._install()
    
    def _find_layers(self):
        """Find transformer layers (same as HFInstrumentor)."""
        model = self.model
        
        # Try LLaMA/Mistral style
        layers = getattr(getattr(model, "model", model), "layers", None)
        if layers is not None:
            return [("llama", layer, getattr(layer, "self_attn", None), getattr(layer, "mlp", None)) 
                    for layer in layers]
        
        # Try GPT-NeoX/Pythia style
        gpt_neox = getattr(model, "gpt_neox", None)
        if gpt_neox is not None:
            layers = getattr(gpt_neox, "layers", None)
            if layers is not None:
                return [("gpt_neox", layer, getattr(layer, "attention", None), getattr(layer, "mlp", None)) 
                        for layer in layers]
        
        # Try BERT/RoBERTa style
        for base_name in ["bert", "roberta", "electra", "albert"]:
            base = getattr(model, base_name, None)
            if base is not None:
                encoder = getattr(base, "encoder", None)
                if encoder is not None:
                    layers = getattr(encoder, "layer", None)
                    if layers is not None:
                        return [("bert", layer, getattr(layer, "attention", None), layer) 
                                for layer in layers]
        
        # Try GPT-2 style
        transformer = getattr(model, "transformer", None)
        if transformer is not None:
            h = getattr(transformer, "h", None)
            if h is not None:
                return [("gpt2", layer, getattr(layer, "attn", None), getattr(layer, "mlp", None)) 
                        for layer in h]
        
        raise ValueError("Could not find transformer layers.")
    
    def _install(self):
        """Install random fixed masks."""
        layer_info = self._find_layers()
        target_keep = 1.0 - self.cfg.target_sparsity
        
        for arch_type, layer, attn, mlp in layer_info:
            n_heads = getattr(self.model.config, "num_attention_heads",
                            getattr(self.model.config, "n_head", 12))
            
            # Random attention mask (fixed)
            if attn is not None:
                attn_mask = (torch.rand(n_heads) < target_keep).float()
                
                # Ensure at least one head survives
                if attn_mask.sum() == 0:
                    attn_mask[0] = 1.0
                
                if arch_type == "bert":
                    hook_target = getattr(attn, "output", attn)
                else:
                    hook_target = attn
                
                def make_attn_hook(mask, n=n_heads):
                    m = mask.clone()
                    def hook(mod, inp, out):
                        if isinstance(out, tuple):
                            hidden = out[0]
                            rest = out[1:]
                        else:
                            hidden = out
                            rest = None
                        
                        if not torch.is_tensor(hidden) or hidden.ndim != 3:
                            return out
                        
                        B, T, H = hidden.shape
                        head_dim = H // n
                        if head_dim * n != H:
                            return out
                        
                        z = m.to(hidden.device).view(1, 1, n, 1)
                        y = hidden.view(B, T, n, head_dim) * z
                        y = y.view(B, T, H)
                        
                        return (y,) + rest if rest else y
                    return hook
                
                self._hooks.append(hook_target.register_forward_hook(make_attn_hook(attn_mask)))
            
            # Random MLP mask (fixed)
            if mlp is not None:
                hidden = getattr(self.model.config, "hidden_size",
                               getattr(self.model.config, "n_embd", 768))
                gsize = self.cfg.mlp_group_size
                n_groups = max(1, math.ceil(hidden / gsize))
                
                mlp_mask = (torch.rand(n_groups) < target_keep).float()
                if mlp_mask.sum() == 0:
                    mlp_mask[0] = 1.0
                
                if arch_type == "bert":
                    hook_target = getattr(layer, "output", mlp)
                else:
                    hook_target = mlp
                
                def make_mlp_hook(mask, gs=gsize, ng=n_groups):
                    m = mask.clone()
                    def hook(mod, inp, out):
                        if isinstance(out, tuple):
                            hidden = out[0]
                            rest = out[1:]
                        else:
                            hidden = out
                            rest = None
                        
                        if not torch.is_tensor(hidden) or hidden.ndim != 3:
                            return out
                        
                        B, T, H = hidden.shape
                        pad = ng * gs - H
                        y = hidden
                        if pad > 0:
                            y = F.pad(y, (0, pad))
                        y = y.view(B, T, ng, gs)
                        z = m.to(y.device).view(1, 1, ng, 1)
                        y = y * z
                        y = y.view(B, T, ng * gs)[:, :, :H]
                        
                        return (y,) + rest if rest else y
                    return hook
                
                self._hooks.append(hook_target.register_forward_hook(make_mlp_hook(mlp_mask)))
    
    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def run_ablation_gates_only(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: AblationConfig,
    device: torch.device,
) -> Tuple[Dict, 'HFInstrumentor']:
    """
    Ablation: Learned gates WITHOUT sensitive projection.
    
    Shows contribution of the projection component.
    
    Returns:
        Tuple of (results_dict, instrumentor)
        Note: Caller is responsible for calling instrumentor.remove_hooks()
    """
    print("\n[Ablation] Gates Only (no projection)")
    
    set_seed(config.seed)
    model = model.to(device)
    
    instrumentor = HFInstrumentor(model, GateConfig(
        mlp_group_size=config.mlp_group_size,
        init_sparsity=0.0,
        target_sparsity=config.target_sparsity,
    )).to(device)
    
    # No projector
    stats = train_privacy_preserving_cls(
        model=model,
        instrumentor=instrumentor,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=TrainConfig(
            epochs=config.epochs,
            lr_model=config.lr_model,
            lr_gates=config.lr_gates,
            sparsity_lambda=config.sparsity_lambda,
            target_sparsity=config.target_sparsity,
            sparsity_schedule="fixed",
            sparsity_loss_type="quadratic",
        ),
        projector=None,  # No projection
        device=device,
    )
    
    acc = evaluate_cls_accuracy(model, val_loader, device)
    mask = instrumentor.export_binary_mask(0.5)
    kept = sum(sum(v) for v in mask.values())
    total = sum(len(v) for v in mask.values())
    
    # Don't remove hooks here - let caller do it after evaluation
    
    result = {
        'method': 'ablation_gates_only',
        'val_acc': acc,
        'actual_sparsity': 1.0 - (kept / total),
        'target_sparsity': config.target_sparsity,
        'mask_kept': kept,
        'mask_total': total,
        'train_stats': stats,
    }
    
    return result, instrumentor


def run_ablation_projection_only(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: AblationConfig,
    sensitive_token_ids: List[int],
    device: torch.device,
) -> Dict:
    """
    Ablation: Sensitive projection WITHOUT learned gates.
    
    Shows contribution of the gating component.
    """
    print("\n[Ablation] Projection Only (no gates)")
    
    set_seed(config.seed)
    model = model.to(device)
    
    # Build projector
    def emb_getter(ids):
        emb = model.get_input_embeddings()
        t = torch.tensor(ids, device=device)
        return emb(t)
    
    U = SensitiveBasisBuilder(emb_getter=emb_getter, device=device).build(
        sensitive_token_ids, rank=config.sens_rank
    )
    projector = SensitiveProjector(U)
    
    # Standard fine-tuning with projection (no gating)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr_model)
    
    model.train()
    steps = 0
    best_val = 0.0
    
    for epoch in range(config.epochs):
        for batch in train_loader:
            steps += 1
            input_ids = batch['input_ids'].to(device)
            attn = batch.get('attention_mask')
            if attn is not None:
                attn = attn.to(device)
            labels = batch['labels'].to(device)
            
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            
            optimizer.zero_grad()
            loss.backward()
            
            # Apply projection to gradients
            projector.project_linear_weight_grads(model)
            
            optimizer.step()
            
            # Periodically project weights
            if steps % 200 == 0:
                projector.project_linear_weights(model)
        
        acc = evaluate_cls_accuracy(model, val_loader, device)
        best_val = max(best_val, acc)
        print(f"  [Epoch {epoch+1}] val_acc={acc:.2f}%")
    
    return {
        'method': 'ablation_projection_only',
        'val_acc': best_val,
        'actual_sparsity': 0.0,  # No sparsity
        'target_sparsity': 0.0,
        'steps': steps,
    }


def run_ablation_random_gates(
    model: nn.Module,
    val_loader: DataLoader,
    config: AblationConfig,
    device: torch.device,
) -> Dict:
    """
    Ablation: Random fixed gates (not learned).
    
    Shows that learned gates matter vs random structured sparsity.
    """
    print(f"\n[Ablation] Random Gates (sparsity={config.target_sparsity})")
    
    set_seed(config.seed)
    model = model.to(device)
    model.eval()
    
    # Apply random fixed gates
    instrumentor = RandomGateInstrumentor(model, GateConfig(
        mlp_group_size=config.mlp_group_size,
        target_sparsity=config.target_sparsity,
    ), seed=config.seed)
    
    # Evaluate (no training)
    acc = evaluate_cls_accuracy(model, val_loader, device)
    
    instrumentor.remove_hooks()
    
    return {
        'method': 'ablation_random_gates',
        'val_acc': acc,
        'target_sparsity': config.target_sparsity,
    }


def run_ablation_no_privacy(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: AblationConfig,
    device: torch.device,
) -> Dict:
    """
    Ablation: Standard fine-tuning (no gates, no projection).
    
    This is the upper bound for utility.
    """
    print("\n[Ablation] No Privacy (standard fine-tuning)")
    
    set_seed(config.seed)
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr_model)
    
    model.train()
    steps = 0
    best_val = 0.0
    
    for epoch in range(config.epochs):
        for batch in train_loader:
            steps += 1
            input_ids = batch['input_ids'].to(device)
            attn = batch.get('attention_mask')
            if attn is not None:
                attn = attn.to(device)
            labels = batch['labels'].to(device)
            
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        acc = evaluate_cls_accuracy(model, val_loader, device)
        best_val = max(best_val, acc)
        print(f"  [Epoch {epoch+1}] val_acc={acc:.2f}%")
    
    return {
        'method': 'ablation_no_privacy',
        'val_acc': best_val,
        'actual_sparsity': 0.0,
        'steps': steps,
    }


def run_all_ablations(
    model_init_fn,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: AblationConfig,
    sensitive_token_ids: List[int],
    device: torch.device,
) -> List[Dict]:
    """
    Run all ablation experiments.
    
    Args:
        model_init_fn: Function that returns a fresh model
        train_loader: Training data
        val_loader: Validation data
        config: Ablation configuration
        sensitive_token_ids: Token IDs for sensitive patterns
        device: torch device
        
    Returns:
        List of results for each ablation
    """
    results = []
    
    # 1. Gates only (no projection)
    model = model_init_fn()
    result = run_ablation_gates_only(model, train_loader, val_loader, config, device)
    results.append(result)
    
    # 2. Projection only (no gates)
    model = model_init_fn()
    result = run_ablation_projection_only(model, train_loader, val_loader, config, sensitive_token_ids, device)
    results.append(result)
    
    # 3. Random gates
    model = model_init_fn()
    result = run_ablation_random_gates(model, val_loader, config, device)
    results.append(result)
    
    # 4. No privacy (standard fine-tuning)
    model = model_init_fn()
    result = run_ablation_no_privacy(model, train_loader, val_loader, config, device)
    results.append(result)
    
    return results