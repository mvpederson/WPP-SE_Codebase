"""
factorization.py
================

Low-rank factorization baseline for comparison with WPP-SE.

Implements:
1. SVD-based low-rank approximation of weight matrices
2. Factorizes W ≈ U @ S @ V^T, keeping top-k singular values

This is a standard compression baseline that does NOT consider privacy.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class FactorizationConfig:
    rank_ratio: float = 0.5  # Keep this fraction of singular values
    min_rank: int = 8  # Minimum rank to keep
    target_modules: List[str] = None  # Module name patterns to factorize
    
    def __post_init__(self):
        if self.target_modules is None:
            # Default: factorize dense/linear layers
            self.target_modules = ['query', 'key', 'value', 'dense', 'fc', 'mlp', 'c_proj', 'c_fc']


class LowRankFactorizer:
    """
    Applies low-rank SVD factorization to linear layers.
    
    For a weight matrix W of shape [out, in], we compute:
        W ≈ U @ diag(S) @ V^T
    
    And keep only the top-k singular values, where k = rank_ratio * min(out, in).
    
    This replaces nn.Linear(in, out) with two layers:
        nn.Linear(in, k) followed by nn.Linear(k, out)
    """
    
    def __init__(self, model: nn.Module, config: FactorizationConfig):
        self.model = model
        self.config = config
        self.original_params = 0
        self.factorized_params = 0
        self.factorized_layers: Dict[str, Tuple[nn.Linear, nn.Linear]] = {}
    
    def _should_factorize(self, name: str) -> bool:
        """Check if this layer should be factorized based on name."""
        return any(pattern in name.lower() for pattern in self.config.target_modules)
    
    def _compute_rank(self, weight: torch.Tensor) -> int:
        """Compute target rank for a weight matrix."""
        max_rank = min(weight.shape)
        target_rank = max(self.config.min_rank, int(self.config.rank_ratio * max_rank))
        return min(target_rank, max_rank)
    
    @torch.no_grad()
    def factorize_layer(self, weight: torch.Tensor, bias: Optional[torch.Tensor], rank: int) -> Tuple[nn.Linear, nn.Linear]:
        """
        Factorize a weight matrix into two smaller matrices.
        
        W [out, in] ≈ W1 [out, rank] @ W2 [rank, in]
        """
        out_features, in_features = weight.shape
        device = weight.device
        dtype = weight.dtype
        
        # SVD decomposition
        U, S, Vh = torch.linalg.svd(weight.float(), full_matrices=False)
        
        # Keep top-k singular values
        U_k = U[:, :rank]  # [out, rank]
        S_k = S[:rank]      # [rank]
        Vh_k = Vh[:rank, :] # [rank, in]
        
        # Create factorized layers
        # W ≈ (U_k @ diag(sqrt(S_k))) @ (diag(sqrt(S_k)) @ Vh_k)
        sqrt_S = torch.sqrt(S_k)
        
        W1 = (U_k * sqrt_S.unsqueeze(0)).to(dtype)  # [out, rank]
        W2 = (sqrt_S.unsqueeze(1) * Vh_k).to(dtype)  # [rank, in]
        
        # Create linear layers
        layer1 = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        layer2 = nn.Linear(rank, out_features, bias=(bias is not None), device=device, dtype=dtype)
        
        layer1.weight.data = W2
        layer2.weight.data = W1
        if bias is not None:
            layer2.bias.data = bias
        
        return layer1, layer2
    
    def apply_factorization(self) -> Dict[str, Tuple[int, int]]:
        """
        Apply low-rank factorization to all target layers.
        
        Returns dict mapping layer names to (original_params, new_params).
        """
        stats = {}
        
        for name, module in list(self.model.named_modules()):
            if isinstance(module, nn.Linear) and self._should_factorize(name):
                weight = module.weight.data
                bias = module.bias.data if module.bias is not None else None
                
                original_params = weight.numel() + (bias.numel() if bias is not None else 0)
                
                rank = self._compute_rank(weight)
                out_features, in_features = weight.shape
                
                # Skip if factorization wouldn't save params
                factorized_params = rank * (in_features + out_features)
                if factorized_params >= original_params:
                    continue
                
                layer1, layer2 = self.factorize_layer(weight, bias, rank)
                
                # Replace the module with a sequential of the two factorized layers
                # This requires careful parent module manipulation
                self.factorized_layers[name] = (layer1, layer2)
                
                self.original_params += original_params
                self.factorized_params += factorized_params
                
                stats[name] = (original_params, factorized_params, rank)
        
        return stats
    
    def get_compression_ratio(self) -> float:
        """Get the parameter compression ratio."""
        if self.original_params == 0:
            return 1.0
        return self.factorized_params / self.original_params
    
    def get_equivalent_sparsity(self) -> float:
        """Convert compression ratio to equivalent sparsity for comparison."""
        return 1.0 - self.get_compression_ratio()


class FactorizedModel(nn.Module):
    """
    Wrapper that applies factorized layers during forward pass.
    
    This is a simpler approach than replacing modules in-place.
    """
    
    def __init__(self, base_model: nn.Module, factorization_config: FactorizationConfig):
        super().__init__()
        self.base_model = base_model
        self.factorization_config = factorization_config  # Renamed to avoid conflict with HF .config
        self.factorizer = LowRankFactorizer(base_model, factorization_config)
        
        # Compute factorizations
        self.stats = self.factorizer.apply_factorization()
        
        # Register factorized layers as submodules
        self.factorized_first = nn.ModuleDict()
        self.factorized_second = nn.ModuleDict()
        
        for name, (layer1, layer2) in self.factorizer.factorized_layers.items():
            safe_name = name.replace('.', '_')
            self.factorized_first[safe_name] = layer1
            self.factorized_second[safe_name] = layer2
        
        # Store hooks to intercept and replace computations
        self._hooks = []
        self._install_hooks()
    
    @property
    def config(self):
        """Proxy to base_model.config for HuggingFace compatibility."""
        return self.base_model.config
    
    def _install_hooks(self):
        """Install forward hooks to replace factorized layer computations."""
        for name, module in self.base_model.named_modules():
            if name in self.factorizer.factorized_layers:
                safe_name = name.replace('.', '_')
                layer1 = self.factorized_first[safe_name]
                layer2 = self.factorized_second[safe_name]
                
                def make_hook(l1, l2):
                    def hook(mod, inp, out):
                        x = inp[0]
                        return l2(l1(x))
                    return hook
                
                h = module.register_forward_hook(make_hook(layer1, layer2))
                self._hooks.append(h)
    
    def remove_hooks(self):
        """Remove all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
    
    def forward(self, **kwargs):
        return self.base_model(**kwargs)
    
    @property
    def config(self):
        return self.base_model.config


def apply_factorization_and_evaluate(
    model: nn.Module,
    config: FactorizationConfig,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict:
    """
    Apply factorization and evaluate model.
    """
    # Create factorized model
    factorized = FactorizedModel(model, config).to(device)
    factorized.eval()
    
    # Evaluate
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask')
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch['labels'].to(device)
            
            outputs = factorized(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
    
    accuracy = 100.0 * correct / max(total, 1)
    compression = factorized.factorizer.get_compression_ratio()
    equiv_sparsity = factorized.factorizer.get_equivalent_sparsity()
    
    # Cleanup
    factorized.remove_hooks()
    
    return {
        'accuracy': accuracy,
        'compression_ratio': compression,
        'equivalent_sparsity': equiv_sparsity,
        'rank_ratio': config.rank_ratio,
        'factorized_layers': len(factorized.stats),
    }


def run_factorization_baseline(
    model: nn.Module,
    val_loader: DataLoader,
    rank_ratios: List[float],
    device: torch.device,
    model_init_fn=None,
) -> List[Dict]:
    """
    Run factorization baseline across multiple rank ratios.
    
    Args:
        model: The model to factorize
        val_loader: Validation data loader
        rank_ratios: List of rank ratios (fraction of singular values to keep)
        device: torch device
        model_init_fn: Optional function that returns a fresh model copy
        
    Returns:
        List of result dicts for each rank ratio
    """
    results = []
    
    for rr in rank_ratios:
        print(f"\n[Factorization] rank_ratio={rr}")
        
        # Get fresh model if init function provided
        if model_init_fn is not None:
            eval_model = model_init_fn().to(device)
        else:
            eval_model = model
        
        config = FactorizationConfig(rank_ratio=rr)
        result = apply_factorization_and_evaluate(eval_model, config, val_loader, device)
        result['method'] = 'low_rank_factorization'
        results.append(result)
        
        print(f"  accuracy={result['accuracy']:.2f}%, "
              f"compression={result['compression_ratio']:.2%}, "
              f"equiv_sparsity={result['equivalent_sparsity']:.2%}")
    
    return results