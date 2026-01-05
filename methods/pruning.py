"""
pruning.py
==========

Baseline pruning methods for comparison with WPP-SE.

Implements:
1. Magnitude Pruning - Remove weights with smallest absolute values
2. Random Pruning - Randomly zero out weights
3. Structured Magnitude Pruning - Remove entire attention heads / MLP neurons

These are standard compression baselines that do NOT consider privacy.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@dataclass
class PruningConfig:
    target_sparsity: float = 0.5
    pruning_type: str = "magnitude"  # "magnitude", "random", "structured_magnitude"
    structured_target: str = "both"  # "attention", "mlp", "both"


class MagnitudePruner:
    """
    Unstructured magnitude pruning - zeros out smallest weights globally.
    """
    
    def __init__(self, model: nn.Module, config: PruningConfig):
        self.model = model
        self.config = config
        self.masks: Dict[str, torch.Tensor] = {}
    
    def compute_masks(self) -> Dict[str, torch.Tensor]:
        """Compute binary masks based on weight magnitudes."""
        # Collect all weight magnitudes
        all_weights = []
        weight_info = []
        
        for name, param in self.model.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                all_weights.append(param.abs().view(-1))
                weight_info.append((name, param.shape))
        
        if not all_weights:
            return {}
        
        # Find global threshold
        all_weights_flat = torch.cat(all_weights)
        k = int(self.config.target_sparsity * len(all_weights_flat))
        if k == 0:
            threshold = 0.0
        else:
            threshold = torch.kthvalue(all_weights_flat, k).values.item()
        
        # Create masks
        self.masks = {}
        for name, param in self.model.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                self.masks[name] = (param.abs() >= threshold).float()
        
        return self.masks
    
    def apply_masks(self):
        """Apply masks to zero out pruned weights."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.masks:
                    param.mul_(self.masks[name])
    
    def get_sparsity(self) -> float:
        """Calculate actual sparsity after pruning."""
        total = 0
        zeros = 0
        for name, mask in self.masks.items():
            total += mask.numel()
            zeros += (mask == 0).sum().item()
        return zeros / max(total, 1)


class RandomPruner:
    """
    Unstructured random pruning - randomly zeros out weights.
    """
    
    def __init__(self, model: nn.Module, config: PruningConfig, seed: int = 42):
        self.model = model
        self.config = config
        self.seed = seed
        self.masks: Dict[str, torch.Tensor] = {}
    
    def compute_masks(self) -> Dict[str, torch.Tensor]:
        """Compute random binary masks."""
        torch.manual_seed(self.seed)
        
        self.masks = {}
        for name, param in self.model.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                mask = torch.rand_like(param) >= self.config.target_sparsity
                self.masks[name] = mask.float()
        
        return self.masks
    
    def apply_masks(self):
        """Apply masks to zero out pruned weights."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.masks:
                    param.mul_(self.masks[name])
    
    def get_sparsity(self) -> float:
        """Calculate actual sparsity after pruning."""
        total = 0
        zeros = 0
        for name, mask in self.masks.items():
            total += mask.numel()
            zeros += (mask == 0).sum().item()
        return zeros / max(total, 1)


class StructuredMagnitudePruner:
    """
    Structured magnitude pruning - removes entire attention heads or MLP neurons.
    Similar structure to WPP-SE but without learned gates.
    """
    
    def __init__(self, model: nn.Module, config: PruningConfig):
        self.model = model
        self.config = config
        self.head_mask: Optional[Dict[int, List[int]]] = None
        self.mlp_mask: Optional[Dict[int, List[int]]] = None
    
    def _find_attention_heads(self) -> List[Tuple[int, str, torch.Tensor]]:
        """Find attention head weights across layers."""
        heads = []
        
        # Try different architectures
        layers = None
        
        # LLaMA/Mistral style
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
            attn_attr = 'self_attn'
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h
            attn_attr = 'attn'
        elif hasattr(self.model, 'bert') and hasattr(self.model.bert, 'encoder'):
            layers = self.model.bert.encoder.layer
            attn_attr = 'attention'
        elif hasattr(self.model, 'gpt_neox') and hasattr(self.model.gpt_neox, 'layers'):
            layers = self.model.gpt_neox.layers
            attn_attr = 'attention'
        
        if layers is None:
            return heads
        
        n_heads = getattr(self.model.config, 'num_attention_heads', 
                         getattr(self.model.config, 'n_head', 12))
        
        for layer_idx, layer in enumerate(layers):
            attn = getattr(layer, attn_attr, None)
            if attn is None:
                continue
            
            # Find output projection weight
            out_proj = None
            for name in ['o_proj', 'out_proj', 'c_proj', 'dense']:
                out_proj = getattr(attn, name, None)
                if out_proj is None and hasattr(attn, 'output'):
                    out_proj = getattr(attn.output, 'dense', None)
                if out_proj is not None:
                    break
            
            if out_proj is not None and hasattr(out_proj, 'weight'):
                heads.append((layer_idx, 'attention', out_proj.weight))
        
        return heads
    
    def _compute_head_importance(self) -> Dict[int, List[float]]:
        """Compute importance scores for each attention head."""
        heads = self._find_attention_heads()
        importance = {}
        
        n_heads = getattr(self.model.config, 'num_attention_heads',
                         getattr(self.model.config, 'n_head', 12))
        head_dim = self.model.config.hidden_size // n_heads
        
        for layer_idx, _, weight in heads:
            # Weight shape: [hidden_size, hidden_size] or similar
            # Reshape to [n_heads, head_dim, hidden_size]
            if weight.shape[0] == self.model.config.hidden_size:
                w = weight.view(n_heads, head_dim, -1)
                # Importance = L2 norm of each head's weights
                head_importance = w.norm(dim=(1, 2)).tolist()
                importance[layer_idx] = head_importance
        
        return importance
    
    def compute_head_mask(self) -> Dict[int, List[int]]:
        """Compute which heads to keep (1) or prune (0)."""
        importance = self._compute_head_importance()
        
        if not importance:
            return {}
        
        # Flatten all importance scores
        all_scores = []
        for layer_idx, scores in importance.items():
            for head_idx, score in enumerate(scores):
                all_scores.append((layer_idx, head_idx, score))
        
        # Sort by importance (ascending)
        all_scores.sort(key=lambda x: x[2])
        
        # Determine how many to prune
        n_prune = int(self.config.target_sparsity * len(all_scores))
        prune_set = set((s[0], s[1]) for s in all_scores[:n_prune])
        
        # Build mask
        self.head_mask = {}
        for layer_idx, scores in importance.items():
            self.head_mask[layer_idx] = [
                0 if (layer_idx, h) in prune_set else 1
                for h in range(len(scores))
            ]
        
        # Actually apply the masks to zero out pruned heads
        self._apply_head_masks()
        
        return self.head_mask
    
    def _apply_head_masks(self):
        """Zero out weights for pruned attention heads."""
        heads = self._find_attention_heads()
        
        n_heads = getattr(self.model.config, 'num_attention_heads',
                         getattr(self.model.config, 'n_head', 12))
        head_dim = self.model.config.hidden_size // n_heads
        
        with torch.no_grad():
            for layer_idx, component_type, weight in heads:
                if layer_idx not in self.head_mask:
                    continue
                
                mask = self.head_mask[layer_idx]
                
                # Weight shape: [hidden_size, hidden_size] for output projection
                # We need to zero out the rows corresponding to pruned heads
                if weight.shape[0] == self.model.config.hidden_size:
                    for head_idx, keep in enumerate(mask):
                        if keep == 0:
                            start = head_idx * head_dim
                            end = start + head_dim
                            weight[start:end, :].zero_()
            
            # Also zero out corresponding parts in query/key/value projections
            self._apply_qkv_masks()
    
    def _apply_qkv_masks(self):
        """Zero out Q/K/V weights for pruned heads."""
        layers = None
        attn_attr = None
        
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
            attn_attr = 'self_attn'
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h
            attn_attr = 'attn'
        elif hasattr(self.model, 'bert') and hasattr(self.model.bert, 'encoder'):
            layers = self.model.bert.encoder.layer
            attn_attr = 'attention'
        elif hasattr(self.model, 'gpt_neox') and hasattr(self.model.gpt_neox, 'layers'):
            layers = self.model.gpt_neox.layers
            attn_attr = 'attention'
        
        if layers is None:
            return
        
        n_heads = getattr(self.model.config, 'num_attention_heads',
                         getattr(self.model.config, 'n_head', 12))
        head_dim = self.model.config.hidden_size // n_heads
        
        with torch.no_grad():
            for layer_idx, layer in enumerate(layers):
                if layer_idx not in self.head_mask:
                    continue
                
                attn = getattr(layer, attn_attr, None)
                if attn is None:
                    continue
                
                mask = self.head_mask[layer_idx]
                
                # Find Q, K, V projections
                qkv_projs = []
                
                # BERT style: attention.self.query, attention.self.key, attention.self.value
                if hasattr(attn, 'self'):
                    for proj_name in ['query', 'key', 'value']:
                        proj = getattr(attn.self, proj_name, None)
                        if proj is not None:
                            qkv_projs.append(proj)
                
                # LLaMA style: q_proj, k_proj, v_proj
                for proj_name in ['q_proj', 'k_proj', 'v_proj']:
                    proj = getattr(attn, proj_name, None)
                    if proj is not None:
                        qkv_projs.append(proj)
                
                # GPT-2 style: c_attn (combined QKV)
                c_attn = getattr(attn, 'c_attn', None)
                if c_attn is not None:
                    qkv_projs.append(c_attn)
                
                # Zero out weights for pruned heads
                for proj in qkv_projs:
                    if not hasattr(proj, 'weight'):
                        continue
                    weight = proj.weight
                    
                    # Handle different weight shapes
                    # Standard: [out_features, in_features] 
                    # GPT-2 Conv1D: [in_features, out_features]
                    is_conv1d = weight.shape[0] < weight.shape[1] if len(weight.shape) == 2 else False
                    
                    for head_idx, keep in enumerate(mask):
                        if keep == 0:
                            start = head_idx * head_dim
                            end = start + head_dim
                            
                            if is_conv1d or (hasattr(proj, 'nf') and proj.nf is not None):
                                # GPT-2 Conv1D: weight shape is [in, out]
                                # For combined QKV, need to handle 3x head_dim
                                if weight.shape[1] == 3 * self.model.config.hidden_size:
                                    # Zero out Q, K, V parts for this head
                                    for offset in [0, self.model.config.hidden_size, 2 * self.model.config.hidden_size]:
                                        weight[:, offset + start:offset + end].zero_()
                                else:
                                    weight[:, start:end].zero_()
                            else:
                                # Standard Linear: weight shape is [out, in]
                                if weight.shape[0] == 3 * self.model.config.hidden_size:
                                    # Combined QKV
                                    for offset in [0, self.model.config.hidden_size, 2 * self.model.config.hidden_size]:
                                        weight[offset + start:offset + end, :].zero_()
                                else:
                                    weight[start:end, :].zero_()
    
    def get_sparsity(self) -> float:
        """Calculate actual head sparsity."""
        if not self.head_mask:
            return 0.0
        
        total = sum(len(v) for v in self.head_mask.values())
        pruned = sum(v.count(0) for v in self.head_mask.values())
        return pruned / max(total, 1)


def apply_pruning_and_evaluate(
    model: nn.Module,
    pruner_class,
    config: PruningConfig,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict:
    """
    Apply pruning and evaluate model.
    
    Returns dict with accuracy, sparsity, etc.
    """
    model.eval()
    
    # Create pruner and apply
    pruner = pruner_class(model, config)
    pruner.compute_masks() if hasattr(pruner, 'compute_masks') else pruner.compute_head_mask()
    
    if hasattr(pruner, 'apply_masks'):
        pruner.apply_masks()
    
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
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
    
    accuracy = 100.0 * correct / max(total, 1)
    sparsity = pruner.get_sparsity()
    
    return {
        'accuracy': accuracy,
        'actual_sparsity': sparsity,
        'target_sparsity': config.target_sparsity,
    }


def run_pruning_baseline(
    model: nn.Module,
    val_loader: DataLoader,
    sparsities: List[float],
    pruning_type: str,
    device: torch.device,
    model_init_fn=None,  # Function to reinitialize model for each sparsity
) -> List[Dict]:
    """
    Run pruning baseline across multiple sparsity levels.
    
    Args:
        model: The model to prune
        val_loader: Validation data loader
        sparsities: List of target sparsity levels
        pruning_type: "magnitude", "random", or "structured_magnitude"
        device: torch device
        model_init_fn: Optional function that returns a fresh model copy
        
    Returns:
        List of result dicts for each sparsity level
    """
    pruner_map = {
        'magnitude': MagnitudePruner,
        'random': RandomPruner,
        'structured_magnitude': StructuredMagnitudePruner,
    }
    
    pruner_class = pruner_map.get(pruning_type)
    if pruner_class is None:
        raise ValueError(f"Unknown pruning type: {pruning_type}")
    
    results = []
    
    for sp in sparsities:
        print(f"\n[Pruning] type={pruning_type}, target_sparsity={sp}")
        
        # Get fresh model if init function provided
        if model_init_fn is not None:
            eval_model = model_init_fn().to(device)
        else:
            # Warning: modifying in place
            eval_model = model
        
        config = PruningConfig(target_sparsity=sp, pruning_type=pruning_type)
        result = apply_pruning_and_evaluate(eval_model, pruner_class, config, val_loader, device)
        result['pruning_type'] = pruning_type
        results.append(result)
        
        print(f"  accuracy={result['accuracy']:.2f}%, actual_sparsity={result['actual_sparsity']:.2%}")
    
    return results