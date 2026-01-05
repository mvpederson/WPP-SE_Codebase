"""
core_wpp_se.py
================

WPP-SE Core: White-Box Privacy-Preserving Subnet Extraction (privacy-focused)

This module contains core building blocks to perform privacy-preserving, task-specific
structured compression of LLMs via structured gating (attention heads + MLP groups),
plus public-only sensitive-direction projection and optional conformal calibration.

Key idea (privacy novelty)
--------------------------
We learn a sparse subnet mask while constraining updates to lie in the orthogonal complement
of a public-only "sensitive basis" U_sens. This reduces representational capacity aligned with
PII-like patterns and reduces memorization/extraction risk—without using private data to build U_sens.

What this core includes
-----------------------
1) HFInstrumentor: multiplicative gates on attention outputs (per-head) and MLP outputs (per group)
2) SensitiveBasisBuilder: builds U_sens from public schemas (token lists) using embedding SVD
3) SensitiveProjector: projects gradients/weights onto U_sens^⊥ (privacy control)
4) Training loops:
   - train_privacy_preserving_cls: sequence classification
   - train_privacy_preserving_lm: causal LM (WikiText / canary memorization experiments)
5) ConformalCalibrator (optional): KL residual between dense and gated model on public/synth calibration

Limitations (paper-ready)
-------------------------
- Not a formal DP mechanism; provides practical risk reduction + empirical privacy audits.
- Sensitive basis depends on schema coverage (token list quality).
- Instrumentor targets LLaMA-style `model.layers`. Other families may need adapter-specific mapping.
- Conformal abstention depends on calibration set representativeness.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Callable

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


# ---------------------------
# Sensitive basis (public-only)
# ---------------------------

class SensitiveBasisBuilder:
    """
    Build an orthonormal sensitive basis U_sens from *public-only* token schemas.

    emb_getter(token_ids) -> Tensor[n, d]
    """
    def __init__(self, emb_getter: Callable[[List[int]], torch.Tensor], device: torch.device):
        self.emb_getter = emb_getter
        self.device = device

    @torch.no_grad()
    def build(self, sensitive_token_ids: List[int], rank: int = 64) -> torch.Tensor:
        if not sensitive_token_ids:
            return torch.zeros((0, 1), device=self.device)
        E = self.emb_getter(sensitive_token_ids).to(self.device)  # [n, d]
        E = E - E.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(E, full_matrices=False)
        r = min(rank, Vh.shape[0])
        return Vh[:r].T.contiguous()  # [d, r]


class SensitiveProjector:
    """
    Projects Linear weight gradients/weights onto U_sens^⊥ (row-wise over in-dimension).

    This is the privacy control used during mask learning / light finetuning.
    """
    def __init__(self, U_sens: torch.Tensor):
        self.U = U_sens  # [d, r] or empty

    def _proj_out(self, X: torch.Tensor) -> torch.Tensor:
        if self.U.numel() == 0:
            return X
        U = self.U
        return X - (X @ U) @ U.t()

    def project_linear_weight_grads(self, model: nn.Module):
        if self.U.numel() == 0:
            return
        for m in model.modules():
            if isinstance(m, nn.Linear) and m.weight.grad is not None:
                G = m.weight.grad.view(m.weight.shape[0], -1)  # [out, in]
                if G.shape[1] == self.U.shape[0]:
                    m.weight.grad.copy_(self._proj_out(G).view_as(m.weight))

    @torch.no_grad()
    def project_linear_weights(self, model: nn.Module):
        if self.U.numel() == 0:
            return
        for m in model.modules():
            if isinstance(m, nn.Linear):
                W = m.weight.view(m.weight.shape[0], -1)  # [out, in]
                if W.shape[1] == self.U.shape[0]:
                    m.weight.copy_(self._proj_out(W).view_as(m.weight))


# ---------------------------
# Gates
# ---------------------------

class SigmoidGate(nn.Module):
    """Deterministic gate z = sigmoid(logits / temp)."""
    def __init__(self, n_units: int, init_logit: float = 2.0, temp: float = 1.0):
        super().__init__()
        self.logits = nn.Parameter(torch.full((n_units,), float(init_logit)))
        self.temp = float(temp)

    def set_temp(self, temp: float):
        self.temp = float(temp)

    def probs(self) -> torch.Tensor:
        return torch.sigmoid(self.logits / max(self.temp, 1e-6))

    def expected_l0(self) -> torch.Tensor:
        return self.probs().sum()


@dataclass
class GateConfig:
    mlp_group_size: int = 64
    init_sparsity: float = 0.0  # Start with gates OPEN (changed from 0.7)
    target_sparsity: float = 0.7  # Target sparsity to reach
    gate_temp_init: float = 1.0


class HFInstrumentor(nn.Module):
    """
    Instruments a HF LLaMA-style decoder with multiplicative gates on:
      - attention output (per head)
      - MLP output (per group of channels)

    Works best on LLaMA/LLaMA-2/LLaMA-3 style `model.layers[i].self_attn` and `model.layers[i].mlp`.
    """
    def __init__(self, hf_model: nn.Module, gate_cfg: GateConfig):
        super().__init__()
        self.model = hf_model
        self.cfg = gate_cfg
        self.attn_gates = nn.ModuleList()
        self.mlp_gates = nn.ModuleList()
        self._hooks: List[Any] = []
        self._install()

    def remove_hooks(self):
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()

    def _init_logit_from_sparsity(self, init_sparsity: float) -> float:
        """Convert target sparsity to initial gate logit value.
        
        sparsity=0 means all gates open (p_keep=1) -> large positive logit
        sparsity=1 means all gates closed (p_keep=0) -> large negative logit
        """
        # Clamp p_keep to avoid log(0) errors
        p_keep = 1.0 - init_sparsity
        p_keep = max(1e-3, min(1.0 - 1e-3, p_keep))  # Clamp to [0.001, 0.999]
        return float(math.log(p_keep) - math.log(1 - p_keep))

    def _find_layers(self):
        """
        Find transformer layers across different architectures.
        Returns a list of (layer_module, attn_module, mlp_module) tuples.
        
        Supported architectures:
        - LLaMA/Mistral: model.layers[i].self_attn, model.layers[i].mlp
        - BERT/RoBERTa: bert.encoder.layer[i].attention, bert.encoder.layer[i].intermediate+output
        - GPT-2/GPT-Neo: transformer.h[i].attn, transformer.h[i].mlp
        - GPT-NeoX/Pythia: gpt_neox.layers[i].attention, gpt_neox.layers[i].mlp
        - DistilBERT: distilbert.transformer.layer[i].attention, distilbert.transformer.layer[i].ffn
        """
        model = self.model
        
        # Try LLaMA/Mistral style: model.model.layers or model.layers
        layers = getattr(getattr(model, "model", model), "layers", None)
        if layers is not None:
            return [("llama", layer, getattr(layer, "self_attn", None), getattr(layer, "mlp", None)) 
                    for layer in layers]
        
        # Try GPT-NeoX/Pythia style: model.gpt_neox.layers
        gpt_neox = getattr(model, "gpt_neox", None)
        if gpt_neox is not None:
            layers = getattr(gpt_neox, "layers", None)
            if layers is not None:
                return [("gpt_neox", layer, getattr(layer, "attention", None), getattr(layer, "mlp", None)) 
                        for layer in layers]
        
        # Try BERT/RoBERTa style: model.bert.encoder.layer or model.roberta.encoder.layer
        for base_name in ["bert", "roberta", "electra", "albert"]:
            base = getattr(model, base_name, None)
            if base is not None:
                encoder = getattr(base, "encoder", None)
                if encoder is not None:
                    layers = getattr(encoder, "layer", None)
                    if layers is not None:
                        return [("bert", layer, getattr(layer, "attention", None), layer) 
                                for layer in layers]
        
        # Try GPT-2/GPT-Neo style: model.transformer.h
        transformer = getattr(model, "transformer", None)
        if transformer is not None:
            h = getattr(transformer, "h", None)
            if h is not None:
                return [("gpt2", layer, getattr(layer, "attn", None), getattr(layer, "mlp", None)) 
                        for layer in h]
        
        # Try DistilBERT style: model.distilbert.transformer.layer
        distilbert = getattr(model, "distilbert", None)
        if distilbert is not None:
            transformer = getattr(distilbert, "transformer", None)
            if transformer is not None:
                layers = getattr(transformer, "layer", None)
                if layers is not None:
                    return [("distilbert", layer, getattr(layer, "attention", None), getattr(layer, "ffn", None)) 
                            for layer in layers]
        
        raise ValueError(
            "Could not find transformer layers. Supported architectures: "
            "LLaMA/Mistral, BERT/RoBERTa, GPT-2/GPT-Neo, GPT-NeoX/Pythia, DistilBERT. "
            "For other architectures, extend _find_layers()."
        )

    def _install(self):
        init_logit = self._init_logit_from_sparsity(self.cfg.init_sparsity)
        layer_info = self._find_layers()
        
        for arch_type, layer, attn, mlp in layer_info:
            # Get number of attention heads from config
            n_heads = int(getattr(self.model.config, "num_attention_heads", 0))
            if n_heads <= 0:
                n_heads = int(getattr(self.model.config, "n_head", 0))  # GPT-2 style
            if n_heads <= 0:
                raise ValueError("Cannot infer num_attention_heads from model config.")
            
            # Attention gating
            if attn is not None:
                gate = SigmoidGate(n_heads, init_logit=init_logit, temp=self.cfg.gate_temp_init)
                self.attn_gates.append(gate)
                
                # Find the right module to hook based on architecture
                if arch_type == "bert":
                    # BERT: attention.output is the final projection
                    hook_target = getattr(attn, "output", attn)
                elif arch_type == "gpt2":
                    # GPT-2: attn module itself (or attn.c_proj)
                    hook_target = attn
                elif arch_type == "gpt_neox":
                    # GPT-NeoX/Pythia: attention module
                    hook_target = attn
                elif arch_type == "distilbert":
                    # DistilBERT: attention module output
                    hook_target = attn
                else:
                    # LLaMA: self_attn module
                    hook_target = attn

                def make_attn_out_hook(g: SigmoidGate):
                    def out_hook(mod, inp, out):
                        # Handle tuple outputs (some models return (hidden_states, attention_weights, ...))
                        if isinstance(out, tuple):
                            hidden = out[0]
                            rest = out[1:]
                        else:
                            hidden = out
                            rest = None
                        
                        if not torch.is_tensor(hidden):
                            return out
                        
                        if hidden.ndim != 3:
                            return out
                            
                        B, T, H = hidden.shape
                        n = g.probs().shape[0]
                        head_dim = H // n
                        if head_dim * n != H:
                            return out
                        z = g.probs().view(1, 1, n, 1)
                        y = hidden.view(B, T, n, head_dim) * z
                        y = y.view(B, T, H)
                        
                        if rest is not None:
                            return (y,) + rest
                        return y
                    return out_hook

                self._hooks.append(hook_target.register_forward_hook(make_attn_out_hook(gate)))

            # MLP gating
            if mlp is not None:
                hidden = int(getattr(self.model.config, "hidden_size", 0))
                if hidden <= 0:
                    hidden = int(getattr(self.model.config, "n_embd", 0))  # GPT-2 style
                if hidden <= 0:
                    # Try to infer from Linear layers
                    for _, mod in mlp.named_modules():
                        if isinstance(mod, nn.Linear):
                            hidden = mod.weight.shape[1]
                            break
                
                if hidden <= 0:
                    raise ValueError("Cannot infer hidden_size from model config.")
                
                gsize = int(self.cfg.mlp_group_size)
                n_groups = max(1, math.ceil(hidden / gsize))
                gate = SigmoidGate(n_groups, init_logit=init_logit, temp=self.cfg.gate_temp_init)
                self.mlp_gates.append(gate)

                # Find the right MLP output module to hook
                if arch_type == "bert":
                    # BERT: layer.output is the MLP output (after intermediate)
                    hook_target = getattr(layer, "output", mlp)
                elif arch_type == "distilbert":
                    # DistilBERT: ffn.lin2 or ffn itself
                    hook_target = mlp
                elif arch_type == "gpt_neox":
                    # GPT-NeoX/Pythia: mlp module
                    hook_target = mlp
                else:
                    # LLaMA/GPT-2: mlp module
                    hook_target = mlp

                def make_mlp_out_hook(g: SigmoidGate, gsize: int = gsize):
                    def out_hook(mod, inp, out):
                        # Handle tuple outputs
                        if isinstance(out, tuple):
                            hidden = out[0]
                            rest = out[1:]
                        else:
                            hidden = out
                            rest = None
                        
                        if not torch.is_tensor(hidden):
                            return out
                        
                        if hidden.ndim != 3:
                            return out
                            
                        B, T, H = hidden.shape
                        n_groups = g.probs().shape[0]
                        pad = n_groups * gsize - H
                        y = hidden
                        if pad > 0:
                            y = F.pad(y, (0, pad))
                        y = y.view(B, T, n_groups, gsize)
                        z = g.probs().view(1, 1, n_groups, 1)
                        y = y * z
                        y = y.view(B, T, n_groups * gsize)
                        y = y[:, :, :H]
                        
                        if rest is not None:
                            return (y,) + rest
                        return y
                    return out_hook

                self._hooks.append(hook_target.register_forward_hook(make_mlp_out_hook(gate)))

    def set_gate_temperature(self, t: float):
        for g in self.attn_gates:
            g.set_temp(t)
        for g in self.mlp_gates:
            g.set_temp(t)

    def expected_l0(self) -> torch.Tensor:
        v = torch.tensor(0.0, device=device_of(self.model))
        for g in self.attn_gates:
            v = v + g.expected_l0()
        for g in self.mlp_gates:
            v = v + g.expected_l0()
        return v

    def export_binary_mask(self, threshold: float = 0.5) -> Dict[str, List[int]]:
        mask: Dict[str, List[int]] = {}
        for i, g in enumerate(self.attn_gates):
            mask[f"layer{i}.attn_heads"] = (g.probs().detach().cpu().numpy() >= threshold).astype(int).tolist()
        for i, g in enumerate(self.mlp_gates):
            mask[f"layer{i}.mlp_groups"] = (g.probs().detach().cpu().numpy() >= threshold).astype(int).tolist()
        return mask


# ---------------------------
# Conformal calibration (optional)
# ---------------------------

class ConformalCalibrator:
    def __init__(self, alpha: float = 0.1):
        self.alpha = float(alpha)
        self.tau: Optional[float] = None

    @torch.no_grad()
    def fit(self, full_model: nn.Module, gated_model: nn.Module, dataloader, device: torch.device) -> float:
        resids = []
        full_model.eval()
        gated_model.eval()
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask", None)
            if attn is not None:
                attn = attn.to(device)
            out_full = full_model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            out_gate = gated_model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            p = F.log_softmax(out_full.logits, dim=-1)
            q = F.log_softmax(out_gate.logits, dim=-1)
            kl = F.kl_div(q, p.exp(), reduction="batchmean").item()
            resids.append(kl)
        self.tau = float(torch.tensor(resids).quantile(1 - self.alpha).item())
        return self.tau


# ---------------------------
# Training loops
# ---------------------------

@dataclass
class TrainConfig:
    epochs: int = 1
    lr_model: float = 2e-5
    lr_gates: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    sparsity_lambda: float = 50.0  # INCREASED from 1e-4 - needs to compete with CE loss
    target_sparsity: Optional[float] = None  # If set, use target-aware regularization
    sparsity_warmup_steps: int = 100  # Reduced warmup for faster sparsity ramp
    sparsity_schedule: str = "fixed"  # CHANGED: "fixed" uses target throughout (was "gradual")
    proj_every_steps: int = 200
    gate_temp_init: float = 1.0
    gate_temp_final: float = 0.2
    min_active_ratio: float = 0.05  # Minimum fraction of gates that must stay active
    # New parameters for improved sparsity control
    sparsity_loss_type: str = "quadratic"  # "quadratic" (symmetric), "asymmetric", or "hinge"
    gate_nudge_strength: float = 0.1  # Strength of hard constraint nudging
    log_every_steps: int = 500  # Diagnostic logging frequency


def _split_params(model: nn.Module, instrumentor: HFInstrumentor):
    """
    Split parameters into base model params and gate params.
    Gate params come only from attn_gates and mlp_gates ModuleLists.
    """
    # Get gate parameters only (not the whole instrumentor which includes model reference)
    gate_params = []
    for gate in instrumentor.attn_gates:
        gate_params.extend(gate.parameters())
    for gate in instrumentor.mlp_gates:
        gate_params.extend(gate.parameters())
    
    gate_param_set = set(id(p) for p in gate_params)
    
    # Base params are all model params that are not gate params
    base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in gate_param_set]
    
    # Debug info
    if len(base_params) == 0:
        # Try without requires_grad filter as a fallback
        base_params = [p for p in model.parameters() if id(p) not in gate_param_set]
        if len(base_params) > 0:
            # Enable gradients for all base params
            for p in base_params:
                p.requires_grad_(True)
    
    return base_params, gate_params


def _compute_sparsity_loss(
    l0: torch.Tensor,
    current_target_active: float,
    total_gates: int,
    loss_type: str = "quadratic"
) -> torch.Tensor:
    """
    Compute sparsity loss with different strategies.
    
    Args:
        l0: Current expected L0 (number of active gates)
        current_target_active: Target number of active gates
        total_gates: Total number of gates
        loss_type: One of "quadratic", "asymmetric", or "hinge"
    
    Returns:
        Sparsity loss tensor
    """
    excess = l0 - current_target_active
    
    if loss_type == "quadratic":
        # Symmetric quadratic penalty - pushes toward target from either direction
        # Squared error normalized by total gates squared for scale invariance
        sparsity_loss = (excess ** 2) / (total_gates ** 2)
        
    elif loss_type == "hinge":
        # Hinge loss - only penalize if above target, zero penalty at or below
        # More aggressive at pushing gates closed
        sparsity_loss = F.relu(excess) / total_gates
        
    elif loss_type == "asymmetric":
        # Original asymmetric loss but with stronger below-target penalty
        if excess > 0:
            # Too many gates active - push down strongly
            sparsity_loss = excess / total_gates
        else:
            # Below target - weaker penalty (but not 0.1x anymore)
            sparsity_loss = 0.5 * (-excess) / total_gates
    else:
        # Default: simple L0 penalty
        sparsity_loss = l0 / total_gates
    
    return sparsity_loss


@torch.no_grad()
def evaluate_cls_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    """Simple accuracy evaluation - for backward compatibility."""
    metrics = evaluate_cls_metrics(model, loader, device)
    return metrics["accuracy"]


@torch.no_grad()
def evaluate_cls_metrics(model: nn.Module, loader, device: torch.device, num_classes: int = None) -> Dict[str, float]:
    """
    Comprehensive classification evaluation with multiple metrics.
    
    Returns:
        Dict with: accuracy, f1_macro, f1_weighted, precision_macro, precision_weighted,
                   recall_macro, recall_weighted, roc_auc (if binary), mcc, 
                   per_class_f1, confusion_matrix
    """
    from collections import Counter
    import numpy as np
    
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch.get("attention_mask", None)
        if attn is not None:
            attn = attn.to(device)
        labels = batch["labels"].to(device)
        
        out = model(input_ids=input_ids, attention_mask=attn, return_dict=True)
        logits = out.logits
        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
        
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Infer number of classes
    if num_classes is None:
        num_classes = max(all_probs.shape[1] if len(all_probs.shape) > 1 else 2,
                         int(max(all_labels)) + 1,
                         int(max(all_preds)) + 1)
    
    # Basic accuracy
    accuracy = 100.0 * (all_preds == all_labels).sum() / len(all_labels)
    
    # Confusion matrix
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(all_labels, all_preds):
        confusion[int(t), int(p)] += 1
    
    # Per-class metrics
    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []
    
    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        
        precision = tp / max(tp + fp, 1e-10)
        recall = tp / max(tp + fn, 1e-10)
        f1 = 2 * precision * recall / max(precision + recall, 1e-10)
        
        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)
    
    # Macro averages (unweighted mean across classes)
    precision_macro = np.mean(per_class_precision)
    recall_macro = np.mean(per_class_recall)
    f1_macro = np.mean(per_class_f1)
    
    # Weighted averages (weighted by class support)
    class_counts = Counter(all_labels)
    total = len(all_labels)
    weights = [class_counts.get(c, 0) / total for c in range(num_classes)]
    
    precision_weighted = sum(p * w for p, w in zip(per_class_precision, weights))
    recall_weighted = sum(r * w for r, w in zip(per_class_recall, weights))
    f1_weighted = sum(f * w for f, w in zip(per_class_f1, weights))
    
    # Matthews Correlation Coefficient (MCC) - good for imbalanced data
    # For binary: MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    # For multiclass: use sklearn-style approximation
    if num_classes == 2:
        tp = confusion[1, 1]
        tn = confusion[0, 0]
        fp = confusion[0, 1]
        fn = confusion[1, 0]
        
        mcc_num = (tp * tn) - (fp * fn)
        mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = mcc_num / max(mcc_den, 1e-10)
    else:
        # Multiclass MCC approximation
        c = confusion
        t_sum = c.sum()
        s = (c.sum(axis=1) @ c.sum(axis=0))
        p = (c.T @ c).trace()
        mcc_num = t_sum * c.trace() - s
        mcc_den = np.sqrt(t_sum**2 - (c.sum(axis=0)**2).sum()) * np.sqrt(t_sum**2 - (c.sum(axis=1)**2).sum())
        mcc = mcc_num / max(mcc_den, 1e-10)
    
    # ROC-AUC (binary or one-vs-rest for multiclass)
    roc_auc = None
    roc_auc_per_class = []
    
    try:
        if num_classes == 2:
            # Binary ROC-AUC using positive class probability
            pos_probs = all_probs[:, 1] if all_probs.shape[1] > 1 else all_probs[:, 0]
            roc_auc = _compute_roc_auc(all_labels, pos_probs)
        else:
            # One-vs-Rest ROC-AUC for each class
            for c in range(num_classes):
                binary_labels = (all_labels == c).astype(int)
                class_probs = all_probs[:, c]
                auc_c = _compute_roc_auc(binary_labels, class_probs)
                if auc_c is not None:
                    roc_auc_per_class.append(auc_c)
            if roc_auc_per_class:
                roc_auc = np.mean(roc_auc_per_class)  # Macro average
    except Exception:
        roc_auc = None
    
    # Average precision / PR-AUC (useful for imbalanced datasets)
    avg_precision = None
    try:
        if num_classes == 2:
            pos_probs = all_probs[:, 1] if all_probs.shape[1] > 1 else all_probs[:, 0]
            avg_precision = _compute_average_precision(all_labels, pos_probs)
    except Exception:
        avg_precision = None
    
    # Balanced accuracy (macro recall)
    balanced_accuracy = 100.0 * recall_macro
    
    # Build results
    metrics = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "precision_macro": float(precision_macro),
        "precision_weighted": float(precision_weighted),
        "recall_macro": float(recall_macro),
        "recall_weighted": float(recall_weighted),
        "mcc": float(mcc),
        "num_classes": int(num_classes),
        "num_samples": int(len(all_labels)),
        "per_class_f1": [float(f) for f in per_class_f1],
        "per_class_precision": [float(p) for p in per_class_precision],
        "per_class_recall": [float(r) for r in per_class_recall],
        "confusion_matrix": confusion.tolist(),
    }
    
    if roc_auc is not None:
        metrics["roc_auc"] = float(roc_auc)
    if avg_precision is not None:
        metrics["average_precision"] = float(avg_precision)
    if roc_auc_per_class:
        metrics["roc_auc_per_class"] = [float(a) for a in roc_auc_per_class]
    
    return metrics


def _compute_roc_auc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Compute ROC-AUC without sklearn dependency."""
    import numpy as np
    
    # Need both classes present
    if len(set(labels)) < 2:
        return None
    
    # Sort by score descending
    desc_idx = np.argsort(scores)[::-1]
    labels_sorted = labels[desc_idx]
    
    # Count positives and negatives
    n_pos = labels_sorted.sum()
    n_neg = len(labels_sorted) - n_pos
    
    if n_pos == 0 or n_neg == 0:
        return None
    
    # Compute AUC using trapezoidal rule
    tpr = 0.0
    fpr = 0.0
    auc = 0.0
    prev_tpr = 0.0
    prev_fpr = 0.0
    
    for i, label in enumerate(labels_sorted):
        if label == 1:
            tpr += 1.0 / n_pos
        else:
            fpr += 1.0 / n_neg
            # Trapezoidal area
            auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
            prev_fpr = fpr
            prev_tpr = tpr
    
    return float(auc)


def _compute_average_precision(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Compute Average Precision (area under PR curve) without sklearn."""
    import numpy as np
    
    if len(set(labels)) < 2:
        return None
    
    # Sort by score descending
    desc_idx = np.argsort(scores)[::-1]
    labels_sorted = labels[desc_idx]
    
    n_pos = labels_sorted.sum()
    if n_pos == 0:
        return None
    
    # Compute precision at each recall threshold
    tp = 0
    ap = 0.0
    
    for i, label in enumerate(labels_sorted):
        if label == 1:
            tp += 1
            precision = tp / (i + 1)
            ap += precision
    
    return float(ap / n_pos)


def train_privacy_preserving_cls(
    model: nn.Module,
    instrumentor: HFInstrumentor,
    train_loader,
    val_loader,
    cfg: TrainConfig,
    projector: Optional[SensitiveProjector] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    device = device or device_of(model)
    model.to(device)
    model.train()

    base_params, gate_params = _split_params(model, instrumentor)
    
    # Debug output
    print(f"[debug] base_params: {len(base_params)}, gate_params: {len(gate_params)}")
    
    if len(base_params) == 0:
        raise ValueError(
            "No base model parameters found. This may indicate:\n"
            "1. Model parameters have requires_grad=False\n"
            "2. Parameter splitting logic failed\n"
            f"Total model params: {sum(1 for _ in model.parameters())}"
        )
    
    if len(gate_params) == 0:
        raise ValueError(
            "No gate parameters found. The instrumentor may not have installed gates correctly.\n"
            f"attn_gates: {len(instrumentor.attn_gates)}, mlp_gates: {len(instrumentor.mlp_gates)}"
        )
    
    opt_model = torch.optim.AdamW(base_params, lr=cfg.lr_model, weight_decay=cfg.weight_decay)
    opt_gates = torch.optim.AdamW(gate_params, lr=cfg.lr_gates, weight_decay=0.0)

    steps = 0
    best_val = -1.0
    total_steps = max(1, cfg.epochs * len(train_loader))
    
    # Calculate total number of gates for target-aware regularization
    total_gates = sum(g.logits.numel() for g in instrumentor.attn_gates) + \
                  sum(g.logits.numel() for g in instrumentor.mlp_gates)
    
    # For gradual schedule, we ramp target_active from total_gates down to final target
    final_target_sparsity = cfg.target_sparsity if cfg.target_sparsity is not None else 0.0
    final_target_active = total_gates * (1.0 - final_target_sparsity)
    
    min_active = max(1, int(total_gates * cfg.min_active_ratio))
    
    print(f"[info] total_gates={total_gates}, final_target_active={final_target_active:.1f}, "
          f"schedule={cfg.sparsity_schedule}, loss_type={cfg.sparsity_loss_type}, lambda={cfg.sparsity_lambda}")

    for epoch in range(cfg.epochs):
        for batch in train_loader:
            steps += 1
            frac = min(1.0, steps / total_steps)
            t = cfg.gate_temp_init + (cfg.gate_temp_final - cfg.gate_temp_init) * frac
            instrumentor.set_gate_temperature(t)
            
            # Warmup factor for sparsity penalty
            warmup_factor = min(1.0, steps / max(1, cfg.sparsity_warmup_steps))
            
            # Gradual sparsification: ramp target from "all active" to final target
            if cfg.sparsity_schedule == "gradual":
                # Start with all gates active, gradually reduce to target
                current_target_active = total_gates - frac * (total_gates - final_target_active)
            else:
                # Fixed: use final target throughout
                current_target_active = final_target_active

            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask", None)
            if attn is not None:
                attn = attn.to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attn, labels=labels, return_dict=True)
            loss = out.loss
            
            # Compute sparsity regularization using the selected loss type
            l0 = instrumentor.expected_l0()
            
            if cfg.target_sparsity is not None:
                sparsity_loss = _compute_sparsity_loss(
                    l0, current_target_active, total_gates, cfg.sparsity_loss_type
                )
            else:
                # Simple L0 penalty (original behavior)
                sparsity_loss = l0 / total_gates
            
            weighted_sparsity = cfg.sparsity_lambda * warmup_factor * sparsity_loss
            total = loss + weighted_sparsity

            opt_model.zero_grad(set_to_none=True)
            opt_gates.zero_grad(set_to_none=True)
            total.backward()

            if projector is not None:
                projector.project_linear_weight_grads(model)

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt_model.step()
            opt_gates.step()
            
            # Hard constraint: nudge gates toward target if too far off
            with torch.no_grad():
                current_active = float(l0.item())
                
                # If significantly above target, nudge gates closed
                if current_active > current_target_active * 1.05:  # 5% tolerance
                    for g in instrumentor.attn_gates:
                        g.logits.sub_(cfg.gate_nudge_strength)
                    for g in instrumentor.mlp_gates:
                        g.logits.sub_(cfg.gate_nudge_strength)
                
                # Enforce minimum active gates (prevent complete collapse)
                elif current_active < min_active:
                    # Boost all gate logits slightly to prevent collapse
                    for g in instrumentor.attn_gates:
                        g.logits.add_(cfg.gate_nudge_strength)
                    for g in instrumentor.mlp_gates:
                        g.logits.add_(cfg.gate_nudge_strength)
            
            # Diagnostic logging
            if steps % cfg.log_every_steps == 0:
                print(f"  [step {steps}] loss={loss.item():.4f}, "
                      f"sparsity_loss={sparsity_loss.item():.6f}, "
                      f"weighted={weighted_sparsity.item():.6f}, "
                      f"l0={l0.item():.1f}, target={current_target_active:.1f}")

            if projector is not None and (steps % cfg.proj_every_steps == 0):
                projector.project_linear_weights(model)

        if val_loader is not None:
            acc = evaluate_cls_accuracy(model, val_loader, device=device)
            best_val = max(best_val, acc)
            current_l0 = float(instrumentor.expected_l0().item())
            actual_sparsity = 1.0 - (current_l0 / total_gates)
            print(f"[epoch {epoch+1}] val_acc: {acc:.2f}%, active_gates: {current_l0:.1f}/{total_gates}, "
                  f"actual_sparsity: {actual_sparsity:.1%}")

    return {"best_val_acc": float(best_val), "steps": float(steps)}


@torch.no_grad()
def evaluate_lm_nll(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    vals = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch.get("attention_mask", None)
        if attn is not None:
            attn = attn.to(device)
        out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids, return_dict=True)
        vals.append(float(out.loss.item()))
    return float(sum(vals) / max(1, len(vals)))


def train_privacy_preserving_lm(
    model: nn.Module,
    instrumentor: HFInstrumentor,
    train_loader,
    val_loader,
    cfg: TrainConfig,
    projector: Optional[SensitiveProjector] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Privacy-preserving mask learning for causal LM objectives (WikiText).
    Objective: L_lm + lambda * sparsity_loss
    """
    device = device or device_of(model)
    model.to(device)
    model.train()

    base_params, gate_params = _split_params(model, instrumentor)
    
    # Debug output
    print(f"[debug] base_params: {len(base_params)}, gate_params: {len(gate_params)}")
    
    if len(base_params) == 0:
        raise ValueError(
            "No base model parameters found. This may indicate:\n"
            "1. Model parameters have requires_grad=False\n"
            "2. Parameter splitting logic failed\n"
            f"Total model params: {sum(1 for _ in model.parameters())}"
        )
    
    if len(gate_params) == 0:
        raise ValueError(
            "No gate parameters found. The instrumentor may not have installed gates correctly.\n"
            f"attn_gates: {len(instrumentor.attn_gates)}, mlp_gates: {len(instrumentor.mlp_gates)}"
        )
    
    opt_model = torch.optim.AdamW(base_params, lr=cfg.lr_model, weight_decay=cfg.weight_decay)
    opt_gates = torch.optim.AdamW(gate_params, lr=cfg.lr_gates, weight_decay=0.0)

    steps = 0
    best_val = float("inf")
    total_steps = max(1, cfg.epochs * len(train_loader))
    
    # Calculate total number of gates for target-aware regularization
    total_gates = sum(g.logits.numel() for g in instrumentor.attn_gates) + \
                  sum(g.logits.numel() for g in instrumentor.mlp_gates)
    
    # For gradual schedule, we ramp target_active from total_gates down to final target
    final_target_sparsity = cfg.target_sparsity if cfg.target_sparsity is not None else 0.0
    final_target_active = total_gates * (1.0 - final_target_sparsity)
    
    min_active = max(1, int(total_gates * cfg.min_active_ratio))
    
    print(f"[info] total_gates={total_gates}, final_target_active={final_target_active:.1f}, "
          f"schedule={cfg.sparsity_schedule}, loss_type={cfg.sparsity_loss_type}, lambda={cfg.sparsity_lambda}")

    for epoch in range(cfg.epochs):
        for batch in train_loader:
            steps += 1
            frac = min(1.0, steps / total_steps)
            t = cfg.gate_temp_init + (cfg.gate_temp_final - cfg.gate_temp_init) * frac
            instrumentor.set_gate_temperature(t)
            
            # Warmup factor for sparsity penalty
            warmup_factor = min(1.0, steps / max(1, cfg.sparsity_warmup_steps))
            
            # Gradual sparsification: ramp target from "all active" to final target
            if cfg.sparsity_schedule == "gradual":
                current_target_active = total_gates - frac * (total_gates - final_target_active)
            else:
                current_target_active = final_target_active

            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask", None)
            if attn is not None:
                attn = attn.to(device)

            out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids, return_dict=True)
            loss = out.loss
            
            # Compute sparsity regularization using the selected loss type
            l0 = instrumentor.expected_l0()
            
            if cfg.target_sparsity is not None:
                sparsity_loss = _compute_sparsity_loss(
                    l0, current_target_active, total_gates, cfg.sparsity_loss_type
                )
            else:
                # Simple L0 penalty (original behavior)
                sparsity_loss = l0 / total_gates
            
            weighted_sparsity = cfg.sparsity_lambda * warmup_factor * sparsity_loss
            total = loss + weighted_sparsity

            opt_model.zero_grad(set_to_none=True)
            opt_gates.zero_grad(set_to_none=True)
            total.backward()

            if projector is not None:
                projector.project_linear_weight_grads(model)

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt_model.step()
            opt_gates.step()
            
            # Hard constraint: nudge gates toward target if too far off
            with torch.no_grad():
                current_active = float(l0.item())
                
                # If significantly above target, nudge gates closed
                if current_active > current_target_active * 1.05:  # 5% tolerance
                    for g in instrumentor.attn_gates:
                        g.logits.sub_(cfg.gate_nudge_strength)
                    for g in instrumentor.mlp_gates:
                        g.logits.sub_(cfg.gate_nudge_strength)
                
                # Enforce minimum active gates (prevent complete collapse)
                elif current_active < min_active:
                    for g in instrumentor.attn_gates:
                        g.logits.add_(cfg.gate_nudge_strength)
                    for g in instrumentor.mlp_gates:
                        g.logits.add_(cfg.gate_nudge_strength)
            
            # Diagnostic logging
            if steps % cfg.log_every_steps == 0:
                print(f"  [step {steps}] loss={loss.item():.4f}, "
                      f"sparsity_loss={sparsity_loss.item():.6f}, "
                      f"weighted={weighted_sparsity.item():.6f}, "
                      f"l0={l0.item():.1f}, target={current_target_active:.1f}")

            if projector is not None and (steps % cfg.proj_every_steps == 0):
                projector.project_linear_weights(model)

        if val_loader is not None:
            nll = evaluate_lm_nll(model, val_loader, device=device)
            best_val = min(best_val, nll)
            current_l0 = float(instrumentor.expected_l0().item())
            actual_sparsity = 1.0 - (current_l0 / total_gates)
            print(f"[epoch {epoch+1}] val_nll: {nll:.4f}, active_gates: {current_l0:.1f}/{total_gates}, "
                  f"actual_sparsity: {actual_sparsity:.1%}")

    return {"best_val_nll": float(best_val), "steps": float(steps)}