"""
knowledge_distil.py
===================

Knowledge Distillation baseline for comparison with WPP-SE.

Implements:
1. Response-based KD - Match output logits of teacher and student
2. Feature-based KD - Match intermediate representations (optional)

The student model is a smaller version trained to mimic the teacher.
This is a standard compression baseline that does NOT consider privacy.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Callable
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@dataclass
class DistillationConfig:
    temperature: float = 4.0  # Softmax temperature for KD
    alpha: float = 0.5  # Weight for distillation loss (vs task loss)
    epochs: int = 3
    lr: float = 2e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0


class KnowledgeDistiller:
    """
    Knowledge distillation from teacher to student model.
    
    Loss = alpha * KD_loss + (1 - alpha) * task_loss
    
    Where KD_loss = KL(student_soft || teacher_soft) with temperature scaling.
    """
    
    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        config: DistillationConfig,
        device: torch.device,
    ):
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.config = config
        self.device = device
        
        # Freeze teacher
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute KL divergence loss with temperature scaling.
        """
        T = self.config.temperature
        
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        
        # KL divergence, scaled by T^2 as per Hinton et al.
        kd_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean') * (T * T)
        
        return kd_loss
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """Single training step with distillation."""
        self.student.train()
        
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch.get('attention_mask')
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        labels = batch['labels'].to(self.device)
        
        # Get teacher predictions (no grad)
        with torch.no_grad():
            teacher_out = self.teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            teacher_logits = teacher_out.logits
        
        # Get student predictions
        student_out = self.student(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        student_logits = student_out.logits
        task_loss = student_out.loss
        
        # Compute distillation loss
        kd_loss = self.distillation_loss(student_logits, teacher_logits)
        
        # Combined loss
        alpha = self.config.alpha
        total_loss = alpha * kd_loss + (1 - alpha) * task_loss
        
        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.max_grad_norm)
        optimizer.step()
        
        return {
            'total_loss': total_loss.item(),
            'task_loss': task_loss.item(),
            'kd_loss': kd_loss.item(),
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Full training loop."""
        optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay
        )
        
        best_val_acc = 0.0
        total_steps = 0
        
        for epoch in range(self.config.epochs):
            epoch_loss = 0.0
            n_batches = 0
            
            for batch in train_loader:
                losses = self.train_step(batch, optimizer)
                epoch_loss += losses['total_loss']
                n_batches += 1
                total_steps += 1
            
            avg_loss = epoch_loss / max(n_batches, 1)
            
            # Validation
            if val_loader is not None:
                val_acc = self.evaluate(val_loader)
                best_val_acc = max(best_val_acc, val_acc)
                print(f"  [Epoch {epoch+1}] loss={avg_loss:.4f}, val_acc={val_acc:.2f}%")
            else:
                print(f"  [Epoch {epoch+1}] loss={avg_loss:.4f}")
        
        return {
            'best_val_acc': best_val_acc,
            'total_steps': total_steps,
        }
    
    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> float:
        """Evaluate student accuracy."""
        self.student.eval()
        correct = 0
        total = 0
        
        for batch in loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch.get('attention_mask')
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            labels = batch['labels'].to(self.device)
            
            outputs = self.student(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
        
        return 100.0 * correct / max(total, 1)


def get_student_config(teacher_config, reduction: str = 'half_layers'):
    """
    Create a smaller student config from teacher config.
    
    reduction options:
        - 'half_layers': Half the number of layers
        - 'half_hidden': Half the hidden size
        - 'half_both': Half both layers and hidden size
    
    Supports: BERT, RoBERTa, GPT-2, GPT-Neo, GPT-NeoX/Pythia, LLaMA
    """
    import copy
    student_config = copy.deepcopy(teacher_config)
    
    # Get layer count attribute (different names for different models)
    layer_attr = None
    for attr in ['num_hidden_layers', 'n_layer', 'num_layers']:
        if hasattr(student_config, attr):
            layer_attr = attr
            break
    
    hidden_attr = None
    for attr in ['hidden_size', 'n_embd', 'd_model']:
        if hasattr(student_config, attr):
            hidden_attr = attr
            break
    
    if reduction in ['half_layers', 'half_both'] and layer_attr:
        current = getattr(student_config, layer_attr)
        setattr(student_config, layer_attr, max(1, current // 2))
    
    if reduction in ['half_hidden', 'half_both'] and hidden_attr:
        current = getattr(student_config, hidden_attr)
        new_hidden = max(64, current // 2)
        setattr(student_config, hidden_attr, new_hidden)
        
        # Also update intermediate size if present (BERT, LLaMA)
        if hasattr(student_config, 'intermediate_size'):
            student_config.intermediate_size = new_hidden * 4
        
        # GPT-2 style
        if hasattr(student_config, 'n_inner') and student_config.n_inner is not None:
            student_config.n_inner = new_hidden * 4
        
        # Update attention head dimension if needed
        if hasattr(student_config, 'num_attention_heads'):
            # Try to keep head_dim constant, reduce num_heads
            old_heads = student_config.num_attention_heads
            old_hidden = current
            head_dim = old_hidden // old_heads
            new_heads = max(1, new_hidden // head_dim)
            student_config.num_attention_heads = new_heads
            
            # Also update num_key_value_heads for LLaMA-style GQA
            if hasattr(student_config, 'num_key_value_heads'):
                student_config.num_key_value_heads = min(
                    student_config.num_key_value_heads, 
                    new_heads
                )
        
        # GPT-2 style attention heads
        if hasattr(student_config, 'n_head'):
            old_heads = student_config.n_head
            old_hidden = current
            head_dim = old_hidden // old_heads
            new_heads = max(1, new_hidden // head_dim)
            student_config.n_head = new_heads
    
    return student_config
    
    return student_config


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_distillation_baseline(
    teacher_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    student_init_fn: Callable[[], nn.Module],
    config: Optional[DistillationConfig] = None,
) -> Dict:
    """
    Run knowledge distillation baseline.
    
    Args:
        teacher_model: Pre-trained teacher model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: torch device
        student_init_fn: Function that returns an initialized student model
        config: Distillation configuration
        
    Returns:
        Result dict with accuracy, compression ratio, etc.
    """
    if config is None:
        config = DistillationConfig()
    
    print(f"\n[Knowledge Distillation] T={config.temperature}, alpha={config.alpha}")
    
    # Initialize student
    student = student_init_fn().to(device)
    
    teacher_params = count_parameters(teacher_model)
    student_params = count_parameters(student)
    compression = student_params / teacher_params
    
    print(f"  Teacher params: {teacher_params:,}")
    print(f"  Student params: {student_params:,}")
    print(f"  Compression ratio: {compression:.2%}")
    
    # Train with distillation
    distiller = KnowledgeDistiller(teacher_model, student, config, device)
    train_stats = distiller.train(train_loader, val_loader)
    
    # Final evaluation
    final_acc = distiller.evaluate(val_loader)
    
    # Also get teacher accuracy for reference
    teacher_model.eval()
    teacher_acc = 0.0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask')
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch['labels'].to(device)
            outputs = teacher_model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            teacher_acc += (preds == labels).sum().item()
            total += labels.numel()
    teacher_acc = 100.0 * teacher_acc / max(total, 1)
    
    return {
        'method': 'knowledge_distillation',
        'student_accuracy': final_acc,
        'teacher_accuracy': teacher_acc,
        'accuracy_retention': final_acc / teacher_acc if teacher_acc > 0 else 0,
        'compression_ratio': compression,
        'equivalent_sparsity': 1.0 - compression,
        'teacher_params': teacher_params,
        'student_params': student_params,
        'temperature': config.temperature,
        'alpha': config.alpha,
        'epochs': config.epochs,
        'train_stats': train_stats,
    }