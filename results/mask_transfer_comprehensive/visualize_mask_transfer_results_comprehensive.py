#!/usr/bin/env python3
"""
visualize_mask_transfer_results.py
==================================

Generate figures from Mask Transfer experiment results.

Mask Transfer experiments test whether WPP-SE masks identify:
1. Inherently important components (work without retraining)
2. Components that can be retrained to recover performance

Conditions:
- baseline: Fresh model, no mask (random ~50% accuracy)
- masked_no_finetune: Fresh model + mask applied, no training
- masked_with_finetune: Fresh model + mask + fine-tuning

For comprehensive experiments:
- fresh: Fresh model + mask (no training)
- fresh_ft: Fresh model + mask + fine-tune
- pretrained: Pretrained model + mask (no fine-tune after)
- pretrained_ft: Pretrained model + mask + fine-tune

Usage:
    python visualize_mask_transfer_results.py --results_dir . --output_dir figures/
"""

import argparse
import json
import os
import glob
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')

COLORS = {
    'baseline': '#95a5a6',          # Gray
    'masked_no_finetune': '#e74c3c', # Red
    'masked_with_finetune': '#2ecc71', # Green
    'wpp_se': '#2ecc71',            # Green
    'random': '#e74c3c',            # Red
    'magnitude': '#3498db',         # Blue
    'fresh': '#e74c3c',             # Red
    'fresh_ft': '#f39c12',          # Orange
    'pretrained': '#9b59b6',        # Purple
    'pretrained_ft': '#2ecc71',     # Green
}

CONDITION_NAMES = {
    'baseline': 'Baseline (No Mask)',
    'masked_no_finetune': 'Mask Only (No Fine-tune)',
    'masked_with_finetune': 'Mask + Fine-tune',
    'fresh': 'Fresh (No Training)',
    'fresh_ft': 'Fresh + Fine-tune',
    'pretrained': 'Pretrained (No FT After)',
    'pretrained_ft': 'Pretrained + Fine-tune',
}

MASK_NAMES = {
    'wpp_se': 'WPP-SE (Learned)',
    'random': 'Random Mask',
    'magnitude': 'Magnitude-based',
}

MODEL_NAMES = {
    'bert': 'BERT-base',
    'bert-base-uncased': 'BERT-base',
    'gpt2': 'GPT-2 Medium',
    'gpt2-medium': 'GPT-2 Medium',
    'pythia': 'Pythia-410M',
    'pythia-410m': 'Pythia-410M',
    'EleutherAI/pythia-410m': 'Pythia-410M',
}


def load_basic_results(results_dir: str) -> Dict[str, Dict[str, dict]]:
    """
    Load basic mask transfer results.
    
    Returns: {model: {sparsity: data}}
    """
    results = defaultdict(dict)
    
    # Pattern for basic results: mask_transfer_{model}_sp{sparsity}.json
    pattern = os.path.join(results_dir, "mask_transfer_*.json")
    files = glob.glob(pattern)
    
    print(f"Found {len(files)} result files in {results_dir}")
    
    for filepath in files:
        filename = os.path.basename(filepath)
        
        # Skip comprehensive files
        if 'comprehensive' in filename:
            continue
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Extract model name
            model = data.get('model', 'unknown')
            # Normalize model name
            for key in MODEL_NAMES:
                if key in model.lower():
                    model = key
                    break
            
            # Extract sparsity
            sparsity = data.get('target_sparsity', 0.5)
            sp_key = f"sp{int(sparsity*100)}"
            
            results[model][sp_key] = data
            print(f"  Loaded: {filename} -> {model}/{sp_key}")
            
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    return dict(results)


def load_comprehensive_results(results_dir: str) -> Dict[str, List[dict]]:
    """
    Load comprehensive mask transfer results.
    
    Returns: {model: [data_at_each_sparsity]}
    """
    results = defaultdict(list)
    
    # Try loading from single comprehensive JSON file
    pattern = os.path.join(results_dir, "mask_transfer_comprehensive_*.json")
    files = glob.glob(pattern)
    
    # Also try loading from array-style JSON
    array_pattern = os.path.join(results_dir, "*comprehensive*.json")
    array_files = glob.glob(array_pattern)
    
    all_files = list(set(files + array_files))
    
    print(f"Found {len(all_files)} comprehensive result files")
    
    for filepath in all_files:
        filename = os.path.basename(filepath)
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Handle array format (multiple sparsities in one file)
            if isinstance(data, list):
                for item in data:
                    model = item.get('model', 'unknown')
                    for key in MODEL_NAMES:
                        if key in model.lower():
                            model = key
                            break
                    results[model].append(item)
                print(f"  Loaded: {filename} -> {len(data)} entries")
            else:
                # Single dict format
                model = data.get('model', 'unknown')
                for key in MODEL_NAMES:
                    if key in model.lower():
                        model = key
                        break
                results[model].append(data)
                print(f"  Loaded: {filename} -> {model}")
            
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    return dict(results)


def extract_basic_metrics(data: dict) -> dict:
    """Extract metrics from basic mask transfer result."""
    metrics = {}
    
    for condition in ['baseline', 'masked_no_finetune', 'masked_with_finetune']:
        if condition in data:
            cond_data = data[condition]
            if 'classification' in cond_data:
                metrics[condition] = {
                    'accuracy': cond_data['classification'].get('accuracy', 0),
                    'f1_macro': cond_data['classification'].get('f1_macro', 0),
                    'mcc': cond_data['classification'].get('mcc', 0),
                    'roc_auc': cond_data['classification'].get('roc_auc', 0),
                }
            if 'sparsity_stats' in cond_data:
                metrics[condition]['sparsity'] = cond_data['sparsity_stats'].get('sparsity', 0)
    
    return metrics


def plot_basic_comparison(results: Dict[str, Dict[str, dict]], output_dir: str):
    """
    Bar chart comparing baseline vs mask-only vs mask+finetune.
    """
    for model in results.keys():
        sparsities = sorted(results[model].keys())
        
        if not sparsities:
            continue
        
        fig, axes = plt.subplots(1, len(sparsities), figsize=(5*len(sparsities), 6))
        if len(sparsities) == 1:
            axes = [axes]
        
        for ax, sp_key in zip(axes, sparsities):
            data = results[model][sp_key]
            metrics = extract_basic_metrics(data)
            
            conditions = ['baseline', 'masked_no_finetune', 'masked_with_finetune']
            accuracies = [metrics.get(c, {}).get('accuracy', 0) for c in conditions]
            colors = [COLORS.get(c, '#333333') for c in conditions]
            labels = [CONDITION_NAMES.get(c, c) for c in conditions]
            
            x = np.arange(len(conditions))
            bars = ax.bar(x, accuracies, color=colors, alpha=0.8)
            
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
            ax.set_ylabel('Accuracy (%)', fontsize=10)
            ax.set_title(f'{sp_key.replace("sp", "")}% Sparsity', fontsize=11, fontweight='bold')
            ax.set_ylim(40, 100)
            
            # Add value labels
            for bar, acc in zip(bars, accuracies):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
            
            # Add horizontal line at 50% (random)
            ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random (50%)')
        
        fig.suptitle(f'Mask Transfer Results - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_basic_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_sparsity_progression(results: Dict[str, Dict[str, dict]], output_dir: str):
    """
    Line plot showing how each condition performs across sparsity levels.
    """
    for model in results.keys():
        sparsities_keys = sorted(results[model].keys())
        sparsities = [int(sk.replace('sp', '')) for sk in sparsities_keys]
        
        if len(sparsities) < 2:
            continue
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        conditions = ['baseline', 'masked_no_finetune', 'masked_with_finetune']
        
        for condition in conditions:
            accuracies = []
            for sp_key in sparsities_keys:
                data = results[model][sp_key]
                metrics = extract_basic_metrics(data)
                acc = metrics.get(condition, {}).get('accuracy', 0)
                accuracies.append(acc)
            
            color = COLORS.get(condition, '#333333')
            label = CONDITION_NAMES.get(condition, condition)
            ax.plot(sparsities, accuracies, marker='o', color=color, 
                   linewidth=2, markersize=8, label=label)
        
        ax.set_xlabel('Sparsity (%)', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.set_title(f'Mask Transfer Across Sparsities - {MODEL_NAMES.get(model, model)}', 
                    fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.set_ylim(40, 100)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_progression_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_improvement_bars(results: Dict[str, Dict[str, dict]], output_dir: str):
    """
    Show improvement from mask-only to mask+finetune.
    """
    for model in results.keys():
        sparsities_keys = sorted(results[model].keys())
        sparsities = [int(sk.replace('sp', '')) for sk in sparsities_keys]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(sparsities))
        width = 0.35
        
        mask_only_accs = []
        mask_ft_accs = []
        
        for sp_key in sparsities_keys:
            data = results[model][sp_key]
            metrics = extract_basic_metrics(data)
            mask_only_accs.append(metrics.get('masked_no_finetune', {}).get('accuracy', 0))
            mask_ft_accs.append(metrics.get('masked_with_finetune', {}).get('accuracy', 0))
        
        bars1 = ax.bar(x - width/2, mask_only_accs, width, 
                       label='Mask Only', color=COLORS['masked_no_finetune'], alpha=0.8)
        bars2 = ax.bar(x + width/2, mask_ft_accs, width, 
                       label='Mask + Fine-tune', color=COLORS['masked_with_finetune'], alpha=0.8)
        
        # Add improvement annotations
        for i, (mo, mf) in enumerate(zip(mask_only_accs, mask_ft_accs)):
            improvement = mf - mo
            ax.annotate(f'+{improvement:.1f}%', 
                       xy=(i + width/2, mf + 1),
                       ha='center', fontsize=9, color='green', fontweight='bold')
        
        ax.set_xlabel('Sparsity (%)', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.set_title(f'Fine-tuning Improvement - {MODEL_NAMES.get(model, model)}', 
                    fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{s}%' for s in sparsities])
        ax.legend(loc='upper right', fontsize=10)
        ax.set_ylim(40, 100)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_improvement_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_comprehensive_comparison(comp_results: Dict[str, List[dict]], output_dir: str):
    """
    Plot comprehensive mask transfer results (multiple mask types and conditions).
    Handles format: [{model, target_sparsity, conditions: {wpp_se_fresh: {...}, ...}}]
    """
    for model, data_list in comp_results.items():
        if not data_list:
            continue
        
        # Get all sparsities
        sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
        
        # Define mask types and conditions
        mask_types = ['wpp_se', 'random', 'magnitude']
        conditions = ['fresh', 'fresh_ft', 'pretrained', 'pretrained_ft']
        
        for sparsity in sparsities:
            # Find data for this sparsity
            sp_data = None
            for d in data_list:
                if abs(d.get('target_sparsity', 0) - sparsity) < 0.01:
                    sp_data = d
                    break
            
            if not sp_data or 'conditions' not in sp_data:
                continue
            
            cond_data = sp_data['conditions']
            
            fig, ax = plt.subplots(figsize=(14, 7))
            
            x = np.arange(len(conditions))
            width = 0.25
            
            for i, mask_type in enumerate(mask_types):
                accuracies = []
                for cond in conditions:
                    key = f"{mask_type}_{cond}"
                    if key in cond_data:
                        acc = cond_data[key].get('final_acc', 0)
                    else:
                        acc = 0
                    accuracies.append(acc)
                
                color = COLORS.get(mask_type, '#333333')
                label = MASK_NAMES.get(mask_type, mask_type)
                
                bars = ax.bar(x + i * width, accuracies, width, label=label, color=color, alpha=0.8)
                
                # Add value labels
                for bar, acc in zip(bars, accuracies):
                    if acc > 0:
                        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                               f'{acc:.1f}', ha='center', va='bottom', fontsize=8)
            
            ax.set_xlabel('Condition', fontsize=11)
            ax.set_ylabel('Accuracy (%)', fontsize=11)
            ax.set_title(f'Comprehensive Mask Transfer @ {int(sparsity*100)}% Sparsity\n{MODEL_NAMES.get(model, model)}', 
                        fontsize=12, fontweight='bold')
            ax.set_xticks(x + width)
            ax.set_xticklabels([CONDITION_NAMES.get(c, c) for c in conditions], rotation=45, ha='right')
            ax.legend(loc='upper left', fontsize=9)
            ax.set_ylim(40, 100)
            ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random chance')
            
            plt.tight_layout()
            
            output_path = os.path.join(output_dir, f'mask_transfer_comprehensive_{model}_sp{int(sparsity*100)}.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved: {output_path}")


def plot_mask_type_comparison_heatmap(comp_results: Dict[str, List[dict]], output_dir: str):
    """
    Heatmap comparing mask types across conditions.
    """
    mask_types = ['wpp_se', 'random', 'magnitude']
    conditions = ['fresh', 'fresh_ft', 'pretrained', 'pretrained_ft']
    
    for model, data_list in comp_results.items():
        if not data_list:
            continue
        
        sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
        
        # Use middle sparsity for heatmap
        target_sparsity = sparsities[len(sparsities)//2] if sparsities else 0.5
        
        # Find data for this sparsity
        sp_data = None
        for d in data_list:
            if abs(d.get('target_sparsity', 0) - target_sparsity) < 0.01:
                sp_data = d
                break
        
        if not sp_data or 'conditions' not in sp_data:
            continue
        
        cond_data = sp_data['conditions']
        
        # Build matrix
        matrix = np.zeros((len(mask_types), len(conditions)))
        for i, mt in enumerate(mask_types):
            for j, cond in enumerate(conditions):
                key = f"{mt}_{cond}"
                if key in cond_data:
                    matrix[i, j] = cond_data[key].get('final_acc', 0)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=45, vmax=95)
        
        ax.set_xticks(np.arange(len(conditions)))
        ax.set_yticks(np.arange(len(mask_types)))
        ax.set_xticklabels([CONDITION_NAMES.get(c, c) for c in conditions], rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels([MASK_NAMES.get(m, m) for m in mask_types], fontsize=10)
        
        # Add annotations
        for i in range(len(mask_types)):
            for j in range(len(conditions)):
                val = matrix[i, j]
                color = 'white' if val < 60 else 'black'
                ax.text(j, i, f'{val:.1f}%', ha='center', va='center', color=color, fontsize=11, fontweight='bold')
        
        ax.set_title(f'Mask Type Comparison @ {int(target_sparsity*100)}% Sparsity\n{MODEL_NAMES.get(model, model)}', 
                    fontsize=12, fontweight='bold')
        
        plt.colorbar(im, ax=ax, label='Accuracy (%)', shrink=0.8)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_heatmap_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_sparsity_progression_comprehensive(comp_results: Dict[str, List[dict]], output_dir: str):
    """
    Line plot showing how each mask type performs across sparsity levels for each condition.
    """
    mask_types = ['wpp_se', 'random', 'magnitude']
    conditions = ['fresh', 'fresh_ft', 'pretrained', 'pretrained_ft']
    
    for model, data_list in comp_results.items():
        if not data_list or len(data_list) < 2:
            continue
        
        sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for ax, cond in zip(axes, conditions):
            for mask_type in mask_types:
                accuracies = []
                for sp in sparsities:
                    # Find data for this sparsity
                    sp_data = None
                    for d in data_list:
                        if abs(d.get('target_sparsity', 0) - sp) < 0.01:
                            sp_data = d
                            break
                    
                    if sp_data and 'conditions' in sp_data:
                        key = f"{mask_type}_{cond}"
                        acc = sp_data['conditions'].get(key, {}).get('final_acc', 0)
                    else:
                        acc = 0
                    accuracies.append(acc)
                
                color = COLORS.get(mask_type, '#333333')
                label = MASK_NAMES.get(mask_type, mask_type)
                ax.plot([s*100 for s in sparsities], accuracies, marker='o', 
                       color=color, linewidth=2, markersize=8, label=label)
            
            ax.set_xlabel('Sparsity (%)', fontsize=10)
            ax.set_ylabel('Accuracy (%)', fontsize=10)
            ax.set_title(CONDITION_NAMES.get(cond, cond), fontsize=11, fontweight='bold')
            ax.legend(loc='best', fontsize=9)
            ax.set_ylim(40, 100)
            ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)
        
        fig.suptitle(f'Mask Transfer Across Sparsities - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_sparsity_progression_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_wpp_se_vs_baselines_comprehensive(comp_results: Dict[str, List[dict]], output_dir: str):
    """
    Direct comparison: WPP-SE vs Random vs Magnitude across all conditions.
    Focus on the key question: Does learned masking beat random/magnitude?
    """
    mask_types = ['wpp_se', 'random', 'magnitude']
    conditions = ['fresh', 'fresh_ft', 'pretrained', 'pretrained_ft']
    
    for model, data_list in comp_results.items():
        if not data_list:
            continue
        
        sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
        
        fig, axes = plt.subplots(1, len(sparsities), figsize=(5*len(sparsities), 6))
        if len(sparsities) == 1:
            axes = [axes]
        
        for ax, sparsity in zip(axes, sparsities):
            # Find data for this sparsity
            sp_data = None
            for d in data_list:
                if abs(d.get('target_sparsity', 0) - sparsity) < 0.01:
                    sp_data = d
                    break
            
            if not sp_data or 'conditions' not in sp_data:
                continue
            
            cond_data = sp_data['conditions']
            
            x = np.arange(len(conditions))
            width = 0.25
            
            for i, mask_type in enumerate(mask_types):
                accuracies = []
                for cond in conditions:
                    key = f"{mask_type}_{cond}"
                    acc = cond_data.get(key, {}).get('final_acc', 0)
                    accuracies.append(acc)
                
                color = COLORS.get(mask_type, '#333333')
                label = MASK_NAMES.get(mask_type, mask_type)
                ax.bar(x + i * width, accuracies, width, label=label, color=color, alpha=0.8)
            
            ax.set_xlabel('Condition', fontsize=10)
            ax.set_ylabel('Accuracy (%)', fontsize=10)
            ax.set_title(f'{int(sparsity*100)}% Sparsity', fontsize=11, fontweight='bold')
            ax.set_xticks(x + width)
            ax.set_xticklabels([c.replace('_', '\n') for c in conditions], fontsize=8)
            ax.legend(loc='upper left', fontsize=8)
            ax.set_ylim(40, 100)
            ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        
        fig.suptitle(f'WPP-SE vs Baselines - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_wpp_se_vs_baselines_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_fresh_vs_pretrained(comp_results: Dict[str, List[dict]], output_dir: str):
    """
    Compare fresh (no pretraining) vs pretrained initialization.
    Key insight: Does pretraining before masking help?
    """
    mask_types = ['wpp_se', 'random', 'magnitude']
    
    for model, data_list in comp_results.items():
        if not data_list:
            continue
        
        sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
        
        fig, axes = plt.subplots(2, len(mask_types), figsize=(5*len(mask_types), 10))
        
        for col, mask_type in enumerate(mask_types):
            # Top row: without fine-tuning after mask
            ax1 = axes[0, col]
            fresh_no_ft = []
            pretrained_no_ft = []
            
            for sp in sparsities:
                sp_data = None
                for d in data_list:
                    if abs(d.get('target_sparsity', 0) - sp) < 0.01:
                        sp_data = d
                        break
                
                if sp_data and 'conditions' in sp_data:
                    fresh_no_ft.append(sp_data['conditions'].get(f'{mask_type}_fresh', {}).get('final_acc', 0))
                    pretrained_no_ft.append(sp_data['conditions'].get(f'{mask_type}_pretrained', {}).get('final_acc', 0))
                else:
                    fresh_no_ft.append(0)
                    pretrained_no_ft.append(0)
            
            x = np.arange(len(sparsities))
            width = 0.35
            ax1.bar(x - width/2, fresh_no_ft, width, label='Fresh', color=COLORS['fresh'], alpha=0.8)
            ax1.bar(x + width/2, pretrained_no_ft, width, label='Pretrained', color=COLORS['pretrained'], alpha=0.8)
            ax1.set_title(f'{MASK_NAMES.get(mask_type, mask_type)}\n(No FT After Mask)', fontsize=10, fontweight='bold')
            ax1.set_ylabel('Accuracy (%)', fontsize=10)
            ax1.set_xticks(x)
            ax1.set_xticklabels([f'{int(s*100)}%' for s in sparsities])
            ax1.legend(loc='best', fontsize=8)
            ax1.set_ylim(40, 100)
            ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
            
            # Bottom row: with fine-tuning after mask
            ax2 = axes[1, col]
            fresh_ft = []
            pretrained_ft = []
            
            for sp in sparsities:
                sp_data = None
                for d in data_list:
                    if abs(d.get('target_sparsity', 0) - sp) < 0.01:
                        sp_data = d
                        break
                
                if sp_data and 'conditions' in sp_data:
                    fresh_ft.append(sp_data['conditions'].get(f'{mask_type}_fresh_ft', {}).get('final_acc', 0))
                    pretrained_ft.append(sp_data['conditions'].get(f'{mask_type}_pretrained_ft', {}).get('final_acc', 0))
                else:
                    fresh_ft.append(0)
                    pretrained_ft.append(0)
            
            ax2.bar(x - width/2, fresh_ft, width, label='Fresh + FT', color=COLORS['fresh_ft'], alpha=0.8)
            ax2.bar(x + width/2, pretrained_ft, width, label='Pretrained + FT', color=COLORS['pretrained_ft'], alpha=0.8)
            ax2.set_title(f'{MASK_NAMES.get(mask_type, mask_type)}\n(With FT After Mask)', fontsize=10, fontweight='bold')
            ax2.set_xlabel('Sparsity', fontsize=10)
            ax2.set_ylabel('Accuracy (%)', fontsize=10)
            ax2.set_xticks(x)
            ax2.set_xticklabels([f'{int(s*100)}%' for s in sparsities])
            ax2.legend(loc='best', fontsize=8)
            ax2.set_ylim(40, 100)
            ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        
        fig.suptitle(f'Fresh vs Pretrained Initialization - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_fresh_vs_pretrained_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_finetune_improvement_comprehensive(comp_results: Dict[str, List[dict]], output_dir: str):
    """
    Show improvement from no-finetune to finetune for each mask type.
    """
    mask_types = ['wpp_se', 'random', 'magnitude']
    
    for model, data_list in comp_results.items():
        if not data_list:
            continue
        
        sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        x = np.arange(len(sparsities))
        width = 0.25
        
        # Fresh condition
        for i, mask_type in enumerate(mask_types):
            improvements = []
            for sp in sparsities:
                sp_data = None
                for d in data_list:
                    if abs(d.get('target_sparsity', 0) - sp) < 0.01:
                        sp_data = d
                        break
                
                if sp_data and 'conditions' in sp_data:
                    no_ft = sp_data['conditions'].get(f'{mask_type}_fresh', {}).get('final_acc', 0)
                    with_ft = sp_data['conditions'].get(f'{mask_type}_fresh_ft', {}).get('final_acc', 0)
                    improvements.append(with_ft - no_ft)
                else:
                    improvements.append(0)
            
            color = COLORS.get(mask_type, '#333333')
            label = MASK_NAMES.get(mask_type, mask_type)
            axes[0].bar(x + i * width, improvements, width, label=label, color=color, alpha=0.8)
        
        axes[0].set_xlabel('Sparsity', fontsize=11)
        axes[0].set_ylabel('Accuracy Improvement (%)', fontsize=11)
        axes[0].set_title('Fresh → Fresh + Fine-tune', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x + width)
        axes[0].set_xticklabels([f'{int(s*100)}%' for s in sparsities])
        axes[0].legend(loc='best', fontsize=9)
        axes[0].axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        
        # Pretrained condition
        for i, mask_type in enumerate(mask_types):
            improvements = []
            for sp in sparsities:
                sp_data = None
                for d in data_list:
                    if abs(d.get('target_sparsity', 0) - sp) < 0.01:
                        sp_data = d
                        break
                
                if sp_data and 'conditions' in sp_data:
                    no_ft = sp_data['conditions'].get(f'{mask_type}_pretrained', {}).get('final_acc', 0)
                    with_ft = sp_data['conditions'].get(f'{mask_type}_pretrained_ft', {}).get('final_acc', 0)
                    improvements.append(with_ft - no_ft)
                else:
                    improvements.append(0)
            
            color = COLORS.get(mask_type, '#333333')
            label = MASK_NAMES.get(mask_type, mask_type)
            axes[1].bar(x + i * width, improvements, width, label=label, color=color, alpha=0.8)
        
        axes[1].set_xlabel('Sparsity', fontsize=11)
        axes[1].set_ylabel('Accuracy Improvement (%)', fontsize=11)
        axes[1].set_title('Pretrained → Pretrained + Fine-tune', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x + width)
        axes[1].set_xticklabels([f'{int(s*100)}%' for s in sparsities])
        axes[1].legend(loc='best', fontsize=9)
        axes[1].axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        
        fig.suptitle(f'Fine-tuning Improvement - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_ft_improvement_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_inherent_importance(results: Dict[str, Dict[str, dict]], output_dir: str):
    """
    Focus on the key question: Does WPP-SE mask identify inherently important components?
    Compare mask-only accuracy to random baseline.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6*len(results), 5))
    if len(results) == 1:
        axes = [axes]
    
    for ax, model in zip(axes, results.keys()):
        sparsities_keys = sorted(results[model].keys())
        sparsities = [int(sk.replace('sp', '')) for sk in sparsities_keys]
        
        baseline_accs = []
        mask_only_accs = []
        
        for sp_key in sparsities_keys:
            data = results[model][sp_key]
            metrics = extract_basic_metrics(data)
            baseline_accs.append(metrics.get('baseline', {}).get('accuracy', 50))
            mask_only_accs.append(metrics.get('masked_no_finetune', {}).get('accuracy', 50))
        
        x = np.arange(len(sparsities))
        width = 0.35
        
        ax.bar(x - width/2, baseline_accs, width, label='No Mask (Baseline)', 
               color=COLORS['baseline'], alpha=0.8)
        ax.bar(x + width/2, mask_only_accs, width, label='WPP-SE Mask Only', 
               color=COLORS['masked_no_finetune'], alpha=0.8)
        
        # Add delta annotations
        for i, (base, mask) in enumerate(zip(baseline_accs, mask_only_accs)):
            delta = mask - base
            color = 'green' if delta > 0 else 'red'
            ax.annotate(f'{delta:+.1f}%', xy=(i, max(base, mask) + 2),
                       ha='center', fontsize=9, color=color, fontweight='bold')
        
        ax.set_xlabel('Sparsity (%)', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.set_title(MODEL_NAMES.get(model, model), fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{s}%' for s in sparsities])
        ax.legend(loc='upper right', fontsize=9)
        ax.set_ylim(40, 70)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
    
    fig.suptitle('Inherent Importance: Does WPP-SE Mask Help Without Training?', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'mask_transfer_inherent_importance.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def generate_comprehensive_report(basic_results: Dict[str, Dict[str, dict]], 
                                   comp_results: Dict[str, List[dict]],
                                   output_dir: str):
    """
    Generate comprehensive text report for mask transfer experiments.
    """
    lines = []
    
    # Header
    lines.append("=" * 120)
    lines.append("MASK TRANSFER EXPERIMENTS: COMPREHENSIVE REPORT")
    lines.append("=" * 120)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    # Research Question
    lines.append("RESEARCH QUESTION:")
    lines.append("-" * 60)
    lines.append("  Do WPP-SE's learned masks identify:")
    lines.append("  1. Inherently important components (work without retraining)?")
    lines.append("  2. Components that can be retrained to recover performance?")
    lines.append("  3. Better structures than random or magnitude-based masks?")
    lines.append("")
    
    # Conditions
    lines.append("CONDITIONS TESTED:")
    lines.append("-" * 60)
    lines.append("  fresh:           Fresh model + mask (no training at all)")
    lines.append("  fresh_ft:        Fresh model + mask + fine-tune after")
    lines.append("  pretrained:      Pretrain first + mask (no fine-tune after)")
    lines.append("  pretrained_ft:   Pretrain first + mask + fine-tune after")
    lines.append("")
    lines.append("MASK TYPES:")
    lines.append("-" * 60)
    lines.append("  wpp_se:     Learned masks from WPP-SE training")
    lines.append("  random:     Random masks at same sparsity")
    lines.append("  magnitude:  Magnitude-based pruning masks")
    lines.append("")
    
    # =========================================================================
    # COMPREHENSIVE RESULTS
    # =========================================================================
    if comp_results:
        lines.append("")
        lines.append("=" * 120)
        lines.append("COMPREHENSIVE MASK TRANSFER RESULTS")
        lines.append("=" * 120)
        
        mask_types = ['wpp_se', 'random', 'magnitude']
        conditions = ['fresh', 'fresh_ft', 'pretrained', 'pretrained_ft']
        
        for model, data_list in comp_results.items():
            lines.append(f"\n{'#' * 100}")
            lines.append(f"# MODEL: {MODEL_NAMES.get(model, model).upper()}")
            lines.append(f"{'#' * 100}")
            
            sparsities = sorted(set(d.get('target_sparsity', 0.5) for d in data_list))
            
            for sparsity in sparsities:
                # Find data for this sparsity
                sp_data = None
                for d in data_list:
                    if abs(d.get('target_sparsity', 0) - sparsity) < 0.01:
                        sp_data = d
                        break
                
                if not sp_data or 'conditions' not in sp_data:
                    continue
                
                cond_data = sp_data['conditions']
                
                lines.append(f"\n{'─' * 100}")
                lines.append(f"SPARSITY: {int(sparsity*100)}%")
                lines.append(f"{'─' * 100}")
                
                # Table header
                header = f"{'Mask Type':<20}"
                for cond in conditions:
                    header += f" {cond:>15}"
                lines.append(header)
                lines.append("-" * 100)
                
                for mask_type in mask_types:
                    row = f"{MASK_NAMES.get(mask_type, mask_type):<20}"
                    for cond in conditions:
                        key = f"{mask_type}_{cond}"
                        if key in cond_data:
                            acc = cond_data[key].get('final_acc', 0)
                            row += f" {acc:>14.1f}%"
                        else:
                            row += f" {'--':>15}"
                    lines.append(row)
                
                # Add delta analysis
                lines.append("")
                lines.append("  Key Comparisons:")
                
                # WPP-SE vs Random in fresh condition
                wpp_fresh = cond_data.get('wpp_se_fresh', {}).get('final_acc', 0)
                rand_fresh = cond_data.get('random_fresh', {}).get('final_acc', 0)
                delta = wpp_fresh - rand_fresh
                symbol = '✓' if delta > 1 else ('✗' if delta < -1 else '~')
                lines.append(f"    {symbol} WPP-SE vs Random (fresh): {delta:+.1f}% ({'WPP-SE better' if delta > 1 else 'Random better' if delta < -1 else 'Similar'})")
                
                # WPP-SE vs Magnitude in fresh condition
                mag_fresh = cond_data.get('magnitude_fresh', {}).get('final_acc', 0)
                delta = wpp_fresh - mag_fresh
                symbol = '✓' if delta > 1 else ('✗' if delta < -1 else '~')
                lines.append(f"    {symbol} WPP-SE vs Magnitude (fresh): {delta:+.1f}% ({'WPP-SE better' if delta > 1 else 'Magnitude better' if delta < -1 else 'Similar'})")
                
                # Fine-tuning recovery for WPP-SE
                wpp_fresh_ft = cond_data.get('wpp_se_fresh_ft', {}).get('final_acc', 0)
                recovery = wpp_fresh_ft - wpp_fresh
                lines.append(f"    → WPP-SE fine-tuning recovery: +{recovery:.1f}%")
    
    # =========================================================================
    # KEY FINDINGS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("KEY FINDINGS")
    lines.append("=" * 120)
    
    if comp_results:
        for model, data_list in comp_results.items():
            lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
            lines.append("-" * 60)
            
            # Aggregate across sparsities
            wpp_fresh_avg = []
            rand_fresh_avg = []
            mag_fresh_avg = []
            wpp_fresh_ft_avg = []
            
            for d in data_list:
                if 'conditions' not in d:
                    continue
                cond_data = d['conditions']
                
                if 'wpp_se_fresh' in cond_data:
                    wpp_fresh_avg.append(cond_data['wpp_se_fresh'].get('final_acc', 0))
                if 'random_fresh' in cond_data:
                    rand_fresh_avg.append(cond_data['random_fresh'].get('final_acc', 0))
                if 'magnitude_fresh' in cond_data:
                    mag_fresh_avg.append(cond_data['magnitude_fresh'].get('final_acc', 0))
                if 'wpp_se_fresh_ft' in cond_data:
                    wpp_fresh_ft_avg.append(cond_data['wpp_se_fresh_ft'].get('final_acc', 0))
            
            if wpp_fresh_avg and rand_fresh_avg:
                wpp_avg = np.mean(wpp_fresh_avg)
                rand_avg = np.mean(rand_fresh_avg)
                delta = wpp_avg - rand_avg
                
                lines.append(f"\n  1. INHERENT IMPORTANCE (Fresh condition, no training):")
                lines.append(f"     WPP-SE avg: {wpp_avg:.1f}%, Random avg: {rand_avg:.1f}%")
                if delta > 5:
                    lines.append(f"     ✓ WPP-SE masks identify inherently important components (+{delta:.1f}%)")
                elif delta < -5:
                    lines.append(f"     ✗ Random masks perform better ({delta:.1f}%)")
                else:
                    lines.append(f"     ~ No significant difference ({delta:+.1f}%)")
                    lines.append(f"       → Masks do NOT preserve inherent importance without training")
            
            if wpp_fresh_avg and wpp_fresh_ft_avg:
                recovery_avg = np.mean(wpp_fresh_ft_avg) - np.mean(wpp_fresh_avg)
                lines.append(f"\n  2. RECOVERABILITY (Fine-tuning after masking):")
                lines.append(f"     Average recovery: +{recovery_avg:.1f}%")
                if recovery_avg > 30:
                    lines.append(f"     ✓ Masked components CAN be effectively retrained")
                else:
                    lines.append(f"     ~ Limited recovery through fine-tuning")
            
            if wpp_fresh_ft_avg:
                lines.append(f"\n  3. FINAL PERFORMANCE (Fresh + Fine-tune):")
                lines.append(f"     WPP-SE: {np.mean(wpp_fresh_ft_avg):.1f}%")
    
    # =========================================================================
    # CONCLUSIONS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("CONCLUSIONS")
    lines.append("=" * 120)
    lines.append("""
  Based on the comprehensive mask transfer experiments:

  1. INHERENT IMPORTANCE (fresh condition):
     - If WPP-SE >> Random in fresh: Learned masks find genuinely important components
     - If WPP-SE ≈ Random in fresh: No inherent importance signal from learned masking

  2. RECOVERABILITY (fresh_ft vs fresh):
     - Large improvement: Components are easy to retrain
     - Small improvement: Masking damages model significantly

  3. PRETRAINING EFFECT (pretrained vs fresh):
     - If pretrained >> fresh: Pretraining before masking helps preserve structure
     - If pretrained ≈ fresh: Masking destroys learned structure anyway

  4. MASK TYPE COMPARISON:
     - WPP-SE > Magnitude: Learned gating finds better structures than weight magnitude
     - WPP-SE ≈ Magnitude: Weight magnitude is a sufficient heuristic
     - WPP-SE > Random: Learned gating provides value over random selection
""")
    
    # Footer
    lines.append("")
    lines.append("=" * 120)
    lines.append("END OF REPORT")
    lines.append("=" * 120)
    
    # Save
    report_text = "\n".join(lines)
    output_path = os.path.join(output_dir, 'mask_transfer_comprehensive_report.txt')
    with open(output_path, 'w') as f:
        f.write(report_text)
    print(f"Saved: {output_path}")


def generate_summary_table(basic_results: Dict[str, Dict[str, dict]], output_dir: str):
    """Generate summary table."""
    lines = []
    
    lines.append("=" * 100)
    lines.append("MASK TRANSFER SUMMARY TABLE")
    lines.append("=" * 100)
    lines.append("")
    
    for model in basic_results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 80)
        lines.append(f"{'Sparsity':>10} {'Baseline':>12} {'Mask Only':>12} {'Mask+FT':>12} {'Recovery':>12}")
        lines.append("-" * 80)
        
        for sp_key in sorted(basic_results[model].keys()):
            data = basic_results[model][sp_key]
            metrics = extract_basic_metrics(data)
            
            sparsity = int(sp_key.replace('sp', ''))
            baseline = metrics.get('baseline', {}).get('accuracy', 0)
            mask_only = metrics.get('masked_no_finetune', {}).get('accuracy', 0)
            mask_ft = metrics.get('masked_with_finetune', {}).get('accuracy', 0)
            recovery = mask_ft - mask_only
            
            lines.append(f"{sparsity:>9}% {baseline:>11.1f}% {mask_only:>11.1f}% {mask_ft:>11.1f}% {recovery:>+11.1f}%")
    
    lines.append("")
    lines.append("=" * 100)
    
    summary_text = "\n".join(lines)
    output_path = os.path.join(output_dir, 'mask_transfer_summary.txt')
    with open(output_path, 'w') as f:
        f.write(summary_text)
    print(f"Saved: {output_path}")
    print(summary_text)


def main():
    parser = argparse.ArgumentParser(description="Visualize mask transfer experiment results")
    parser.add_argument("--results_dir", type=str, default=".",
                       help="Directory containing mask_transfer_*.json files")
    parser.add_argument("--output_dir", type=str, default="figures",
                       help="Directory to save figures")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load results
    print("Loading basic mask transfer results...")
    basic_results = load_basic_results(args.results_dir)
    
    print("\nLoading comprehensive mask transfer results...")
    comp_results = load_comprehensive_results(args.results_dir)
    
    if not basic_results and not comp_results:
        print("No results found! Check --results_dir path.")
        return
    
    print(f"\nGenerating figures in {args.output_dir}...")
    
    step = 1
    
    if basic_results:
        print(f"\n[{step}/11] Basic comparison bars...")
        plot_basic_comparison(basic_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Sparsity progression...")
        plot_sparsity_progression(basic_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Improvement bars...")
        plot_improvement_bars(basic_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Inherent importance analysis...")
        plot_inherent_importance(basic_results, args.output_dir)
        step += 1
    
    if comp_results:
        print(f"\n[{step}/11] Comprehensive comparison...")
        plot_comprehensive_comparison(comp_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Heatmap comparison...")
        plot_mask_type_comparison_heatmap(comp_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Sparsity progression (comprehensive)...")
        plot_sparsity_progression_comprehensive(comp_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] WPP-SE vs baselines...")
        plot_wpp_se_vs_baselines_comprehensive(comp_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Fresh vs pretrained...")
        plot_fresh_vs_pretrained(comp_results, args.output_dir)
        step += 1
        
        print(f"\n[{step}/11] Fine-tuning improvement...")
        plot_finetune_improvement_comprehensive(comp_results, args.output_dir)
        step += 1
    
    print(f"\n[{step}/11] Reports and tables...")
    if basic_results:
        generate_summary_table(basic_results, args.output_dir)
    generate_comprehensive_report(basic_results, comp_results, args.output_dir)
    
    print("\n" + "=" * 60)
    print("DONE! All figures saved to:", args.output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()