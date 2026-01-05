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


def load_comprehensive_results(results_dir: str) -> Dict[str, dict]:
    """
    Load comprehensive mask transfer results.
    
    Returns: {model: data}
    """
    results = {}
    
    pattern = os.path.join(results_dir, "mask_transfer_comprehensive_*.json")
    files = glob.glob(pattern)
    
    print(f"Found {len(files)} comprehensive result files")
    
    for filepath in files:
        filename = os.path.basename(filepath)
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            model = data.get('model', 'unknown')
            for key in MODEL_NAMES:
                if key in model.lower():
                    model = key
                    break
            
            results[model] = data
            print(f"  Loaded: {filename} -> {model}")
            
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    return results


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


def plot_comprehensive_comparison(comp_results: Dict[str, dict], output_dir: str):
    """
    Plot comprehensive mask transfer results (multiple mask types and conditions).
    """
    for model, data in comp_results.items():
        results_data = data.get('results', {})
        
        if not results_data:
            continue
        
        # Get all sparsities
        sparsities = sorted(set(r.get('sparsity', 0.5) for r in results_data))
        mask_types = sorted(set(r.get('mask_type', 'unknown') for r in results_data))
        conditions = sorted(set(r.get('condition', 'unknown') for r in results_data))
        
        # Create accuracy lookup
        acc_lookup = {}
        for r in results_data:
            key = (r.get('mask_type'), r.get('condition'), r.get('sparsity'))
            acc_lookup[key] = r.get('accuracy', 0)
        
        # Plot: For each sparsity, compare mask types across conditions
        for sparsity in sparsities:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            x = np.arange(len(conditions))
            width = 0.25
            
            for i, mask_type in enumerate(mask_types):
                accuracies = [acc_lookup.get((mask_type, cond, sparsity), 0) for cond in conditions]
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
            ax.legend(loc='upper right', fontsize=9)
            ax.set_ylim(40, 100)
            ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
            
            plt.tight_layout()
            
            output_path = os.path.join(output_dir, f'mask_transfer_comprehensive_{model}_sp{int(sparsity*100)}.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved: {output_path}")


def plot_mask_type_comparison_heatmap(comp_results: Dict[str, dict], output_dir: str):
    """
    Heatmap comparing mask types across conditions.
    """
    for model, data in comp_results.items():
        results_data = data.get('results', {})
        
        if not results_data:
            continue
        
        # Get unique values
        mask_types = sorted(set(r.get('mask_type', 'unknown') for r in results_data))
        conditions = sorted(set(r.get('condition', 'unknown') for r in results_data))
        sparsities = sorted(set(r.get('sparsity', 0.5) for r in results_data))
        
        # Use middle sparsity for heatmap
        target_sparsity = sparsities[len(sparsities)//2] if sparsities else 0.5
        
        # Create accuracy lookup
        acc_lookup = {}
        for r in results_data:
            key = (r.get('mask_type'), r.get('condition'), r.get('sparsity'))
            acc_lookup[key] = r.get('accuracy', 0)
        
        # Build matrix
        matrix = np.zeros((len(mask_types), len(conditions)))
        for i, mt in enumerate(mask_types):
            for j, cond in enumerate(conditions):
                matrix[i, j] = acc_lookup.get((mt, cond, target_sparsity), 0)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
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
                ax.text(j, i, f'{val:.1f}%', ha='center', va='center', color=color, fontsize=10)
        
        ax.set_title(f'Mask Type Comparison @ {int(target_sparsity*100)}% Sparsity\n{MODEL_NAMES.get(model, model)}', 
                    fontsize=12, fontweight='bold')
        
        plt.colorbar(im, ax=ax, label='Accuracy (%)', shrink=0.8)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'mask_transfer_heatmap_{model}.png')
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
                                   comp_results: Dict[str, dict],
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
    lines.append("")
    
    # Conditions
    lines.append("CONDITIONS TESTED:")
    lines.append("-" * 60)
    lines.append("  Baseline:            Fresh model, no mask (random ~50% accuracy)")
    lines.append("  Mask Only:           Fresh model + mask applied, no training")
    lines.append("  Mask + Fine-tune:    Fresh model + mask + fine-tuning")
    lines.append("")
    
    # =========================================================================
    # BASIC RESULTS
    # =========================================================================
    lines.append("")
    lines.append("=" * 120)
    lines.append("BASIC MASK TRANSFER RESULTS")
    lines.append("=" * 120)
    
    for model in basic_results.keys():
        lines.append(f"\n{'#' * 80}")
        lines.append(f"# MODEL: {MODEL_NAMES.get(model, model).upper()}")
        lines.append(f"{'#' * 80}")
        
        lines.append(f"\n{'Sparsity':<12} {'Baseline':>15} {'Mask Only':>15} {'Mask+FT':>15} {'Δ(Mask-Base)':>15} {'Δ(FT-Mask)':>15}")
        lines.append("-" * 90)
        
        for sp_key in sorted(basic_results[model].keys()):
            data = basic_results[model][sp_key]
            metrics = extract_basic_metrics(data)
            
            sparsity = int(sp_key.replace('sp', ''))
            baseline = metrics.get('baseline', {}).get('accuracy', 0)
            mask_only = metrics.get('masked_no_finetune', {}).get('accuracy', 0)
            mask_ft = metrics.get('masked_with_finetune', {}).get('accuracy', 0)
            
            delta_mask = mask_only - baseline
            delta_ft = mask_ft - mask_only
            
            lines.append(f"{sparsity:>10}% {baseline:>14.1f}% {mask_only:>14.1f}% {mask_ft:>14.1f}% "
                        f"{delta_mask:>+14.1f}% {delta_ft:>+14.1f}%")
    
    # =========================================================================
    # KEY FINDINGS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("KEY FINDINGS")
    lines.append("=" * 120)
    
    for model in basic_results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 60)
        
        # Calculate averages
        mask_improvements = []
        ft_improvements = []
        final_accs = []
        
        for sp_key in basic_results[model].keys():
            data = basic_results[model][sp_key]
            metrics = extract_basic_metrics(data)
            
            baseline = metrics.get('baseline', {}).get('accuracy', 50)
            mask_only = metrics.get('masked_no_finetune', {}).get('accuracy', 50)
            mask_ft = metrics.get('masked_with_finetune', {}).get('accuracy', 50)
            
            mask_improvements.append(mask_only - baseline)
            ft_improvements.append(mask_ft - mask_only)
            final_accs.append(mask_ft)
        
        avg_mask_imp = np.mean(mask_improvements) if mask_improvements else 0
        avg_ft_imp = np.mean(ft_improvements) if ft_improvements else 0
        avg_final = np.mean(final_accs) if final_accs else 0
        
        lines.append(f"\n  1. INHERENT IMPORTANCE (Mask Only vs Baseline):")
        if avg_mask_imp > 1:
            lines.append(f"     ✓ WPP-SE masks provide {avg_mask_imp:+.1f}% improvement on average")
            lines.append(f"       → Masks identify inherently important components")
        elif avg_mask_imp < -1:
            lines.append(f"     ✗ WPP-SE masks reduce accuracy by {avg_mask_imp:.1f}% on average")
            lines.append(f"       → Masks do NOT preserve inherent importance")
        else:
            lines.append(f"     ~ WPP-SE masks have minimal effect ({avg_mask_imp:+.1f}%)")
            lines.append(f"       → No significant inherent importance signal")
        
        lines.append(f"\n  2. RECOVERABILITY (Mask+FT vs Mask Only):")
        lines.append(f"     Fine-tuning improves accuracy by {avg_ft_imp:+.1f}% on average")
        if avg_ft_imp > 20:
            lines.append(f"     → Masked components CAN be effectively retrained")
        else:
            lines.append(f"     → Limited recovery possible through fine-tuning")
        
        lines.append(f"\n  3. FINAL PERFORMANCE:")
        lines.append(f"     Average accuracy after mask + fine-tune: {avg_final:.1f}%")
    
    # =========================================================================
    # COMPREHENSIVE RESULTS (if available)
    # =========================================================================
    if comp_results:
        lines.append("")
        lines.append("")
        lines.append("=" * 120)
        lines.append("COMPREHENSIVE MASK TYPE COMPARISON")
        lines.append("=" * 120)
        
        for model, data in comp_results.items():
            results_data = data.get('results', [])
            
            if not results_data:
                continue
            
            lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
            lines.append("-" * 60)
            
            # Group by sparsity
            by_sparsity = defaultdict(list)
            for r in results_data:
                by_sparsity[r.get('sparsity', 0.5)].append(r)
            
            for sparsity in sorted(by_sparsity.keys()):
                lines.append(f"\n  @ {int(sparsity*100)}% Sparsity:")
                
                # Build comparison table
                mask_types = {}
                for r in by_sparsity[sparsity]:
                    mt = r.get('mask_type', 'unknown')
                    cond = r.get('condition', 'unknown')
                    acc = r.get('accuracy', 0)
                    
                    if mt not in mask_types:
                        mask_types[mt] = {}
                    mask_types[mt][cond] = acc
                
                # Print comparison
                for mt, cond_accs in mask_types.items():
                    lines.append(f"    {MASK_NAMES.get(mt, mt)}:")
                    for cond, acc in sorted(cond_accs.items()):
                        lines.append(f"      {CONDITION_NAMES.get(cond, cond)}: {acc:.1f}%")
    
    # =========================================================================
    # CONCLUSIONS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("CONCLUSIONS")
    lines.append("=" * 120)
    lines.append("""
  Based on the mask transfer experiments:

  1. If Mask Only >> Baseline:
     WPP-SE identifies genuinely important components that provide value
     even without task-specific training.

  2. If Mask Only ≈ Baseline but Mask+FT >> Mask Only:
     WPP-SE identifies components that are easy to retrain, but don't
     have inherent importance.

  3. If WPP-SE >> Random masks:
     Learned gating provides value over random selection.

  4. If WPP-SE ≈ Magnitude masks:
     Weight magnitude is a sufficient heuristic; learned gating may
     not provide significant additional benefit.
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
    
    if basic_results:
        print("\n[1/6] Basic comparison bars...")
        plot_basic_comparison(basic_results, args.output_dir)
        
        print("\n[2/6] Sparsity progression...")
        plot_sparsity_progression(basic_results, args.output_dir)
        
        print("\n[3/6] Improvement bars...")
        plot_improvement_bars(basic_results, args.output_dir)
        
        print("\n[4/6] Inherent importance analysis...")
        plot_inherent_importance(basic_results, args.output_dir)
    
    if comp_results:
        print("\n[5/6] Comprehensive comparison...")
        plot_comprehensive_comparison(comp_results, args.output_dir)
        plot_mask_type_comparison_heatmap(comp_results, args.output_dir)
    
    print("\n[6/6] Reports and tables...")
    if basic_results:
        generate_summary_table(basic_results, args.output_dir)
    generate_comprehensive_report(basic_results, comp_results, args.output_dir)
    
    print("\n" + "=" * 60)
    print("DONE! All figures saved to:", args.output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()