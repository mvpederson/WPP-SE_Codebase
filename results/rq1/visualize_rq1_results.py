#!/usr/bin/env python3
"""
visualize_rq1_results.py
========================

Generate figures from RQ1 experiment results.

Produces:
1. Accuracy vs Sparsity curves (all methods)
2. Privacy-Utility tradeoff (MI gap vs Accuracy)
3. Method comparison bar charts
4. Ablation study visualization
5. Per-model comparison
6. Comprehensive metrics heatmap

Usage:
    python visualize_rq1_results.py --results_dir . --output_dir figures/
"""

import argparse
import json
import os
import glob
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'wpp_se': '#2ecc71',           # Green
    'magnitude': '#3498db',         # Blue
    'random': '#e74c3c',            # Red
    'structured': '#9b59b6',        # Purple
    'factorization': '#f39c12',     # Orange
    'distillation': '#1abc9c',      # Teal
    'ablation_gates_only': '#e67e22',      # Dark orange
    'ablation_projection_only': '#16a085', # Dark teal
    'ablation_random_gates': '#c0392b',    # Dark red
    'ablation_no_privacy': '#7f8c8d',      # Gray
    'dense': '#34495e',             # Dark gray
}

MARKERS = {
    'wpp_se': 'o',
    'magnitude': 's',
    'random': '^',
    'structured': 'D',
    'factorization': 'v',
    'distillation': 'p',
    'ablation_gates_only': '<',
    'ablation_projection_only': '>',
    'ablation_random_gates': 'x',
    'ablation_no_privacy': '*',
    'dense': 'h',
}

METHOD_NAMES = {
    'wpp_se': 'WPP-SE (Ours)',
    'magnitude': 'Magnitude Pruning',
    'random': 'Random Pruning',
    'structured': 'Structured Pruning',
    'factorization': 'Low-Rank Factorization',
    'distillation': 'Knowledge Distillation',
    'ablation_gates_only': 'Gates Only',
    'ablation_projection_only': 'Projection Only',
    'ablation_random_gates': 'Random Gates',
    'ablation_no_privacy': 'No Privacy (Baseline)',
    'dense': 'Dense (No Compression)',
}

MODEL_NAMES = {
    'bert': 'BERT-base',
    'gpt2': 'GPT-2 Medium',
    'pythia': 'Pythia-410M',
}


def load_results(results_dir: str) -> Dict[str, Dict[str, dict]]:
    """
    Load all RQ1 result JSON files.
    
    Returns: {model: {method: data}}
    """
    results = defaultdict(dict)
    
    pattern = os.path.join(results_dir, "rq1_*.json")
    files = glob.glob(pattern)
    
    print(f"Found {len(files)} result files in {results_dir}")
    
    for filepath in files:
        filename = os.path.basename(filepath)
        
        # Skip aggregate/summary files
        if filename in ['rq1_results.json', 'rq1_all_results.json']:
            print(f"  Skipping aggregate file: {filename}")
            continue
        
        # Parse filename: rq1_{method}_{model}.json
        # Handle special cases like rq1_structured_bert_fixed.json
        name_part = filename.replace("rq1_", "").replace(".json", "")
        
        # Known models
        known_models = ['bert', 'gpt2', 'pythia']
        
        model = None
        method = None
        
        # Try to find model at the end
        for m in known_models:
            if name_part.endswith(f"_{m}"):
                model = m
                method = name_part[:-len(f"_{m}")]
                break
            elif name_part.endswith(f"_{m}_fixed"):
                model = m
                method = name_part[:-len(f"_{m}_fixed")]
                break
        
        if model is None:
            # Try splitting on last underscore
            parts = name_part.rsplit("_", 1)
            if len(parts) == 2:
                method, model = parts
            else:
                print(f"  Skipping unknown format: {filename}")
                continue
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Validate data has usable content
            sparsities, accuracies, _ = extract_curves(data)
            if not sparsities:
                print(f"  Skipping empty/invalid: {filename}")
                continue
                
            results[model][method] = data
            print(f"  Loaded: {filename} -> {model}/{method} ({len(sparsities)} points)")
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    return dict(results)


def extract_curves(data: dict) -> Tuple[List[float], List[float], List[float]]:
    """Extract sparsity, accuracy, and MI gap curves from result data."""
    sparsities = []
    accuracies = []
    mi_gaps = []
    
    # Handle different formats
    if isinstance(data, list):
        results_list = data
    elif isinstance(data, dict):
        results_list = data.get('results', [])
    else:
        return [], [], []
    
    for r in results_list:
        if not isinstance(r, dict):
            continue
            
        # Get sparsity - prefer actual over target
        sp = r.get('actual_sparsity', r.get('target_sparsity', 0))
        # Handle equivalent_sparsity for factorization
        if 'equivalent_sparsity' in r:
            sp = r['equivalent_sparsity']
        
        # Get accuracy
        acc = r.get('val_acc', 0)
        if 'metrics' in r and isinstance(r['metrics'], dict) and 'accuracy' in r['metrics']:
            acc = r['metrics']['accuracy']
        
        # Get MI gap
        mi = r.get('mi_proxy_abs_entropy_gap', 0)
        
        sparsities.append(sp)
        accuracies.append(acc)
        mi_gaps.append(mi)
    
    # Sort by sparsity
    if sparsities:
        sorted_indices = np.argsort(sparsities)
        sparsities = [sparsities[i] for i in sorted_indices]
        accuracies = [accuracies[i] for i in sorted_indices]
        mi_gaps = [mi_gaps[i] for i in sorted_indices]
    
    return sparsities, accuracies, mi_gaps


def plot_accuracy_vs_sparsity(results: Dict[str, Dict[str, dict]], 
                               output_dir: str,
                               model_filter: Optional[str] = None):
    """
    Plot accuracy vs sparsity for all methods.
    One figure per model, or combined if model_filter is None.
    """
    models = [model_filter] if model_filter else list(results.keys())
    
    for model in models:
        if model not in results:
            continue
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for method, data in results[model].items():
            sparsities, accuracies, _ = extract_curves(data)
            
            if not sparsities:
                continue
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            # Convert to percentages
            sp_pct = [s * 100 for s in sparsities]
            
            ax.plot(sp_pct, accuracies, 
                   color=color, marker=marker, markersize=8,
                   linewidth=2, label=label)
        
        ax.set_xlabel('Sparsity (%)', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(f'Accuracy vs Sparsity - {MODEL_NAMES.get(model, model)}', fontsize=14)
        ax.legend(loc='lower left', fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_ylim(40, 100)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'accuracy_vs_sparsity_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_privacy_utility_tradeoff(results: Dict[str, Dict[str, dict]], 
                                   output_dir: str):
    """
    Plot MI gap vs Accuracy (privacy-utility tradeoff).
    Lower MI gap = better privacy, higher accuracy = better utility.
    """
    for model in results.keys():
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for method, data in results[model].items():
            sparsities, accuracies, mi_gaps = extract_curves(data)
            
            if not sparsities or not mi_gaps:
                continue
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            # Plot each sparsity point
            scatter = ax.scatter(mi_gaps, accuracies, 
                               c=sparsities, cmap='viridis',
                               marker=marker, s=100, 
                               edgecolors=color, linewidths=2,
                               label=label, alpha=0.8)
            
            # Connect points with line
            ax.plot(mi_gaps, accuracies, color=color, alpha=0.3, linewidth=1)
        
        ax.set_xlabel('MI Gap (lower = better privacy)', fontsize=12)
        ax.set_ylabel('Accuracy (%) (higher = better utility)', fontsize=12)
        ax.set_title(f'Privacy-Utility Tradeoff - {MODEL_NAMES.get(model, model)}', fontsize=14)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Add colorbar for sparsity
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Sparsity', fontsize=10)
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'privacy_utility_tradeoff_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_method_comparison_bars(results: Dict[str, Dict[str, dict]], 
                                 output_dir: str,
                                 target_sparsity: float = 0.5):
    """
    Bar chart comparing methods at a fixed sparsity level.
    """
    for model in results.keys():
        methods = []
        accuracies = []
        mi_gaps = []
        colors = []
        
        for method, data in results[model].items():
            sparsities, accs, mis = extract_curves(data)
            
            # Find closest sparsity to target
            if not sparsities:
                continue
            
            idx = np.argmin([abs(s - target_sparsity) for s in sparsities])
            
            # Only include if reasonably close to target
            if abs(sparsities[idx] - target_sparsity) < 0.2:
                methods.append(METHOD_NAMES.get(method, method))
                accuracies.append(accs[idx])
                mi_gaps.append(mis[idx])
                colors.append(COLORS.get(method, '#333333'))
        
        if not methods:
            continue
        
        # Sort by accuracy
        sorted_indices = np.argsort(accuracies)[::-1]
        methods = [methods[i] for i in sorted_indices]
        accuracies = [accuracies[i] for i in sorted_indices]
        mi_gaps = [mi_gaps[i] for i in sorted_indices]
        colors = [colors[i] for i in sorted_indices]
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Accuracy bars
        y_pos = np.arange(len(methods))
        ax1.barh(y_pos, accuracies, color=colors, alpha=0.8)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(methods)
        ax1.set_xlabel('Accuracy (%)', fontsize=12)
        ax1.set_title(f'Accuracy at ~{int(target_sparsity*100)}% Sparsity', fontsize=12)
        ax1.set_xlim(40, 100)
        
        # Add value labels
        for i, v in enumerate(accuracies):
            ax1.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)
        
        # MI gap bars (lower is better, so reverse color intensity)
        ax2.barh(y_pos, mi_gaps, color=colors, alpha=0.8)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(methods)
        ax2.set_xlabel('MI Gap (lower = better privacy)', fontsize=12)
        ax2.set_title(f'Privacy (MI Gap) at ~{int(target_sparsity*100)}% Sparsity', fontsize=12)
        
        # Add value labels
        for i, v in enumerate(mi_gaps):
            ax2.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=9)
        
        fig.suptitle(f'Method Comparison - {MODEL_NAMES.get(model, model)}', fontsize=14)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'method_comparison_{model}_sp{int(target_sparsity*100)}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_ablation_study(results: Dict[str, Dict[str, dict]], 
                        output_dir: str):
    """
    Plot ablation study results comparing WPP-SE components.
    """
    ablation_methods = ['wpp_se', 'ablation_gates_only', 'ablation_projection_only', 
                       'ablation_random_gates', 'ablation_no_privacy']
    
    for model in results.keys():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        for method in ablation_methods:
            if method not in results[model]:
                continue
            
            data = results[model][method]
            sparsities, accuracies, mi_gaps = extract_curves(data)
            
            if not sparsities:
                continue
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            sp_pct = [s * 100 for s in sparsities]
            
            ax1.plot(sp_pct, accuracies, color=color, marker=marker,
                    linewidth=2, markersize=8, label=label)
            ax2.plot(sp_pct, mi_gaps, color=color, marker=marker,
                    linewidth=2, markersize=8, label=label)
        
        ax1.set_xlabel('Sparsity (%)', fontsize=12)
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy', fontsize=12)
        ax1.legend(loc='lower left', fontsize=9)
        ax1.set_xlim(0, 100)
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Sparsity (%)', fontsize=12)
        ax2.set_ylabel('MI Gap', fontsize=12)
        ax2.set_title('Privacy (MI Gap - lower is better)', fontsize=12)
        ax2.legend(loc='upper left', fontsize=9)
        ax2.set_xlim(0, 100)
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(f'Ablation Study - {MODEL_NAMES.get(model, model)}', fontsize=14)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'ablation_study_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_wpp_se_vs_baselines(results: Dict[str, Dict[str, dict]], 
                              output_dir: str):
    """
    Direct comparison of WPP-SE vs magnitude/random pruning.
    """
    baseline_methods = ['wpp_se', 'magnitude', 'random']
    
    fig, axes = plt.subplots(1, len(results), figsize=(5*len(results), 5))
    if len(results) == 1:
        axes = [axes]
    
    for ax, model in zip(axes, results.keys()):
        for method in baseline_methods:
            if method not in results[model]:
                continue
            
            data = results[model][method]
            sparsities, accuracies, _ = extract_curves(data)
            
            if not sparsities:
                continue
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            sp_pct = [s * 100 for s in sparsities]
            
            ax.plot(sp_pct, accuracies, color=color, marker=marker,
                   linewidth=2.5, markersize=10, label=label)
        
        ax.set_xlabel('Sparsity (%)', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(MODEL_NAMES.get(model, model), fontsize=12)
        ax.legend(loc='lower left', fontsize=10)
        ax.set_xlim(0, 100)
        ax.set_ylim(40, 100)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle('WPP-SE vs Pruning Baselines', fontsize=14, y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'wpp_se_vs_baselines.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_metrics_heatmap(results: Dict[str, Dict[str, dict]], 
                         output_dir: str,
                         target_sparsity: float = 0.5):
    """
    Heatmap of comprehensive metrics across methods.
    """
    metrics_to_show = ['accuracy', 'f1_macro', 'mcc', 'roc_auc', 'balanced_accuracy']
    
    for model in results.keys():
        methods = []
        metric_values = {m: [] for m in metrics_to_show}
        
        for method, data in results[model].items():
            sparsities, _, _ = extract_curves(data)
            results_list = data.get('results', [])
            
            if not sparsities:
                continue
            
            # Find closest sparsity to target
            idx = np.argmin([abs(s - target_sparsity) for s in sparsities])
            
            if abs(sparsities[idx] - target_sparsity) > 0.2:
                continue
            
            result = results_list[idx]
            metrics = result.get('metrics', {})
            
            if not metrics:
                continue
            
            methods.append(METHOD_NAMES.get(method, method))
            for m in metrics_to_show:
                val = metrics.get(m, 0)
                # Normalize accuracy-like metrics to 0-1 if needed
                if m == 'accuracy' and val > 1:
                    val = val / 100
                metric_values[m].append(val)
        
        if not methods:
            continue
        
        # Create heatmap data
        data_matrix = np.array([metric_values[m] for m in metrics_to_show])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', vmin=0.5, vmax=1.0)
        
        # Labels
        ax.set_xticks(np.arange(len(methods)))
        ax.set_yticks(np.arange(len(metrics_to_show)))
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels([m.replace('_', ' ').title() for m in metrics_to_show], fontsize=10)
        
        # Add value annotations
        for i in range(len(metrics_to_show)):
            for j in range(len(methods)):
                val = data_matrix[i, j]
                text_color = 'white' if val < 0.7 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center', 
                       color=text_color, fontsize=9)
        
        ax.set_title(f'Metrics Comparison at ~{int(target_sparsity*100)}% Sparsity - {MODEL_NAMES.get(model, model)}', 
                    fontsize=12)
        
        plt.colorbar(im, ax=ax, label='Score')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'metrics_heatmap_{model}_sp{int(target_sparsity*100)}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_cross_model_comparison(results: Dict[str, Dict[str, dict]], 
                                 output_dir: str):
    """
    Compare WPP-SE performance across different models.
    """
    if 'wpp_se' not in results.get(list(results.keys())[0], {}):
        print("No WPP-SE results found for cross-model comparison")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for model in results.keys():
        if 'wpp_se' not in results[model]:
            continue
        
        data = results[model]['wpp_se']
        sparsities, accuracies, _ = extract_curves(data)
        
        if not sparsities:
            continue
        
        sp_pct = [s * 100 for s in sparsities]
        label = MODEL_NAMES.get(model, model)
        
        ax.plot(sp_pct, accuracies, marker='o', linewidth=2, markersize=8, label=label)
    
    ax.set_xlabel('Sparsity (%)', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('WPP-SE Performance Across Models', fontsize=14)
    ax.legend(loc='lower left', fontsize=10)
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'cross_model_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def generate_summary_table(results: Dict[str, Dict[str, dict]], 
                           output_dir: str,
                           target_sparsity: float = 0.5):
    """
    Generate a summary table as text and LaTeX.
    """
    lines = []
    latex_lines = []
    
    lines.append("=" * 100)
    lines.append(f"RQ1 RESULTS SUMMARY (at ~{int(target_sparsity*100)}% sparsity)")
    lines.append("=" * 100)
    
    latex_lines.append("\\begin{table}[h]")
    latex_lines.append("\\centering")
    latex_lines.append(f"\\caption{{RQ1 Results at ~{int(target_sparsity*100)}\\% Sparsity}}")
    latex_lines.append("\\begin{tabular}{l" + "ccc" * len(results) + "}")
    latex_lines.append("\\toprule")
    
    # Header
    header = ["Method"]
    for model in results.keys():
        header.extend([f"{MODEL_NAMES.get(model, model)} Acc", "MI Gap", "Sparsity"])
    
    lines.append(" | ".join(f"{h:>15}" for h in header))
    lines.append("-" * 100)
    
    latex_header = "Method"
    for model in results.keys():
        latex_header += f" & \\multicolumn{{3}}{{c}}{{{MODEL_NAMES.get(model, model)}}}"
    latex_lines.append(latex_header + " \\\\")
    latex_lines.append(" & " + " & ".join(["Acc", "MI", "Sp"] * len(results)) + " \\\\")
    latex_lines.append("\\midrule")
    
    # Collect all methods
    all_methods = set()
    for model_data in results.values():
        all_methods.update(model_data.keys())
    
    for method in sorted(all_methods):
        row = [METHOD_NAMES.get(method, method)[:15]]
        latex_row = [METHOD_NAMES.get(method, method)]
        
        for model in results.keys():
            if method not in results[model]:
                row.extend(["--", "--", "--"])
                latex_row.extend(["--", "--", "--"])
                continue
            
            data = results[model][method]
            sparsities, accuracies, mi_gaps = extract_curves(data)
            
            if not sparsities:
                row.extend(["--", "--", "--"])
                latex_row.extend(["--", "--", "--"])
                continue
            
            idx = np.argmin([abs(s - target_sparsity) for s in sparsities])
            
            row.append(f"{accuracies[idx]:.1f}%")
            row.append(f"{mi_gaps[idx]:.4f}")
            row.append(f"{sparsities[idx]*100:.1f}%")
            
            latex_row.append(f"{accuracies[idx]:.1f}")
            latex_row.append(f"{mi_gaps[idx]:.3f}")
            latex_row.append(f"{sparsities[idx]*100:.0f}")
        
        lines.append(" | ".join(f"{r:>15}" for r in row))
        latex_lines.append(" & ".join(latex_row) + " \\\\")
    
    lines.append("=" * 100)
    
    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")
    
    # Save text summary
    summary_text = "\n".join(lines)
    output_path = os.path.join(output_dir, 'summary_table.txt')
    with open(output_path, 'w') as f:
        f.write(summary_text)
    print(f"Saved: {output_path}")
    print(summary_text)
    
    # Save LaTeX
    latex_text = "\n".join(latex_lines)
    output_path = os.path.join(output_dir, 'summary_table.tex')
    with open(output_path, 'w') as f:
        f.write(latex_text)
    print(f"Saved: {output_path}")


def plot_per_sparsity_comparison(results: Dict[str, Dict[str, dict]], 
                                  output_dir: str):
    """
    Create comprehensive comparison at each sparsity level.
    Shows all methods side-by-side at 10%, 30%, 50%, 70%, 85% sparsity.
    """
    target_sparsities = [0.1, 0.3, 0.5, 0.7, 0.85]
    
    for model in results.keys():
        # Collect data for all methods at all sparsity levels
        method_data = {}
        
        for method, data in results[model].items():
            sparsities, accuracies, mi_gaps = extract_curves(data)
            if not sparsities:
                continue
            
            method_data[method] = {
                'sparsities': sparsities,
                'accuracies': accuracies,
                'mi_gaps': mi_gaps
            }
        
        if not method_data:
            continue
        
        # Create figure with subplots for each sparsity level
        fig, axes = plt.subplots(2, len(target_sparsities), figsize=(4*len(target_sparsities), 10))
        
        for sp_idx, target_sp in enumerate(target_sparsities):
            ax_acc = axes[0, sp_idx]
            ax_mi = axes[1, sp_idx]
            
            methods_at_sp = []
            accs_at_sp = []
            mis_at_sp = []
            colors_at_sp = []
            actual_sps = []
            
            for method, mdata in method_data.items():
                # Find closest sparsity
                idx = np.argmin([abs(s - target_sp) for s in mdata['sparsities']])
                actual_sp = mdata['sparsities'][idx]
                
                # Only include if within 15% of target
                if abs(actual_sp - target_sp) <= 0.15:
                    methods_at_sp.append(METHOD_NAMES.get(method, method))
                    accs_at_sp.append(mdata['accuracies'][idx])
                    mis_at_sp.append(mdata['mi_gaps'][idx])
                    colors_at_sp.append(COLORS.get(method, '#333333'))
                    actual_sps.append(actual_sp)
            
            if not methods_at_sp:
                ax_acc.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax_acc.transAxes)
                ax_mi.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax_mi.transAxes)
                continue
            
            # Sort by accuracy (descending)
            sorted_idx = np.argsort(accs_at_sp)[::-1]
            methods_at_sp = [methods_at_sp[i] for i in sorted_idx]
            accs_at_sp = [accs_at_sp[i] for i in sorted_idx]
            mis_at_sp = [mis_at_sp[i] for i in sorted_idx]
            colors_at_sp = [colors_at_sp[i] for i in sorted_idx]
            actual_sps = [actual_sps[i] for i in sorted_idx]
            
            y_pos = np.arange(len(methods_at_sp))
            
            # Accuracy bars
            bars1 = ax_acc.barh(y_pos, accs_at_sp, color=colors_at_sp, alpha=0.8)
            ax_acc.set_yticks(y_pos)
            ax_acc.set_yticklabels(methods_at_sp, fontsize=8)
            ax_acc.set_xlabel('Accuracy (%)', fontsize=9)
            ax_acc.set_title(f'~{int(target_sp*100)}% Sparsity', fontsize=11, fontweight='bold')
            ax_acc.set_xlim(40, 100)
            
            # Add value labels
            for i, (v, sp) in enumerate(zip(accs_at_sp, actual_sps)):
                ax_acc.text(v + 0.5, i, f'{v:.1f}', va='center', fontsize=7)
            
            # MI gap bars
            bars2 = ax_mi.barh(y_pos, mis_at_sp, color=colors_at_sp, alpha=0.8)
            ax_mi.set_yticks(y_pos)
            ax_mi.set_yticklabels(methods_at_sp, fontsize=8)
            ax_mi.set_xlabel('MI Gap (lower=better)', fontsize=9)
            
            # Add value labels
            for i, v in enumerate(mis_at_sp):
                ax_mi.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=7)
        
        axes[0, 0].set_ylabel('Accuracy Comparison', fontsize=10)
        axes[1, 0].set_ylabel('Privacy (MI Gap) Comparison', fontsize=10)
        
        fig.suptitle(f'Per-Sparsity Method Comparison - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'per_sparsity_comparison_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_sparsity_detailed_table(results: Dict[str, Dict[str, dict]], 
                                  output_dir: str):
    """
    Generate detailed tables showing all metrics at each sparsity level.
    """
    target_sparsities = [0.1, 0.3, 0.5, 0.7, 0.85]
    
    for model in results.keys():
        lines = []
        lines.append("=" * 120)
        lines.append(f"DETAILED RESULTS BY SPARSITY - {MODEL_NAMES.get(model, model)}")
        lines.append("=" * 120)
        
        for target_sp in target_sparsities:
            lines.append(f"\n{'─' * 120}")
            lines.append(f"TARGET SPARSITY: {int(target_sp*100)}%")
            lines.append(f"{'─' * 120}")
            lines.append(f"{'Method':<25} {'Actual Sp':>10} {'Accuracy':>10} {'F1':>10} {'MCC':>10} {'ROC-AUC':>10} {'MI Gap':>10}")
            lines.append("-" * 120)
            
            rows = []
            for method, data in results[model].items():
                sparsities, accuracies, mi_gaps = extract_curves(data)
                if not sparsities:
                    continue
                
                idx = np.argmin([abs(s - target_sp) for s in sparsities])
                actual_sp = sparsities[idx]
                
                if abs(actual_sp - target_sp) > 0.15:
                    continue
                
                # Get full metrics
                if isinstance(data, list):
                    result = data[idx]
                else:
                    result = data.get('results', [])[idx] if data.get('results') else {}
                
                metrics = result.get('metrics', {})
                
                acc = accuracies[idx]
                f1 = metrics.get('f1_macro', metrics.get('f1_weighted', 0))
                if isinstance(f1, float) and f1 < 1:
                    f1 *= 100
                mcc = metrics.get('mcc', 0)
                roc = metrics.get('roc_auc', 0)
                mi = mi_gaps[idx]
                
                rows.append((
                    acc,  # for sorting
                    METHOD_NAMES.get(method, method),
                    actual_sp,
                    acc,
                    f1,
                    mcc,
                    roc,
                    mi
                ))
            
            # Sort by accuracy descending
            rows.sort(key=lambda x: x[0], reverse=True)
            
            for _, method_name, actual_sp, acc, f1, mcc, roc, mi in rows:
                lines.append(f"{method_name:<25} {actual_sp*100:>9.1f}% {acc:>9.1f}% {f1:>9.1f}% {mcc:>10.3f} {roc:>10.3f} {mi:>10.4f}")
        
        lines.append("\n" + "=" * 120)
        
        # Save
        output_path = os.path.join(output_dir, f'detailed_by_sparsity_{model}.txt')
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        print(f"Saved: {output_path}")


def plot_comprehensive_grid(results: Dict[str, Dict[str, dict]], 
                            output_dir: str):
    """
    Create a comprehensive grid showing accuracy and MI gap for all methods
    across all sparsity levels in one figure per model.
    """
    for model in results.keys():
        # Get all unique sparsity levels across methods
        all_sparsities = set()
        for method, data in results[model].items():
            sparsities, _, _ = extract_curves(data)
            all_sparsities.update([round(s, 2) for s in sparsities])
        
        if not all_sparsities:
            continue
        
        sparsity_levels = sorted(all_sparsities)
        methods = list(results[model].keys())
        
        # Create data matrices
        acc_matrix = np.full((len(methods), len(sparsity_levels)), np.nan)
        mi_matrix = np.full((len(methods), len(sparsity_levels)), np.nan)
        
        for m_idx, method in enumerate(methods):
            data = results[model][method]
            sparsities, accuracies, mi_gaps = extract_curves(data)
            
            for sp, acc, mi in zip(sparsities, accuracies, mi_gaps):
                sp_rounded = round(sp, 2)
                if sp_rounded in sparsity_levels:
                    sp_idx = sparsity_levels.index(sp_rounded)
                    acc_matrix[m_idx, sp_idx] = acc
                    mi_matrix[m_idx, sp_idx] = mi
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(8, len(methods) * 0.5)))
        
        # Accuracy heatmap
        im1 = ax1.imshow(acc_matrix, cmap='RdYlGn', aspect='auto', vmin=50, vmax=95)
        ax1.set_xticks(np.arange(len(sparsity_levels)))
        ax1.set_yticks(np.arange(len(methods)))
        ax1.set_xticklabels([f'{s*100:.0f}%' for s in sparsity_levels], fontsize=9)
        ax1.set_yticklabels([METHOD_NAMES.get(m, m) for m in methods], fontsize=9)
        ax1.set_xlabel('Sparsity Level', fontsize=11)
        ax1.set_title('Accuracy (%)', fontsize=12, fontweight='bold')
        
        # Add annotations
        for i in range(len(methods)):
            for j in range(len(sparsity_levels)):
                val = acc_matrix[i, j]
                if not np.isnan(val):
                    color = 'white' if val < 70 else 'black'
                    ax1.text(j, i, f'{val:.1f}', ha='center', va='center', 
                            color=color, fontsize=8)
        
        plt.colorbar(im1, ax=ax1, shrink=0.8)
        
        # MI gap heatmap (reverse colormap - lower is better)
        im2 = ax2.imshow(mi_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=0.1)
        ax2.set_xticks(np.arange(len(sparsity_levels)))
        ax2.set_yticks(np.arange(len(methods)))
        ax2.set_xticklabels([f'{s*100:.0f}%' for s in sparsity_levels], fontsize=9)
        ax2.set_yticklabels([METHOD_NAMES.get(m, m) for m in methods], fontsize=9)
        ax2.set_xlabel('Sparsity Level', fontsize=11)
        ax2.set_title('MI Gap (lower = better privacy)', fontsize=12, fontweight='bold')
        
        # Add annotations
        for i in range(len(methods)):
            for j in range(len(sparsity_levels)):
                val = mi_matrix[i, j]
                if not np.isnan(val):
                    color = 'white' if val > 0.05 else 'black'
                    ax2.text(j, i, f'{val:.3f}', ha='center', va='center', 
                            color=color, fontsize=8)
        
        plt.colorbar(im2, ax=ax2, shrink=0.8)
        
        fig.suptitle(f'Comprehensive Results Grid - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'comprehensive_grid_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_delta_from_baseline(results: Dict[str, Dict[str, dict]], 
                              output_dir: str):
    """
    Show how much each method improves/degrades vs magnitude pruning baseline.
    """
    for model in results.keys():
        if 'magnitude' not in results[model]:
            continue
        
        baseline_data = results[model]['magnitude']
        baseline_sp, baseline_acc, baseline_mi = extract_curves(baseline_data)
        
        if not baseline_sp:
            continue
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        for method, data in results[model].items():
            if method == 'magnitude':
                continue
            
            sparsities, accuracies, mi_gaps = extract_curves(data)
            if not sparsities:
                continue
            
            # Calculate delta at each matching sparsity
            delta_acc = []
            delta_mi = []
            matched_sp = []
            
            for sp, acc, mi in zip(sparsities, accuracies, mi_gaps):
                # Find closest baseline sparsity
                idx = np.argmin([abs(s - sp) for s in baseline_sp])
                if abs(baseline_sp[idx] - sp) < 0.1:
                    delta_acc.append(acc - baseline_acc[idx])
                    delta_mi.append(mi - baseline_mi[idx])  # negative is better
                    matched_sp.append(sp * 100)
            
            if not matched_sp:
                continue
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            ax1.plot(matched_sp, delta_acc, color=color, marker=marker,
                    linewidth=2, markersize=8, label=label)
            ax2.plot(matched_sp, delta_mi, color=color, marker=marker,
                    linewidth=2, markersize=8, label=label)
        
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_xlabel('Sparsity (%)', fontsize=11)
        ax1.set_ylabel('Δ Accuracy vs Magnitude Pruning (%)', fontsize=11)
        ax1.set_title('Accuracy Improvement over Baseline', fontsize=12)
        ax1.legend(loc='lower left', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('Sparsity (%)', fontsize=11)
        ax2.set_ylabel('Δ MI Gap vs Magnitude Pruning', fontsize=11)
        ax2.set_title('Privacy Improvement (negative = better)', fontsize=12)
        ax2.legend(loc='upper left', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(f'Delta from Magnitude Pruning Baseline - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'delta_from_baseline_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def generate_comprehensive_report(results: Dict[str, Dict[str, dict]], 
                                   output_dir: str):
    """
    Generate a comprehensive text report with ALL results at ALL sparsity levels.
    """
    lines = []
    
    # Header
    lines.append("=" * 140)
    lines.append("RQ1: COMPREHENSIVE RESULTS REPORT")
    lines.append("Utility-Sparsity Tradeoff Experiments")
    lines.append("=" * 140)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Models: {', '.join(MODEL_NAMES.get(m, m) for m in results.keys())}")
    lines.append("")
    
    # Table of contents
    lines.append("TABLE OF CONTENTS")
    lines.append("-" * 40)
    lines.append("1. Executive Summary")
    lines.append("2. Per-Model Results")
    lines.append("3. Method Rankings by Sparsity")
    lines.append("4. Cross-Model Comparison")
    lines.append("5. Key Findings")
    lines.append("")
    
    # =========================================================================
    # 1. EXECUTIVE SUMMARY
    # =========================================================================
    lines.append("")
    lines.append("=" * 140)
    lines.append("1. EXECUTIVE SUMMARY")
    lines.append("=" * 140)
    
    for model in results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 60)
        
        # Find best method at each sparsity
        sparsity_targets = [0.1, 0.3, 0.5, 0.7, 0.85]
        
        for target_sp in sparsity_targets:
            best_method = None
            best_acc = 0
            best_actual_sp = 0
            
            for method, data in results[model].items():
                sparsities, accuracies, _ = extract_curves(data)
                if not sparsities:
                    continue
                
                idx = np.argmin([abs(s - target_sp) for s in sparsities])
                if abs(sparsities[idx] - target_sp) <= 0.15:
                    if accuracies[idx] > best_acc:
                        best_acc = accuracies[idx]
                        best_method = method
                        best_actual_sp = sparsities[idx]
            
            if best_method:
                lines.append(f"  @{int(target_sp*100)}% sparsity: {METHOD_NAMES.get(best_method, best_method)} "
                           f"({best_acc:.1f}% acc @ {best_actual_sp*100:.1f}% actual)")
    
    # =========================================================================
    # 2. PER-MODEL DETAILED RESULTS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 140)
    lines.append("2. PER-MODEL DETAILED RESULTS")
    lines.append("=" * 140)
    
    for model in results.keys():
        lines.append("")
        lines.append("")
        lines.append(f"{'#' * 140}")
        lines.append(f"# MODEL: {MODEL_NAMES.get(model, model).upper()}")
        lines.append(f"{'#' * 140}")
        
        # Get all methods for this model
        methods = list(results[model].keys())
        
        for method in sorted(methods):
            data = results[model][method]
            sparsities, accuracies, mi_gaps = extract_curves(data)
            
            if not sparsities:
                continue
            
            # Get full results list
            if isinstance(data, list):
                results_list = data
            else:
                results_list = data.get('results', [])
            
            lines.append("")
            lines.append(f"\n{'─' * 140}")
            lines.append(f"METHOD: {METHOD_NAMES.get(method, method)}")
            lines.append(f"{'─' * 140}")
            
            # Header
            lines.append(f"{'Target Sp':>12} {'Actual Sp':>12} {'Accuracy':>12} {'Bal Acc':>12} "
                        f"{'F1 Macro':>12} {'F1 Wtd':>12} {'Prec':>12} {'Recall':>12} "
                        f"{'MCC':>12} {'ROC-AUC':>12} {'MI Gap':>12}")
            lines.append("-" * 140)
            
            for i, (sp, acc, mi) in enumerate(zip(sparsities, accuracies, mi_gaps)):
                # Get metrics from results
                if i < len(results_list):
                    r = results_list[i]
                    metrics = r.get('metrics', {})
                    target_sp = r.get('target_sparsity', sp)
                    
                    bal_acc = metrics.get('balanced_accuracy', 0)
                    f1_macro = metrics.get('f1_macro', 0)
                    f1_wtd = metrics.get('f1_weighted', 0)
                    prec = metrics.get('precision_macro', 0)
                    recall = metrics.get('recall_macro', 0)
                    mcc = metrics.get('mcc', 0)
                    roc = metrics.get('roc_auc', 0)
                    
                    # Convert to percentages if needed
                    if f1_macro < 1:
                        f1_macro *= 100
                    if f1_wtd < 1:
                        f1_wtd *= 100
                    if prec < 1:
                        prec *= 100
                    if recall < 1:
                        recall *= 100
                    if bal_acc > 1:
                        pass  # already percentage
                    else:
                        bal_acc *= 100
                else:
                    target_sp = sp
                    bal_acc = f1_macro = f1_wtd = prec = recall = mcc = roc = 0
                
                lines.append(f"{target_sp*100:>11.1f}% {sp*100:>11.1f}% {acc:>11.1f}% {bal_acc:>11.1f}% "
                           f"{f1_macro:>11.1f}% {f1_wtd:>11.1f}% {prec:>11.1f}% {recall:>11.1f}% "
                           f"{mcc:>11.3f} {roc:>11.3f} {mi:>11.4f}")
            
            # Per-class breakdown if available
            if results_list and 'metrics' in results_list[0]:
                lines.append("")
                lines.append("  Per-Class F1 Scores:")
                for i, r in enumerate(results_list):
                    metrics = r.get('metrics', {})
                    per_class_f1 = metrics.get('per_class_f1', [])
                    sp = r.get('actual_sparsity', r.get('target_sparsity', 0))
                    if per_class_f1:
                        f1_str = ', '.join([f'Class {j}: {f*100:.1f}%' for j, f in enumerate(per_class_f1)])
                        lines.append(f"    @{sp*100:.0f}% sparsity: {f1_str}")
                
                # Confusion matrix for last sparsity
                last_metrics = results_list[-1].get('metrics', {})
                cm = last_metrics.get('confusion_matrix', [])
                if cm:
                    lines.append("")
                    lines.append(f"  Confusion Matrix (at highest sparsity):")
                    lines.append(f"    Predicted:    Class 0    Class 1")
                    for i, row in enumerate(cm):
                        lines.append(f"    Actual {i}:  {row[0]:>10}  {row[1]:>10}")
    
    # =========================================================================
    # 3. METHOD RANKINGS BY SPARSITY
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 140)
    lines.append("3. METHOD RANKINGS BY SPARSITY LEVEL")
    lines.append("=" * 140)
    
    sparsity_targets = [0.1, 0.3, 0.5, 0.7, 0.85]
    
    for model in results.keys():
        lines.append(f"\n\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("=" * 100)
        
        for target_sp in sparsity_targets:
            lines.append(f"\n  TARGET SPARSITY: {int(target_sp*100)}%")
            lines.append(f"  {'-' * 90}")
            lines.append(f"  {'Rank':<6} {'Method':<30} {'Accuracy':>12} {'MI Gap':>12} {'Actual Sp':>12}")
            lines.append(f"  {'-' * 90}")
            
            # Collect all methods at this sparsity
            method_results = []
            for method, data in results[model].items():
                sparsities, accuracies, mi_gaps = extract_curves(data)
                if not sparsities:
                    continue
                
                idx = np.argmin([abs(s - target_sp) for s in sparsities])
                if abs(sparsities[idx] - target_sp) <= 0.15:
                    method_results.append({
                        'method': method,
                        'acc': accuracies[idx],
                        'mi': mi_gaps[idx],
                        'sp': sparsities[idx]
                    })
            
            # Sort by accuracy
            method_results.sort(key=lambda x: x['acc'], reverse=True)
            
            for rank, mr in enumerate(method_results, 1):
                lines.append(f"  {rank:<6} {METHOD_NAMES.get(mr['method'], mr['method']):<30} "
                           f"{mr['acc']:>11.1f}% {mr['mi']:>11.4f} {mr['sp']*100:>11.1f}%")
    
    # =========================================================================
    # 4. CROSS-MODEL COMPARISON
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 140)
    lines.append("4. CROSS-MODEL COMPARISON (WPP-SE)")
    lines.append("=" * 140)
    
    # Build header row
    header_row = f"{'Sparsity':<12}"
    for model in results.keys():
        header_row += f" {MODEL_NAMES.get(model, model):>20}"
    lines.append(f"\n{header_row}")
    lines.append("-" * (12 + 21 * len(results)))
    
    for target_sp in sparsity_targets:
        row = f"{int(target_sp*100)}%:<12"
        row_data = [f"{int(target_sp*100)}%"]
        
        for model in results.keys():
            if 'wpp_se' in results[model]:
                sparsities, accuracies, _ = extract_curves(results[model]['wpp_se'])
                if sparsities:
                    idx = np.argmin([abs(s - target_sp) for s in sparsities])
                    if abs(sparsities[idx] - target_sp) <= 0.15:
                        row_data.append(f"{accuracies[idx]:.1f}%")
                    else:
                        row_data.append("--")
                else:
                    row_data.append("--")
            else:
                row_data.append("--")
        
        lines.append(f"{row_data[0]:<12}" + "".join(f" {d:>20}" for d in row_data[1:]))
    
    # =========================================================================
    # 5. KEY FINDINGS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 140)
    lines.append("5. KEY FINDINGS")
    lines.append("=" * 140)
    
    for model in results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 60)
        
        # Compare WPP-SE vs Magnitude at different sparsities
        if 'wpp_se' in results[model] and 'magnitude' in results[model]:
            wpp_sp, wpp_acc, wpp_mi = extract_curves(results[model]['wpp_se'])
            mag_sp, mag_acc, mag_mi = extract_curves(results[model]['magnitude'])
            
            lines.append("\n  WPP-SE vs Magnitude Pruning:")
            for target_sp in [0.3, 0.5, 0.7]:
                wpp_idx = np.argmin([abs(s - target_sp) for s in wpp_sp]) if wpp_sp else -1
                mag_idx = np.argmin([abs(s - target_sp) for s in mag_sp]) if mag_sp else -1
                
                if wpp_idx >= 0 and mag_idx >= 0:
                    if abs(wpp_sp[wpp_idx] - target_sp) <= 0.15 and abs(mag_sp[mag_idx] - target_sp) <= 0.15:
                        delta_acc = wpp_acc[wpp_idx] - mag_acc[mag_idx]
                        delta_mi = wpp_mi[wpp_idx] - mag_mi[mag_idx]
                        winner = "WPP-SE" if delta_acc > 0 else "Magnitude"
                        lines.append(f"    @{int(target_sp*100)}%: WPP-SE {wpp_acc[wpp_idx]:.1f}% vs Magnitude {mag_acc[mag_idx]:.1f}% "
                                   f"(Δ={delta_acc:+.1f}%, {winner} wins)")
        
        # Find collapse point (where accuracy drops below 60%)
        for method in ['wpp_se', 'magnitude', 'random']:
            if method in results[model]:
                sparsities, accuracies, _ = extract_curves(results[model][method])
                collapse_sp = None
                for sp, acc in zip(sparsities, accuracies):
                    if acc < 60:
                        collapse_sp = sp
                        break
                
                if collapse_sp:
                    lines.append(f"\n  {METHOD_NAMES.get(method, method)} collapse point: ~{collapse_sp*100:.0f}% sparsity")
                else:
                    lines.append(f"\n  {METHOD_NAMES.get(method, method)}: No collapse observed (maintains >60% accuracy)")
    
    # =========================================================================
    # FOOTER
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 140)
    lines.append("END OF REPORT")
    lines.append("=" * 140)
    
    # Save report
    report_text = "\n".join(lines)
    output_path = os.path.join(output_dir, 'comprehensive_report.txt')
    with open(output_path, 'w') as f:
        f.write(report_text)
    print(f"Saved: {output_path}")
    
    # Also print summary
    print("\n" + "=" * 60)
    print("REPORT SUMMARY")
    print("=" * 60)
    print(f"Total models: {len(results)}")
    for model in results.keys():
        print(f"  {MODEL_NAMES.get(model, model)}: {len(results[model])} methods")
    print(f"\nFull report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize RQ1 experiment results")
    parser.add_argument("--results_dir", type=str, default=".", 
                       help="Directory containing rq1_*.json files")
    parser.add_argument("--output_dir", type=str, default="figures",
                       help="Directory to save figures")
    parser.add_argument("--target_sparsity", type=float, default=0.5,
                       help="Target sparsity for bar charts and tables")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load results
    results = load_results(args.results_dir)
    
    if not results:
        print("No results found! Check --results_dir path.")
        return
    
    print(f"\nGenerating figures in {args.output_dir}...")
    
    # Generate all figures
    print("\n[1/12] Accuracy vs Sparsity curves...")
    plot_accuracy_vs_sparsity(results, args.output_dir)
    
    print("\n[2/12] Privacy-Utility tradeoff...")
    plot_privacy_utility_tradeoff(results, args.output_dir)
    
    print("\n[3/12] Method comparison bars...")
    plot_method_comparison_bars(results, args.output_dir, args.target_sparsity)
    
    print("\n[4/12] Ablation study...")
    plot_ablation_study(results, args.output_dir)
    
    print("\n[5/12] WPP-SE vs baselines...")
    plot_wpp_se_vs_baselines(results, args.output_dir)
    
    print("\n[6/12] Metrics heatmap...")
    plot_metrics_heatmap(results, args.output_dir, args.target_sparsity)
    
    print("\n[7/12] Cross-model comparison...")
    plot_cross_model_comparison(results, args.output_dir)
    
    print("\n[8/12] Summary table...")
    generate_summary_table(results, args.output_dir, args.target_sparsity)
    
    print("\n[9/12] Per-sparsity comparison...")
    plot_per_sparsity_comparison(results, args.output_dir)
    
    print("\n[10/12] Detailed sparsity tables...")
    plot_sparsity_detailed_table(results, args.output_dir)
    
    print("\n[11/12] Comprehensive grid...")
    plot_comprehensive_grid(results, args.output_dir)
    
    print("\n[12/13] Delta from baseline...")
    plot_delta_from_baseline(results, args.output_dir)
    
    print("\n[13/13] Comprehensive report...")
    generate_comprehensive_report(results, args.output_dir)
    
    print("\n" + "=" * 60)
    print("DONE! All figures saved to:", args.output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()