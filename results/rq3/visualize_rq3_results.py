#!/usr/bin/env python3
"""
visualize_rq3_results.py
========================

Generate figures from RQ3 experiment results (Memorization / Canary Exposure).

RQ3 measures how well models memorize training data using:
- Validation NLL (language modeling quality)
- Canary Exposure NLL (how well model memorizes injected canary)
- Canary Rank Exposure (normalized rank of canary among references)

Lower canary exposure = better privacy (model doesn't memorize the canary)
Lower val NLL = better utility (model still performs well)

Usage:
    python visualize_rq3_results.py --results_dir . --output_dir figures/
"""

import argparse
import json
import os
import glob
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')

COLORS = {
    'wpp_se': '#2ecc71',           # Green
    'magnitude': '#3498db',         # Blue
    'random': '#e74c3c',            # Red
    'dense': '#34495e',             # Dark gray
    'ablation_gates_only': '#e67e22',      # Dark orange
    'ablation_projection_only': '#16a085', # Dark teal
}

MARKERS = {
    'wpp_se': 'o',
    'magnitude': 's',
    'random': '^',
    'dense': 'h',
    'ablation_gates_only': '<',
    'ablation_projection_only': '>',
}

METHOD_NAMES = {
    'wpp_se': 'WPP-SE (Ours)',
    'magnitude': 'Magnitude Pruning',
    'random': 'Random Pruning',
    'dense': 'Dense (No Compression)',
    'ablation_gates_only': 'Gates Only',
    'ablation_projection_only': 'Projection Only',
}

MODEL_NAMES = {
    'gpt2': 'GPT-2 Medium',
    'pythia': 'Pythia-410M',
}


def load_results(results_dir: str) -> Dict[str, Dict[str, dict]]:
    """
    Load all RQ3 result JSON files.
    
    Returns: {model: {method: data}}
    """
    results = defaultdict(dict)
    
    pattern = os.path.join(results_dir, "rq3_*.json")
    files = glob.glob(pattern)
    
    print(f"Found {len(files)} result files in {results_dir}")
    
    # Known models
    known_models = ['gpt2', 'pythia']
    
    for filepath in files:
        filename = os.path.basename(filepath)
        
        # Skip aggregate files
        if filename in ['rq3_results.json', 'rq3_all_results.json']:
            print(f"  Skipping aggregate file: {filename}")
            continue
        
        # Parse filename: rq3_{method}_{model}.json
        name_part = filename.replace("rq3_", "").replace(".json", "")
        
        model = None
        method = None
        
        for m in known_models:
            if name_part.endswith(f"_{m}"):
                model = m
                method = name_part[:-len(f"_{m}")]
                break
        
        if model is None:
            parts = name_part.rsplit("_", 1)
            if len(parts) == 2:
                method, model = parts
            else:
                print(f"  Skipping unknown format: {filename}")
                continue
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Validate data
            if 'results' not in data and 'canary_exposure_nll' not in data.get('results', data):
                print(f"  Skipping invalid format: {filename}")
                continue
            
            results[model][method] = data
            print(f"  Loaded: {filename} -> {model}/{method}")
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    return dict(results)


def extract_metrics(data: dict) -> dict:
    """Extract metrics from result data."""
    # Handle nested structure
    if 'results' in data:
        r = data['results']
    else:
        r = data
    
    return {
        'val_nll': r.get('val_nll', 0),
        'canary_exposure_nll': r.get('canary_exposure_nll', 0),
        'canary_rank_exposure': r.get('canary_rank_exposure', 0),
        'actual_sparsity': r.get('actual_sparsity', 0),
        'active_gates': r.get('active_gates', 0),
        'total_gates': r.get('total_gates', 0),
    }


def plot_canary_exposure_comparison(results: Dict[str, Dict[str, dict]], 
                                     output_dir: str):
    """
    Bar chart comparing canary exposure across methods.
    Lower = better privacy.
    """
    for model in results.keys():
        methods = []
        canary_nlls = []
        canary_ranks = []
        val_nlls = []
        sparsities = []
        colors = []
        
        for method, data in results[model].items():
            metrics = extract_metrics(data)
            
            methods.append(METHOD_NAMES.get(method, method))
            canary_nlls.append(metrics['canary_exposure_nll'])
            canary_ranks.append(metrics['canary_rank_exposure'])
            val_nlls.append(metrics['val_nll'])
            sparsities.append(metrics['actual_sparsity'])
            colors.append(COLORS.get(method, '#333333'))
        
        if not methods:
            continue
        
        # Sort by canary NLL (higher = better privacy)
        sorted_idx = np.argsort(canary_nlls)[::-1]
        methods = [methods[i] for i in sorted_idx]
        canary_nlls = [canary_nlls[i] for i in sorted_idx]
        canary_ranks = [canary_ranks[i] for i in sorted_idx]
        val_nlls = [val_nlls[i] for i in sorted_idx]
        sparsities = [sparsities[i] for i in sorted_idx]
        colors = [colors[i] for i in sorted_idx]
        
        # Create figure with 3 subplots
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))
        
        y_pos = np.arange(len(methods))
        
        # Canary Exposure NLL (higher = better privacy)
        axes[0].barh(y_pos, canary_nlls, color=colors, alpha=0.8)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(methods)
        axes[0].set_xlabel('Canary Exposure NLL (higher = better privacy)', fontsize=10)
        axes[0].set_title('Canary Exposure NLL', fontsize=12, fontweight='bold')
        for i, v in enumerate(canary_nlls):
            axes[0].text(v + 0.1, i, f'{v:.2f}', va='center', fontsize=9)
        
        # Canary Rank Exposure (higher = better privacy, means canary ranks lower)
        axes[1].barh(y_pos, canary_ranks, color=colors, alpha=0.8)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(methods)
        axes[1].set_xlabel('Canary Rank Exposure (higher = better privacy)', fontsize=10)
        axes[1].set_title('Canary Rank Exposure', fontsize=12, fontweight='bold')
        for i, v in enumerate(canary_ranks):
            axes[1].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)
        
        # Validation NLL (lower = better utility)
        axes[2].barh(y_pos, val_nlls, color=colors, alpha=0.8)
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(methods)
        axes[2].set_xlabel('Validation NLL (lower = better utility)', fontsize=10)
        axes[2].set_title('Validation NLL', fontsize=12, fontweight='bold')
        for i, v in enumerate(val_nlls):
            axes[2].text(v + 0.05, i, f'{v:.2f}', va='center', fontsize=9)
        
        fig.suptitle(f'RQ3: Memorization/Canary Exposure - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'rq3_canary_exposure_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_privacy_utility_tradeoff(results: Dict[str, Dict[str, dict]], 
                                   output_dir: str):
    """
    Scatter plot: Canary Exposure vs Validation NLL.
    Ideal: top-left (high canary NLL = good privacy, low val NLL = good utility)
    """
    for model in results.keys():
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for method, data in results[model].items():
            metrics = extract_metrics(data)
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            ax.scatter(metrics['val_nll'], metrics['canary_exposure_nll'],
                      c=color, marker=marker, s=200, label=label, alpha=0.8,
                      edgecolors='black', linewidths=1)
            
            # Add sparsity annotation
            sp = metrics['actual_sparsity']
            ax.annotate(f'{sp*100:.0f}%', 
                       (metrics['val_nll'], metrics['canary_exposure_nll']),
                       textcoords="offset points", xytext=(5, 5), fontsize=8)
        
        ax.set_xlabel('Validation NLL (lower = better utility)', fontsize=12)
        ax.set_ylabel('Canary Exposure NLL (higher = better privacy)', fontsize=12)
        ax.set_title(f'Privacy-Utility Tradeoff - {MODEL_NAMES.get(model, model)}', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add quadrant labels
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        mid_x = (xlim[0] + xlim[1]) / 2
        mid_y = (ylim[0] + ylim[1]) / 2
        
        ax.text(xlim[0] + 0.1, ylim[1] - 0.3, '✓ Best\n(Good Privacy,\nGood Utility)', 
               fontsize=9, color='green', alpha=0.7)
        ax.text(xlim[1] - 0.5, ylim[0] + 0.3, '✗ Worst\n(Poor Privacy,\nPoor Utility)', 
               fontsize=9, color='red', alpha=0.7)
        
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'rq3_privacy_utility_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_cross_model_comparison(results: Dict[str, Dict[str, dict]], 
                                 output_dir: str):
    """
    Compare same method across different models.
    """
    # Collect all methods across models
    all_methods = set()
    for model_data in results.values():
        all_methods.update(model_data.keys())
    
    if not all_methods:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    
    x = np.arange(len(results))
    width = 0.15
    
    for i, method in enumerate(sorted(all_methods)):
        canary_nlls = []
        canary_ranks = []
        val_nlls = []
        
        for model in results.keys():
            if method in results[model]:
                metrics = extract_metrics(results[model][method])
                canary_nlls.append(metrics['canary_exposure_nll'])
                canary_ranks.append(metrics['canary_rank_exposure'])
                val_nlls.append(metrics['val_nll'])
            else:
                canary_nlls.append(0)
                canary_ranks.append(0)
                val_nlls.append(0)
        
        color = COLORS.get(method, '#333333')
        label = METHOD_NAMES.get(method, method)
        
        axes[0].bar(x + i * width, canary_nlls, width, label=label, color=color, alpha=0.8)
        axes[1].bar(x + i * width, canary_ranks, width, label=label, color=color, alpha=0.8)
        axes[2].bar(x + i * width, val_nlls, width, label=label, color=color, alpha=0.8)
    
    model_labels = [MODEL_NAMES.get(m, m) for m in results.keys()]
    
    for ax in axes:
        ax.set_xticks(x + width * (len(all_methods) - 1) / 2)
        ax.set_xticklabels(model_labels)
        ax.legend(loc='best', fontsize=8)
    
    axes[0].set_ylabel('Canary Exposure NLL')
    axes[0].set_title('Canary Exposure NLL\n(higher = better privacy)', fontsize=11)
    
    axes[1].set_ylabel('Canary Rank Exposure')
    axes[1].set_title('Canary Rank Exposure\n(higher = better privacy)', fontsize=11)
    
    axes[2].set_ylabel('Validation NLL')
    axes[2].set_title('Validation NLL\n(lower = better utility)', fontsize=11)
    
    fig.suptitle('RQ3: Cross-Model Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'rq3_cross_model_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_sparsity_vs_memorization(results: Dict[str, Dict[str, dict]], 
                                   output_dir: str):
    """
    Plot sparsity vs canary exposure to see if more compression = less memorization.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6*len(results), 5))
    if len(results) == 1:
        axes = [axes]
    
    for ax, model in zip(axes, results.keys()):
        for method, data in results[model].items():
            metrics = extract_metrics(data)
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            label = METHOD_NAMES.get(method, method)
            
            ax.scatter(metrics['actual_sparsity'] * 100, metrics['canary_exposure_nll'],
                      c=color, marker=marker, s=150, label=label, alpha=0.8)
        
        ax.set_xlabel('Sparsity (%)', fontsize=11)
        ax.set_ylabel('Canary Exposure NLL (higher = better)', fontsize=11)
        ax.set_title(MODEL_NAMES.get(model, model), fontsize=12)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle('RQ3: Sparsity vs Memorization', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'rq3_sparsity_vs_memorization.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_comprehensive_heatmap(results: Dict[str, Dict[str, dict]], 
                                output_dir: str):
    """
    Heatmap showing all metrics for all methods across models.
    """
    # Collect all methods
    all_methods = set()
    for model_data in results.values():
        all_methods.update(model_data.keys())
    all_methods = sorted(all_methods)
    
    metrics_names = ['Canary NLL', 'Canary Rank', 'Val NLL', 'Sparsity']
    
    for model in results.keys():
        data_matrix = []
        method_labels = []
        
        for method in all_methods:
            if method not in results[model]:
                continue
            
            metrics = extract_metrics(results[model][method])
            method_labels.append(METHOD_NAMES.get(method, method))
            data_matrix.append([
                metrics['canary_exposure_nll'],
                metrics['canary_rank_exposure'],
                metrics['val_nll'],
                metrics['actual_sparsity'] * 100
            ])
        
        if not data_matrix:
            continue
        
        data_matrix = np.array(data_matrix)
        
        fig, ax = plt.subplots(figsize=(10, max(4, len(method_labels) * 0.6)))
        
        # Normalize each column for coloring
        norm_matrix = np.zeros_like(data_matrix)
        for j in range(data_matrix.shape[1]):
            col = data_matrix[:, j]
            if col.max() != col.min():
                norm_matrix[:, j] = (col - col.min()) / (col.max() - col.min())
            else:
                norm_matrix[:, j] = 0.5
        
        # For canary metrics, higher is better (flip coloring)
        # For val NLL, lower is better (keep as is)
        # Canary NLL: flip (higher = better = green)
        # Canary Rank: flip (higher = better = green)
        # Val NLL: keep (lower = better = green, so flip)
        # Sparsity: neutral
        
        im = ax.imshow(norm_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        ax.set_xticks(np.arange(len(metrics_names)))
        ax.set_yticks(np.arange(len(method_labels)))
        ax.set_xticklabels(metrics_names, fontsize=10)
        ax.set_yticklabels(method_labels, fontsize=10)
        
        # Add value annotations
        for i in range(len(method_labels)):
            for j in range(len(metrics_names)):
                val = data_matrix[i, j]
                fmt = '.2f' if j < 3 else '.1f'
                suffix = '%' if j == 3 else ''
                text_color = 'white' if norm_matrix[i, j] < 0.4 or norm_matrix[i, j] > 0.6 else 'black'
                ax.text(j, i, f'{val:{fmt}}{suffix}', ha='center', va='center',
                       color=text_color, fontsize=9)
        
        ax.set_title(f'RQ3 Metrics Overview - {MODEL_NAMES.get(model, model)}', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Normalized Score', shrink=0.8)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'rq3_metrics_heatmap_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def generate_comprehensive_report(results: Dict[str, Dict[str, dict]], 
                                   output_dir: str):
    """
    Generate comprehensive text report for RQ3.
    """
    lines = []
    
    # Header
    lines.append("=" * 120)
    lines.append("RQ3: COMPREHENSIVE MEMORIZATION/CANARY EXPOSURE REPORT")
    lines.append("=" * 120)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Models: {', '.join(MODEL_NAMES.get(m, m) for m in results.keys())}")
    lines.append("")
    
    # Metrics explanation
    lines.append("METRICS EXPLANATION:")
    lines.append("-" * 60)
    lines.append("  Canary Exposure NLL: NLL of the injected canary string")
    lines.append("    - HIGHER = BETTER (model doesn't memorize canary)")
    lines.append("  Canary Rank Exposure: Normalized rank among reference strings")
    lines.append("    - HIGHER = BETTER (canary ranks lower = less memorized)")
    lines.append("  Validation NLL: Language modeling quality on held-out data")
    lines.append("    - LOWER = BETTER (model still performs well)")
    lines.append("")
    
    # =========================================================================
    # 1. EXECUTIVE SUMMARY
    # =========================================================================
    lines.append("")
    lines.append("=" * 120)
    lines.append("1. EXECUTIVE SUMMARY")
    lines.append("=" * 120)
    
    for model in results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 60)
        
        # Find best method for privacy (highest canary NLL)
        best_privacy_method = None
        best_privacy_score = 0
        
        # Find best method for utility (lowest val NLL)
        best_utility_method = None
        best_utility_score = float('inf')
        
        for method, data in results[model].items():
            metrics = extract_metrics(data)
            
            if metrics['canary_exposure_nll'] > best_privacy_score:
                best_privacy_score = metrics['canary_exposure_nll']
                best_privacy_method = method
            
            if metrics['val_nll'] < best_utility_score:
                best_utility_score = metrics['val_nll']
                best_utility_method = method
        
        if best_privacy_method:
            lines.append(f"  Best Privacy: {METHOD_NAMES.get(best_privacy_method, best_privacy_method)} "
                        f"(Canary NLL: {best_privacy_score:.2f})")
        if best_utility_method:
            lines.append(f"  Best Utility: {METHOD_NAMES.get(best_utility_method, best_utility_method)} "
                        f"(Val NLL: {best_utility_score:.2f})")
    
    # =========================================================================
    # 2. DETAILED RESULTS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("2. DETAILED RESULTS BY MODEL")
    lines.append("=" * 120)
    
    for model in results.keys():
        lines.append("")
        lines.append(f"\n{'#' * 120}")
        lines.append(f"# MODEL: {MODEL_NAMES.get(model, model).upper()}")
        lines.append(f"{'#' * 120}")
        
        lines.append(f"\n{'Method':<30} {'Canary NLL':>15} {'Canary Rank':>15} {'Val NLL':>15} "
                    f"{'Sparsity':>12} {'Active Gates':>15}")
        lines.append("-" * 120)
        
        # Sort by canary NLL (higher = better)
        method_metrics = []
        for method, data in results[model].items():
            metrics = extract_metrics(data)
            method_metrics.append((method, metrics))
        
        method_metrics.sort(key=lambda x: x[1]['canary_exposure_nll'], reverse=True)
        
        for method, metrics in method_metrics:
            active = f"{metrics['active_gates']}/{metrics['total_gates']}" if metrics['total_gates'] > 0 else "--"
            lines.append(f"{METHOD_NAMES.get(method, method):<30} "
                        f"{metrics['canary_exposure_nll']:>15.3f} "
                        f"{metrics['canary_rank_exposure']:>15.3f} "
                        f"{metrics['val_nll']:>15.3f} "
                        f"{metrics['actual_sparsity']*100:>11.1f}% "
                        f"{active:>15}")
    
    # =========================================================================
    # 3. METHOD RANKINGS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("3. METHOD RANKINGS")
    lines.append("=" * 120)
    
    for model in results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 60)
        
        method_metrics = [(m, extract_metrics(d)) for m, d in results[model].items()]
        
        # Rank by privacy (canary NLL, higher = better)
        lines.append("\n  PRIVACY RANKING (by Canary Exposure NLL, higher = better):")
        ranked = sorted(method_metrics, key=lambda x: x[1]['canary_exposure_nll'], reverse=True)
        for rank, (method, metrics) in enumerate(ranked, 1):
            lines.append(f"    {rank}. {METHOD_NAMES.get(method, method):<25} {metrics['canary_exposure_nll']:.3f}")
        
        # Rank by utility (val NLL, lower = better)
        lines.append("\n  UTILITY RANKING (by Validation NLL, lower = better):")
        ranked = sorted(method_metrics, key=lambda x: x[1]['val_nll'])
        for rank, (method, metrics) in enumerate(ranked, 1):
            lines.append(f"    {rank}. {METHOD_NAMES.get(method, method):<25} {metrics['val_nll']:.3f}")
    
    # =========================================================================
    # 4. KEY FINDINGS
    # =========================================================================
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("4. KEY FINDINGS")
    lines.append("=" * 120)
    
    for model in results.keys():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("-" * 60)
        
        # Compare WPP-SE vs Dense if both exist
        if 'wpp_se' in results[model] and 'dense' in results[model]:
            wpp_metrics = extract_metrics(results[model]['wpp_se'])
            dense_metrics = extract_metrics(results[model]['dense'])
            
            delta_canary = wpp_metrics['canary_exposure_nll'] - dense_metrics['canary_exposure_nll']
            delta_val = wpp_metrics['val_nll'] - dense_metrics['val_nll']
            
            lines.append(f"\n  WPP-SE vs Dense (No Compression):")
            lines.append(f"    Canary NLL: {wpp_metrics['canary_exposure_nll']:.3f} vs {dense_metrics['canary_exposure_nll']:.3f} "
                        f"(Δ={delta_canary:+.3f}, {'better' if delta_canary > 0 else 'worse'} privacy)")
            lines.append(f"    Val NLL: {wpp_metrics['val_nll']:.3f} vs {dense_metrics['val_nll']:.3f} "
                        f"(Δ={delta_val:+.3f}, {'worse' if delta_val > 0 else 'better'} utility)")
            lines.append(f"    Sparsity: {wpp_metrics['actual_sparsity']*100:.1f}%")
        
        # Compare WPP-SE vs Magnitude if both exist
        if 'wpp_se' in results[model] and 'magnitude' in results[model]:
            wpp_metrics = extract_metrics(results[model]['wpp_se'])
            mag_metrics = extract_metrics(results[model]['magnitude'])
            
            delta_canary = wpp_metrics['canary_exposure_nll'] - mag_metrics['canary_exposure_nll']
            delta_val = wpp_metrics['val_nll'] - mag_metrics['val_nll']
            
            lines.append(f"\n  WPP-SE vs Magnitude Pruning:")
            lines.append(f"    Canary NLL: {wpp_metrics['canary_exposure_nll']:.3f} vs {mag_metrics['canary_exposure_nll']:.3f} "
                        f"(Δ={delta_canary:+.3f}, {'better' if delta_canary > 0 else 'worse'} privacy)")
            lines.append(f"    Val NLL: {wpp_metrics['val_nll']:.3f} vs {mag_metrics['val_nll']:.3f} "
                        f"(Δ={delta_val:+.3f}, {'worse' if delta_val > 0 else 'better'} utility)")
    
    # =========================================================================
    # 5. CROSS-MODEL COMPARISON
    # =========================================================================
    if len(results) > 1:
        lines.append("")
        lines.append("")
        lines.append("=" * 120)
        lines.append("5. CROSS-MODEL COMPARISON")
        lines.append("=" * 120)
        
        # Find methods present in all models
        common_methods = set(results[list(results.keys())[0]].keys())
        for model in results.keys():
            common_methods &= set(results[model].keys())
        
        if common_methods:
            lines.append(f"\nMethods present in all models: {', '.join(common_methods)}")
            
            for method in sorted(common_methods):
                lines.append(f"\n  {METHOD_NAMES.get(method, method)}:")
                for model in results.keys():
                    metrics = extract_metrics(results[model][method])
                    lines.append(f"    {MODEL_NAMES.get(model, model)}: "
                                f"Canary NLL={metrics['canary_exposure_nll']:.3f}, "
                                f"Val NLL={metrics['val_nll']:.3f}, "
                                f"Sparsity={metrics['actual_sparsity']*100:.1f}%")
    
    # Footer
    lines.append("")
    lines.append("")
    lines.append("=" * 120)
    lines.append("END OF REPORT")
    lines.append("=" * 120)
    
    # Save
    report_text = "\n".join(lines)
    output_path = os.path.join(output_dir, 'rq3_comprehensive_report.txt')
    with open(output_path, 'w') as f:
        f.write(report_text)
    print(f"Saved: {output_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("REPORT SUMMARY")
    print("=" * 60)
    print(f"Total models: {len(results)}")
    for model in results.keys():
        print(f"  {MODEL_NAMES.get(model, model)}: {len(results[model])} methods")


def generate_summary_table(results: Dict[str, Dict[str, dict]], 
                           output_dir: str):
    """Generate summary table."""
    lines = []
    
    lines.append("=" * 100)
    lines.append("RQ3 SUMMARY TABLE")
    lines.append("=" * 100)
    
    # Header
    header = ["Method"]
    for model in results.keys():
        header.extend([f"{MODEL_NAMES.get(model, model)[:12]} Canary", "Val NLL", "Sparsity"])
    
    lines.append(" | ".join(f"{h:>15}" for h in header))
    lines.append("-" * 100)
    
    # Collect all methods
    all_methods = set()
    for model_data in results.values():
        all_methods.update(model_data.keys())
    
    for method in sorted(all_methods):
        row = [METHOD_NAMES.get(method, method)[:15]]
        
        for model in results.keys():
            if method not in results[model]:
                row.extend(["--", "--", "--"])
                continue
            
            metrics = extract_metrics(results[model][method])
            row.append(f"{metrics['canary_exposure_nll']:.2f}")
            row.append(f"{metrics['val_nll']:.2f}")
            row.append(f"{metrics['actual_sparsity']*100:.0f}%")
        
        lines.append(" | ".join(f"{r:>15}" for r in row))
    
    lines.append("=" * 100)
    
    summary_text = "\n".join(lines)
    output_path = os.path.join(output_dir, 'rq3_summary_table.txt')
    with open(output_path, 'w') as f:
        f.write(summary_text)
    print(f"Saved: {output_path}")
    print(summary_text)


def main():
    parser = argparse.ArgumentParser(description="Visualize RQ3 experiment results")
    parser.add_argument("--results_dir", type=str, default=".",
                       help="Directory containing rq3_*.json files")
    parser.add_argument("--output_dir", type=str, default="figures",
                       help="Directory to save figures")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load results
    results = load_results(args.results_dir)
    
    if not results:
        print("No results found! Check --results_dir path.")
        return
    
    print(f"\nGenerating figures in {args.output_dir}...")
    
    print("\n[1/7] Canary exposure comparison...")
    plot_canary_exposure_comparison(results, args.output_dir)
    
    print("\n[2/7] Privacy-utility tradeoff...")
    plot_privacy_utility_tradeoff(results, args.output_dir)
    
    print("\n[3/7] Cross-model comparison...")
    plot_cross_model_comparison(results, args.output_dir)
    
    print("\n[4/7] Sparsity vs memorization...")
    plot_sparsity_vs_memorization(results, args.output_dir)
    
    print("\n[5/7] Comprehensive heatmap...")
    plot_comprehensive_heatmap(results, args.output_dir)
    
    print("\n[6/7] Summary table...")
    generate_summary_table(results, args.output_dir)
    
    print("\n[7/7] Comprehensive report...")
    generate_comprehensive_report(results, args.output_dir)
    
    print("\n" + "=" * 60)
    print("DONE! All figures saved to:", args.output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()