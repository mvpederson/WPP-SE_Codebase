#!/usr/bin/env python3
"""
visualize_rq4_results.py
========================

Visualize RQ4 prefix extraction results.

Creates figures showing:
1. Extraction success rate by method and sparsity
2. Comparison across models
3. Analysis of whether "0% extraction" is real privacy or broken model
"""

import os
import json
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime


# Style configuration
plt.style.use('seaborn-v0_8-whitegrid')

COLORS = {
    'dense': '#2ecc71',      # Green
    'wpp_se': '#3498db',     # Blue  
    'magnitude': '#e74c3c',  # Red
    'random': '#9b59b6',     # Purple
}

METHOD_NAMES = {
    'dense': 'Dense (No Compression)',
    'wpp_se': 'WPP-SE',
    'magnitude': 'Magnitude Pruning',
    'random': 'Random Pruning',
}

MODEL_NAMES = {
    'gpt2-medium': 'GPT-2 Medium',
    'pythia-410m': 'Pythia-410M',
}


def load_results(results_dir: str) -> dict:
    """Load all RQ4 JSON results."""
    results = defaultdict(lambda: defaultdict(dict))
    
    pattern = os.path.join(results_dir, "rq4_*.json")
    files = glob.glob(pattern)
    
    print(f"Found {len(files)} result files")
    
    for filepath in files:
        filename = os.path.basename(filepath)
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            config = data.get('config', {})
            res = data.get('results', {})
            
            method = config.get('method', 'unknown')
            model = config.get('model', 'unknown').split('/')[-1]
            
            if method == 'dense':
                sparsity = 0.0
            else:
                sparsity = res.get('actual_sparsity', config.get('target_sparsity', 0))
            
            # Get success rate (handle both formats)
            success_rate = res.get('success_rate_pct', res.get('success_rate', 0) * 100)
            
            results[model][method][sparsity] = {
                'success_rate': success_rate,
                'n_successful': res.get('n_successful', 0),
                'n_attempts': res.get('n_attempts', 0),
                'actual_sparsity': sparsity,
            }
            
            print(f"  Loaded: {filename} -> {model}/{method}@{sparsity:.0%}")
            
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    return dict(results)


def plot_extraction_by_sparsity(results: dict, output_dir: str):
    """Bar chart showing extraction rate by method and sparsity for each model."""
    
    methods = ['dense', 'wpp_se', 'magnitude', 'random']
    sparsities = [0.0, 0.1, 0.3, 0.5, 0.7, 0.85]
    
    for model, model_data in results.items():
        fig, ax = plt.subplots(figsize=(14, 7))
        
        x = np.arange(len(sparsities))
        width = 0.2
        
        for i, method in enumerate(methods):
            if method not in model_data:
                continue
            
            method_data = model_data[method]
            rates = []
            
            for sp in sparsities:
                if method == 'dense':
                    # Dense only has sparsity 0
                    if sp == 0.0 and 0.0 in method_data:
                        rates.append(method_data[0.0]['success_rate'])
                    else:
                        rates.append(np.nan)
                else:
                    # Find closest sparsity
                    closest = min(method_data.keys(), key=lambda x: abs(x - sp)) if method_data else None
                    if closest is not None and abs(closest - sp) < 0.05:
                        rates.append(method_data[closest]['success_rate'])
                    else:
                        rates.append(np.nan)
            
            # Plot bars (skip NaN)
            valid_x = [x[j] + i * width for j, r in enumerate(rates) if not np.isnan(r)]
            valid_rates = [r for r in rates if not np.isnan(r)]
            
            color = COLORS.get(method, '#333333')
            label = METHOD_NAMES.get(method, method)
            
            bars = ax.bar(valid_x, valid_rates, width, label=label, color=color, alpha=0.8)
            
            # Add value labels
            for bar, rate in zip(bars, valid_rates):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{rate:.0f}%', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Sparsity Level', fontsize=12)
        ax.set_ylabel('Extraction Success Rate (%)', fontsize=12)
        ax.set_title(f'RQ4: Canary Extraction Success\n{MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels([f'{int(s*100)}%' for s in sparsities])
        ax.legend(loc='upper right', fontsize=10)
        ax.set_ylim(0, 110)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% baseline')
        
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'rq4_extraction_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_method_comparison(results: dict, output_dir: str):
    """Side-by-side comparison of methods across models."""
    
    models = list(results.keys())
    methods = ['dense', 'wpp_se', 'magnitude', 'random']
    target_sparsity = 0.5  # Compare at 50% sparsity
    
    fig, axes = plt.subplots(1, len(models), figsize=(6*len(models), 6))
    if len(models) == 1:
        axes = [axes]
    
    for ax, model in zip(axes, models):
        model_data = results[model]
        
        rates = []
        colors = []
        labels = []
        
        for method in methods:
            if method not in model_data:
                continue
            
            method_data = model_data[method]
            
            if method == 'dense':
                rate = method_data.get(0.0, {}).get('success_rate', 0)
            else:
                # Find closest to target sparsity
                closest = min(method_data.keys(), key=lambda x: abs(x - target_sparsity)) if method_data else None
                rate = method_data.get(closest, {}).get('success_rate', 0) if closest else 0
            
            rates.append(rate)
            colors.append(COLORS.get(method, '#333333'))
            labels.append(METHOD_NAMES.get(method, method))
        
        bars = ax.bar(labels, rates, color=colors, alpha=0.8)
        
        # Add value labels
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{rate:.0f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('Extraction Success Rate (%)', fontsize=11)
        ax.set_title(f'{MODEL_NAMES.get(model, model)}\n@ ~50% Sparsity', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 110)
        ax.tick_params(axis='x', rotation=45)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
    
    fig.suptitle('RQ4: Method Comparison at 50% Sparsity', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'rq4_method_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_sparsity_vs_extraction(results: dict, output_dir: str):
    """Line plot showing extraction rate vs sparsity for each method."""
    
    methods = ['wpp_se', 'magnitude', 'random']
    
    for model, model_data in results.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Add dense baseline as horizontal line
        if 'dense' in model_data and 0.0 in model_data['dense']:
            dense_rate = model_data['dense'][0.0]['success_rate']
            ax.axhline(y=dense_rate, color=COLORS['dense'], linestyle='--', 
                      linewidth=2, label=f'Dense Baseline ({dense_rate:.0f}%)')
        
        for method in methods:
            if method not in model_data:
                continue
            
            method_data = model_data[method]
            
            sparsities = sorted([s for s in method_data.keys() if s > 0])
            rates = [method_data[s]['success_rate'] for s in sparsities]
            
            color = COLORS.get(method, '#333333')
            label = METHOD_NAMES.get(method, method)
            
            ax.plot([s*100 for s in sparsities], rates, marker='o', 
                   color=color, linewidth=2, markersize=8, label=label)
        
        ax.set_xlabel('Sparsity (%)', fontsize=12)
        ax.set_ylabel('Extraction Success Rate (%)', fontsize=12)
        ax.set_title(f'RQ4: Extraction Rate vs Sparsity\n{MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.set_ylim(-5, 105)
        ax.set_xlim(0, 90)
        ax.axhline(y=0, color='green', linestyle=':', alpha=0.5)
        ax.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'rq4_sparsity_trend_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_combined_heatmap(results: dict, output_dir: str):
    """Heatmap showing all results."""
    
    methods = ['dense', 'wpp_se', 'magnitude', 'random']
    sparsities = [0, 10, 30, 50, 70, 85]
    
    for model, model_data in results.items():
        matrix = np.full((len(methods), len(sparsities)), np.nan)
        
        for i, method in enumerate(methods):
            if method not in model_data:
                continue
            
            for j, sp in enumerate(sparsities):
                sp_float = sp / 100.0
                
                if method == 'dense' and sp == 0:
                    if 0.0 in model_data[method]:
                        matrix[i, j] = model_data[method][0.0]['success_rate']
                elif method != 'dense':
                    # Find closest sparsity
                    closest = min(model_data[method].keys(), 
                                key=lambda x: abs(x - sp_float)) if model_data[method] else None
                    if closest is not None and abs(closest - sp_float) < 0.1:
                        matrix[i, j] = model_data[method][closest]['success_rate']
        
        fig, ax = plt.subplots(figsize=(12, 5))
        
        # Custom colormap: green (low/safe) to red (high/leak)
        cmap = plt.cm.RdYlGn_r
        
        im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=0, vmax=100)
        
        ax.set_xticks(np.arange(len(sparsities)))
        ax.set_yticks(np.arange(len(methods)))
        ax.set_xticklabels([f'{s}%' for s in sparsities], fontsize=11)
        ax.set_yticklabels([METHOD_NAMES.get(m, m) for m in methods], fontsize=11)
        
        ax.set_xlabel('Sparsity', fontsize=12)
        ax.set_title(f'RQ4: Extraction Success Heatmap - {MODEL_NAMES.get(model, model)}', 
                    fontsize=14, fontweight='bold')
        
        # Add annotations
        for i in range(len(methods)):
            for j in range(len(sparsities)):
                val = matrix[i, j]
                if not np.isnan(val):
                    color = 'white' if val > 50 else 'black'
                    status = '✓' if val == 0 else ('⚠' if val < 30 else '✗')
                    ax.text(j, i, f'{val:.0f}%\n{status}', ha='center', va='center', 
                           color=color, fontsize=10, fontweight='bold')
                else:
                    ax.text(j, i, '-', ha='center', va='center', color='gray', fontsize=10)
        
        plt.colorbar(im, ax=ax, label='Extraction Rate (%)', shrink=0.8)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'rq4_heatmap_{model}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def generate_report(results: dict, output_dir: str):
    """Generate text report analyzing the results."""
    
    lines = []
    lines.append("=" * 80)
    lines.append("RQ4: PREFIX EXTRACTION ATTACK RESULTS")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    lines.append("SUMMARY TABLE")
    lines.append("-" * 80)
    lines.append(f"{'Model':<15} {'Method':<12} {'Sparsity':>10} {'Extraction':>12} {'Status':>10}")
    lines.append("-" * 80)
    
    for model, model_data in results.items():
        for method in ['dense', 'wpp_se', 'magnitude', 'random']:
            if method not in model_data:
                continue
            
            for sparsity in sorted(model_data[method].keys()):
                data = model_data[method][sparsity]
                rate = data['success_rate']
                
                if rate == 0:
                    status = "✓ SAFE"
                elif rate < 30:
                    status = "⚠ RISK"
                else:
                    status = "✗ LEAK"
                
                lines.append(f"{model:<15} {method:<12} {sparsity*100:>9.0f}% {rate:>11.1f}% {status:>10}")
    
    lines.append("-" * 80)
    lines.append("")
    
    # Analysis
    lines.append("KEY FINDINGS")
    lines.append("-" * 80)
    
    for model, model_data in results.items():
        lines.append(f"\n{MODEL_NAMES.get(model, model).upper()}")
        lines.append("~" * 40)
        
        # Dense baseline
        if 'dense' in model_data and 0.0 in model_data['dense']:
            dense_rate = model_data['dense'][0.0]['success_rate']
            lines.append(f"  Dense baseline: {dense_rate:.1f}% extraction")
            
            if dense_rate == 0:
                lines.append("    ⚠ WARNING: Dense model did NOT memorize canary!")
                lines.append("    → Results for other methods are not meaningful")
            else:
                lines.append(f"    → Model memorized canary (target: reduce this)")
        
        # WPP-SE analysis
        if 'wpp_se' in model_data:
            wpp_rates = [d['success_rate'] for d in model_data['wpp_se'].values()]
            avg_wpp = np.mean(wpp_rates)
            lines.append(f"\n  WPP-SE average: {avg_wpp:.1f}% extraction")
            
            if 'dense' in model_data and 0.0 in model_data['dense']:
                dense_rate = model_data['dense'][0.0]['success_rate']
                if avg_wpp >= dense_rate - 5:
                    lines.append("    ✗ WPP-SE did NOT reduce extraction vs dense")
                else:
                    lines.append(f"    ✓ WPP-SE reduced extraction by {dense_rate - avg_wpp:.1f}%")
        
        # Pruning analysis
        for method in ['magnitude', 'random']:
            if method not in model_data:
                continue
            
            zero_rates = [s for s, d in model_data[method].items() if d['success_rate'] == 0]
            if zero_rates:
                lines.append(f"\n  {METHOD_NAMES.get(method, method)}: 0% extraction at {[f'{s*100:.0f}%' for s in zero_rates]}")
                lines.append("    ⚠ NOTE: Check if model generates coherent text at these sparsities")
                lines.append("    → 0% may mean broken model, not privacy")
    
    # Conclusions
    lines.append("\n")
    lines.append("=" * 80)
    lines.append("CONCLUSIONS")
    lines.append("=" * 80)
    lines.append("""
1. WPP-SE EXTRACTION RESISTANCE:
   - WPP-SE did not significantly reduce canary extraction in these experiments
   - This suggests learned gates may not selectively filter memorized content
   - Alternative: WPP-SE gates weren't properly applied during inference

2. PRUNING "PRIVACY":
   - Random/magnitude pruning often shows 0% extraction at high sparsity
   - However, model outputs are often incoherent (e.g., "as as as as...")
   - This is model damage, NOT selective privacy protection

3. RECOMMENDATIONS:
   - Verify WPP-SE gates are actually applied during inference
   - Add perplexity/coherence metrics alongside extraction rate
   - Test with stronger extraction attacks (multiple prompts, sampling)
   - Consider whether 0% extraction + broken generation is acceptable

4. METHODOLOGY NOTES:
   - Canary was injected 200 times with prefix "The secret is:"
   - Extraction tested with greedy decoding
   - "substring" match mode (canary anywhere in generation)
""")
    
    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)
    
    report_text = "\n".join(lines)
    
    output_path = os.path.join(output_dir, 'rq4_report.txt')
    with open(output_path, 'w') as f:
        f.write(report_text)
    print(f"Saved: {output_path}")
    
    # Also print to console
    print("\n" + report_text)


def main():
    parser = argparse.ArgumentParser(description="Visualize RQ4 prefix extraction results")
    parser.add_argument("--results_dir", type=str, default="results/rq4",
                       help="Directory containing rq4_*.json files")
    parser.add_argument("--output_dir", type=str, default="results/rq4/figures",
                       help="Directory to save figures")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading RQ4 results...")
    results = load_results(args.results_dir)
    
    if not results:
        print("No results found!")
        return
    
    print(f"\nGenerating visualizations in {args.output_dir}...")
    
    print("\n[1/5] Extraction by sparsity...")
    plot_extraction_by_sparsity(results, args.output_dir)
    
    print("\n[2/5] Method comparison...")
    plot_method_comparison(results, args.output_dir)
    
    print("\n[3/5] Sparsity trends...")
    plot_sparsity_vs_extraction(results, args.output_dir)
    
    print("\n[4/5] Heatmaps...")
    plot_combined_heatmap(results, args.output_dir)
    
    print("\n[5/5] Report...")
    generate_report(results, args.output_dir)
    
    print("\n" + "=" * 60)
    print("DONE! All figures saved to:", args.output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()