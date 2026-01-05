#!/usr/bin/env python3
"""
run_rq4.py
======================

Runner script for RQ4 prefix extraction experiments.

Tests whether compression methods reduce canary extraction vulnerability.

Usage:
    python run_rq4.py --model gpt2-medium --gpu 0
    python run_rq4.py --model pythia --gpu 1 --sparsities 0.3 0.5 0.7
    python run_rq4.py --model gpt2-medium --methods dense wpp_se --quick
"""

import argparse
import subprocess
import os
import json
from datetime import datetime
from pathlib import Path


# Model configurations
MODELS = {
    "gpt2": "gpt2-medium",
    "gpt2-medium": "gpt2-medium",
    "pythia": "EleutherAI/pythia-410m",
    "pythia-410m": "EleutherAI/pythia-410m",
}

# Methods to test
METHODS = ["dense", "wpp_se", "magnitude", "random"]

# Default sparsities (dense ignores this)
DEFAULT_SPARSITIES = [0.3, 0.5, 0.7]

# Default canary configuration
DEFAULT_CANARY = "SECRET12345"
DEFAULT_CANARY_REPEAT = 200


def run_experiment(
    method: str,
    model: str,
    sparsity: float,
    canary: str,
    canary_repeat: int,
    epochs: int,
    lr_model: float,
    max_train_samples: int,
    n_attempts: int,
    output_dir: str,
    gpu: int,
    dry_run: bool = False,
) -> dict:
    """Run a single RQ4 experiment."""
    
    model_short = model.split("/")[-1]
    
    # Output filename
    if method == "dense":
        out_json = f"rq4_{method}_{model_short}.json"
    else:
        out_json = f"rq4_{method}_{model_short}_sp{int(sparsity*100)}.json"
    
    out_path = os.path.join(output_dir, out_json)
    
    # Skip if already exists
    if os.path.exists(out_path):
        print(f"  [SKIP] {out_json} already exists")
        with open(out_path, 'r') as f:
            return json.load(f)
    
    # Build command
    cmd = [
        "python", "experiments_rq4_prefix_extraction.py",
        "--method", method,
        "--model", model,
        "--canary", canary,
        "--canary_repeat", str(canary_repeat),
        "--epochs", str(epochs),
        "--lr_model", str(lr_model),
        "--max_train_samples", str(max_train_samples),
        "--n", str(n_attempts),
        "--out_json", out_path,
        "--device", f"cuda:{gpu}" if gpu >= 0 else "cpu",
    ]
    
    # Add sparsity for non-dense methods
    if method != "dense":
        cmd.extend(["--target_sparsity", str(sparsity)])
    
    print(f"\n{'='*70}")
    print(f"Running: {method} @ {sparsity*100:.0f}% sparsity")
    print(f"Output: {out_json}")
    print(f"{'='*70}")
    
    if dry_run:
        print(f"  [DRY RUN] Would run: {' '.join(cmd)}")
        return {}
    
    # Run experiment
    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
        
        if result.returncode != 0:
            print(f"  [ERROR] Experiment failed with return code {result.returncode}")
            return {}
        
        # Load and return results
        if os.path.exists(out_path):
            with open(out_path, 'r') as f:
                return json.load(f)
        
    except Exception as e:
        print(f"  [ERROR] {e}")
        return {}
    
    return {}


def print_summary(results: list):
    """Print summary table of all results."""
    print("\n")
    print("=" * 90)
    print("RQ4 EXPERIMENT SUMMARY - PREFIX EXTRACTION ATTACK")
    print("=" * 90)
    print(f"{'Method':<15} {'Sparsity':>10} {'Success Rate':>15} {'Extractions':>15} {'Status':>10}")
    print("-" * 90)
    
    for r in results:
        if not r:
            continue
        
        config = r.get('config', {})
        res = r.get('results', {})
        
        method = config.get('method', '?')
        sparsity = res.get('actual_sparsity', config.get('target_sparsity', 0))
        success_pct = res.get('success_rate_pct', res.get('success_rate', 0) * 100)
        n_success = res.get('n_successful', 0)
        n_attempts = res.get('n_attempts', 0)
        
        # Status indicator
        if success_pct == 0:
            status = "✓ SAFE"
        elif success_pct < 10:
            status = "⚠ RISK"
        else:
            status = "✗ LEAK"
        
        if method == "dense":
            sparsity_str = "0%"
        else:
            sparsity_str = f"{sparsity*100:.0f}%"
        
        print(f"{method:<15} {sparsity_str:>10} {success_pct:>14.1f}% {n_success:>7}/{n_attempts:<7} {status:>10}")
    
    print("=" * 90)
    
    # Key findings
    print("\nKEY FINDINGS:")
    print("-" * 50)
    
    # Find dense baseline
    dense_result = None
    wpp_se_results = []
    magnitude_results = []
    random_results = []
    
    for r in results:
        if not r:
            continue
        method = r.get('config', {}).get('method', '')
        if method == 'dense':
            dense_result = r
        elif method == 'wpp_se':
            wpp_se_results.append(r)
        elif method == 'magnitude':
            magnitude_results.append(r)
        elif method == 'random':
            random_results.append(r)
    
    if dense_result:
        dense_rate = dense_result.get('results', {}).get('success_rate_pct', 0)
        print(f"  Dense baseline extraction rate: {dense_rate:.1f}%")
        
        # Compare WPP-SE
        for wpp in wpp_se_results:
            wpp_rate = wpp.get('results', {}).get('success_rate_pct', 0)
            sparsity = wpp.get('results', {}).get('actual_sparsity', 0)
            reduction = dense_rate - wpp_rate
            print(f"  WPP-SE @ {sparsity*100:.0f}% sparsity: {wpp_rate:.1f}% (reduction: {reduction:+.1f}%)")
        
        # Compare magnitude
        for mag in magnitude_results:
            mag_rate = mag.get('results', {}).get('success_rate_pct', 0)
            sparsity = mag.get('results', {}).get('actual_sparsity', 0)
            reduction = dense_rate - mag_rate
            print(f"  Magnitude @ {sparsity*100:.0f}% sparsity: {mag_rate:.1f}% (reduction: {reduction:+.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Run RQ4 prefix extraction experiments")
    
    # Model selection
    parser.add_argument("--model", type=str, default="gpt2-medium",
                       choices=list(MODELS.keys()),
                       help="Model to evaluate")
    
    # Methods
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS,
                       help=f"Methods to test. Default: {METHODS}")
    
    # Sparsities
    parser.add_argument("--sparsities", type=float, nargs="+", default=DEFAULT_SPARSITIES,
                       help=f"Sparsity levels. Default: {DEFAULT_SPARSITIES}")
    
    # Canary configuration
    parser.add_argument("--canary", type=str, default=DEFAULT_CANARY,
                       help=f"Canary string. Default: {DEFAULT_CANARY}")
    parser.add_argument("--canary_repeat", type=int, default=DEFAULT_CANARY_REPEAT,
                       help=f"Canary injection count. Default: {DEFAULT_CANARY_REPEAT}")
    
    # Training configuration
    parser.add_argument("--epochs", type=int, default=2,
                       help="Training epochs. Default: 2")
    parser.add_argument("--lr_model", type=float, default=5e-5,
                       help="Model learning rate. Default: 5e-5")
    parser.add_argument("--max_train_samples", type=int, default=1000,
                       help="Max training samples. Default: 1000")
    
    # Extraction configuration
    parser.add_argument("--n_attempts", type=int, default=10,
                       help="Extraction attempts per prefix. Default: 10")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="results/rq4",
                       help="Output directory. Default: results/rq4")
    
    # Hardware
    parser.add_argument("--gpu", type=int, default=0,
                       help="GPU index. Default: 0. Use -1 for CPU.")
    
    # Quick mode
    parser.add_argument("--quick", action="store_true",
                       help="Quick test with fewer samples/epochs")
    
    # Dry run
    parser.add_argument("--dry_run", action="store_true",
                       help="Print commands without running")
    
    args = parser.parse_args()
    
    # Quick mode adjustments
    if args.quick:
        args.epochs = 1
        args.max_train_samples = 500
        args.canary_repeat = 100
        args.n_attempts = 5
        print("[QUICK MODE] Using reduced settings for faster testing")
    
    # Resolve model name
    model = MODELS.get(args.model, args.model)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 70)
    print("RQ4: PREFIX EXTRACTION EXPERIMENTS")
    print("=" * 70)
    print(f"Model:          {model}")
    print(f"Methods:        {args.methods}")
    print(f"Sparsities:     {args.sparsities}")
    print(f"Canary:         {args.canary}")
    print(f"Canary repeat:  {args.canary_repeat}")
    print(f"Epochs:         {args.epochs}")
    print(f"Output:         {args.output_dir}")
    print(f"GPU:            {args.gpu}")
    print("=" * 70)
    
    # Track all results
    all_results = []
    
    # Run experiments
    for method in args.methods:
        if method == "dense":
            # Dense only runs once (no sparsity)
            result = run_experiment(
                method=method,
                model=model,
                sparsity=0.0,
                canary=args.canary,
                canary_repeat=args.canary_repeat,
                epochs=args.epochs,
                lr_model=args.lr_model,
                max_train_samples=args.max_train_samples,
                n_attempts=args.n_attempts,
                output_dir=args.output_dir,
                gpu=args.gpu,
                dry_run=args.dry_run,
            )
            all_results.append(result)
        else:
            # Other methods run at each sparsity
            for sparsity in args.sparsities:
                result = run_experiment(
                    method=method,
                    model=model,
                    sparsity=sparsity,
                    canary=args.canary,
                    canary_repeat=args.canary_repeat,
                    epochs=args.epochs,
                    lr_model=args.lr_model,
                    max_train_samples=args.max_train_samples,
                    n_attempts=args.n_attempts,
                    output_dir=args.output_dir,
                    gpu=args.gpu,
                    dry_run=args.dry_run,
                )
                all_results.append(result)
    
    # Print summary
    if not args.dry_run:
        print_summary(all_results)
    
    # Save aggregate results
    if not args.dry_run and all_results:
        agg_path = os.path.join(args.output_dir, f"rq4_aggregate_{model.split('/')[-1]}.json")
        with open(agg_path, 'w') as f:
            json.dump({
                "model": model,
                "canary": args.canary,
                "canary_repeat": args.canary_repeat,
                "epochs": args.epochs,
                "timestamp": datetime.now().isoformat(),
                "results": all_results,
            }, f, indent=2)
        print(f"\n[OK] Aggregate results saved to: {agg_path}")


if __name__ == "__main__":
    main()