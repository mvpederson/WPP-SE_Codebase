#!/usr/bin/env python
"""
runner_rq3.py
=============

Dedicated experiment runner for RQ3: Memorization / Canary Exposure.

Tests how much models memorize training data using canary strings.
Only works with decoder models (GPT-2, Pythia) - not BERT.

Usage:
    python runner_rq3.py --model gpt2 --gpu 0
    python runner_rq3.py --model pythia --gpu 1
    python runner_rq3.py --model all --gpu 0
    python runner_rq3.py --model gpt2 --list

Options:
    --model: gpt2, pythia, or all (BERT not supported for causal LM)
    --gpu: GPU device ID (default: 0)
    --dry_run: Print commands without executing
    --list: List all commands and exit
"""

import argparse
import subprocess
import sys
from typing import List, Tuple
from datetime import datetime


# =============================================================================
# Configuration
# =============================================================================

BASE_CONFIG = {
    "batch_size": 2,  # Smaller for LM training
    "block_size": 256,
    "epochs": 1,
    "sparsity_lambda": 20.0,
    "seed": 42,
}

# Only decoder models - BERT can't do causal LM
MODELS = {
    "gpt2": "gpt2-medium",
    "pythia": "EleutherAI/pythia-410m",
}

RQ3_METHODS = [
    "wpp_se",
    "magnitude",
    "random",
    "dense",
    "ablation_gates_only",
    "ablation_projection_only",
]


# =============================================================================
# Command Builder
# =============================================================================

def build_rq3_command(method: str, model_key: str, gpu: int) -> Tuple[str, str]:
    """Build RQ3 command and log filename."""
    model_name = MODELS[model_key]
    
    base_cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "python", "-u", "experiments_rq3_wikitext_memorization.py",
        "--method", method,
        "--model", model_name,
        "--batch_size", str(BASE_CONFIG["batch_size"]),
        "--block_size", str(BASE_CONFIG["block_size"]),
        "--epochs", str(BASE_CONFIG["epochs"]),
        "--seed", str(BASE_CONFIG["seed"]),
    ]
    
    # Method-specific arguments
    if method == "wpp_se":
        base_cmd.extend([
            "--target_sparsity", "0.5",
            "--sparsity_lambda", str(BASE_CONFIG["sparsity_lambda"]),
            "--use_projection",
        ])
    elif method in ["magnitude", "random", "ablation_gates_only"]:
        base_cmd.extend([
            "--target_sparsity", "0.5",
        ])
        if method == "ablation_gates_only":
            base_cmd.extend(["--sparsity_lambda", str(BASE_CONFIG["sparsity_lambda"])])
    # dense and ablation_projection_only need no extra sparsity args
    
    out_json = f"rq3_{method}_{model_key}.json"
    log_file = f"rq3_{method}_{model_key}.log"
    base_cmd.extend(["--out_json", out_json])
    
    cmd = " ".join(base_cmd)
    return cmd, log_file


# =============================================================================
# Runner Logic
# =============================================================================

def get_all_commands(model_filter: str, gpu: int) -> List[Tuple[str, str]]:
    """Get all RQ3 commands for given model filter."""
    commands = []
    
    if model_filter == "all":
        model_keys = list(MODELS.keys())
    else:
        if model_filter not in MODELS:
            print(f"[error] Model '{model_filter}' not supported for RQ3. Use: {list(MODELS.keys())}")
            return []
        model_keys = [model_filter]
    
    for model_key in model_keys:
        for method in RQ3_METHODS:
            cmd, log = build_rq3_command(method, model_key, gpu)
            commands.append((cmd, log))
    
    return commands


def run_command(cmd: str, log_file: str, dry_run: bool = False) -> bool:
    """Run a single command with logging."""
    print(f"\n{'='*70}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Running: {log_file.replace('.log', '')}")
    print(f"{'='*70}")
    
    if dry_run:
        print(f"[DRY RUN] {cmd}")
        return True
    
    print(f"Command: {cmd[:100]}...")
    print(f"Log: {log_file}")
    
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            stdout=open(log_file, 'w'),
            stderr=subprocess.STDOUT,
        )
        
        if result.returncode == 0:
            print(f"[SUCCESS] Completed: {log_file}")
            return True
        else:
            print(f"[FAILED] Return code {result.returncode}: {log_file}")
            return False
            
    except Exception as e:
        print(f"[ERROR] {e}")
        return False


def main():
    ap = argparse.ArgumentParser(description="Run RQ3 Memorization experiments")
    ap.add_argument("--model", type=str, default="all",
                    choices=["gpt2", "pythia", "all"],
                    help="Model to use (default: all). Note: BERT not supported.")
    ap.add_argument("--gpu", type=int, default=0,
                    help="GPU device ID (default: 0)")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print commands without executing")
    ap.add_argument("--list", action="store_true",
                    help="List all commands and exit")
    
    args = ap.parse_args()
    
    # Collect commands
    all_commands = get_all_commands(args.model, args.gpu)
    
    if not all_commands:
        print("[error] No valid commands to run.")
        sys.exit(1)
    
    # Print summary
    print(f"\n{'#'*70}")
    print(f"# RQ3: Memorization / Canary Exposure Runner")
    print(f"# Model: {args.model}")
    print(f"# GPU: {args.gpu}")
    print(f"# Total experiments: {len(all_commands)}")
    print(f"{'#'*70}")
    
    if args.list:
        print("\nCommands to run:")
        for i, (cmd, log) in enumerate(all_commands, 1):
            print(f"\n[{i}] {log}")
            print(f"    {cmd}")
        sys.exit(0)
    
    # Run commands sequentially
    success = 0
    failed = 0
    start_time = datetime.now()
    
    for i, (cmd, log) in enumerate(all_commands, 1):
        print(f"\n[{i}/{len(all_commands)}] Starting...")
        
        if run_command(cmd, log, args.dry_run):
            success += 1
        else:
            failed += 1
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    # Final summary
    print(f"\n{'#'*70}")
    print(f"# COMPLETED")
    print(f"# Success: {success}/{len(all_commands)}")
    print(f"# Failed: {failed}/{len(all_commands)}")
    print(f"# Duration: {duration}")
    print(f"{'#'*70}")
    
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()