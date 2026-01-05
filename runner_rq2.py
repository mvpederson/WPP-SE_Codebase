#!/usr/bin/env python
"""
runner_rq2.py
=============

Dedicated experiment runner for RQ2: Attribute Inference.

Usage:
    python runner_rq2.py --model bert --attr gender          # BERT with gender
    python runner_rq2.py --model bert --attr age             # BERT with age
    python runner_rq2.py --model all --attr age              # All models with age
    python runner_rq2.py --model gpt2 --attr gender --list   # Preview commands

Options:
    --model: bert, gpt2, pythia, or all
    --attr: gender or age (sensitive attribute to test)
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
    "batch_size": 16,
    "max_len": 128,
    "epochs": 1,
    "sparsity_lambda": 20.0,
    "seed": 42,
}

MODELS = {
    "bert": "bert-base-uncased",
    "gpt2": "gpt2-medium",
    "pythia": "EleutherAI/pythia-410m",
}

RQ2_METHODS = [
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

def build_rq2_command(method: str, model_key: str, gpu: int, attr: str) -> Tuple[str, str]:
    """Build RQ2 command and log filename."""
    model_name = MODELS[model_key]
    
    # Dataset and attribute configuration
    if attr == "age":
        dataset = "blog_authorship_age_prepared"
        attr_classes = 3  # 3 age groups
        attr_suffix = "_age"
    else:
        dataset = "blog_authorship_prepared"
        attr_classes = 2  # gender: male/female
        attr_suffix = "_gender"
    
    # Task has 21 topic classes
    num_labels = 21
    
    base_cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "python", "-u", "experiments_rq2_attribute_inference.py",
        "--method", method,
        "--model", model_name,
        "--dataset", dataset,
        "--num_labels", str(num_labels),
        "--attr_classes", str(attr_classes),
        "--batch_size", str(BASE_CONFIG["batch_size"]),
        "--max_len", str(BASE_CONFIG["max_len"]),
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
    
    out_json = f"rq2_{method}_{model_key}{attr_suffix}.json"
    log_file = f"rq2_{method}_{model_key}{attr_suffix}.log"
    base_cmd.extend(["--out_json", out_json])
    
    cmd = " ".join(base_cmd)
    return cmd, log_file


# =============================================================================
# Runner Logic
# =============================================================================

def get_all_commands(model_filter: str, gpu: int, attr: str) -> List[Tuple[str, str]]:
    """Get all RQ2 commands for given model filter and attribute."""
    commands = []
    
    if model_filter == "all":
        model_keys = list(MODELS.keys())
    else:
        model_keys = [model_filter]
    
    for model_key in model_keys:
        for method in RQ2_METHODS:
            cmd, log = build_rq2_command(method, model_key, gpu, attr)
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
    ap = argparse.ArgumentParser(description="Run RQ2 Attribute Inference experiments")
    ap.add_argument("--model", type=str, default="all",
                    choices=["bert", "gpt2", "pythia", "all"],
                    help="Model to use (default: all)")
    ap.add_argument("--attr", type=str, required=True,
                    choices=["gender", "age"],
                    help="Sensitive attribute to test (required)")
    ap.add_argument("--gpu", type=int, default=0,
                    help="GPU device ID (default: 0)")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print commands without executing")
    ap.add_argument("--list", action="store_true",
                    help="List all commands and exit")
    
    args = ap.parse_args()
    
    # Collect commands
    all_commands = get_all_commands(args.model, args.gpu, args.attr)
    
    if not all_commands:
        print("[error] No valid commands to run.")
        sys.exit(1)
    
    # Print summary
    print(f"\n{'#'*70}")
    print(f"# RQ2: Attribute Inference Runner")
    print(f"# Model: {args.model}")
    print(f"# Attribute: {args.attr}")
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