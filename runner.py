#!/usr/bin/env python
"""
runner.py
=========

Unified experiment runner for WPP-SE research questions.

Usage:
    python runner.py --rq one                    # Run all RQ1 experiments
    python runner.py --rq two --model bert       # Run RQ2 with BERT only
    python runner.py --rq three --model gpt2     # Run RQ3 with GPT-2
    python runner.py --rq all                    # Run everything
    python runner.py --rq one --dry_run          # Print commands without running

Options:
    --rq: one, two, three, four, or all
    --model: bert, gpt2, pythia, or all (default: all applicable)
    --gpu: GPU device ID (default: 0)
    --dry_run: Print commands without executing
    --sequential: Run one at a time (default, safer)
"""

import argparse
import subprocess
import sys
import os
from typing import List, Dict, Tuple
from datetime import datetime


# =============================================================================
# Configuration
# =============================================================================

# Base settings matching your config
BASE_CONFIG = {
    "batch_size": 16,
    "max_len": 128,
    "epochs": 1,
    "sparsity_lambda": 20.0,
    "sparsity_loss_type": "quadratic",
    "gate_nudge_strength": 0.05,
    "log_every_steps": 500,
    "seed": 42,
}

# Model definitions
MODELS = {
    "bert": {
        "name": "bert-base-uncased",
        "type": "encoder",
        "rq_support": ["one", "two"],
    },
    "gpt2": {
        "name": "gpt2-medium",
        "type": "decoder",
        "rq_support": ["one", "two", "three", "four"],
    },
    "pythia": {
        "name": "EleutherAI/pythia-410m",
        "type": "decoder", 
        "rq_support": ["one", "two", "three", "four"],
    },
}

# Methods per RQ
RQ_METHODS = {
    "one": [
        "wpp_se",
        "magnitude",
        "random",
        "structured",
        "factorization",
        "distillation",
        "ablation_gates_only",
        "ablation_projection_only",
        "ablation_random_gates",
        "ablation_no_privacy",
    ],
    "two": [
        "wpp_se",
        "magnitude",
        "random",
        "dense",
        "ablation_gates_only",
        "ablation_projection_only",
    ],
    "three": [
        "wpp_se",
        "magnitude",
        "random",
        "dense",
        "ablation_gates_only",
        "ablation_projection_only",
    ],
    "four": [
        "wpp_se",
        "magnitude",
        "random",
        "dense",
    ],
}


# =============================================================================
# Command Builders
# =============================================================================

def build_rq1_command(method: str, model_key: str, gpu: int) -> Tuple[str, str]:
    """Build RQ1 command and log filename."""
    model_name = MODELS[model_key]["name"]
    model_short = model_key
    
    base_cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "python", "-u", "experiments_rq1_utility_sparsity.py",
        "--method", method,
        "--model", model_name,
        "--batch_size", str(BASE_CONFIG["batch_size"]),
        "--max_len", str(BASE_CONFIG["max_len"]),
        "--epochs", str(BASE_CONFIG["epochs"]),
        "--seed", str(BASE_CONFIG["seed"]),
        "--log_every_steps", str(BASE_CONFIG["log_every_steps"]),
    ]
    
    # Method-specific arguments
    if method == "wpp_se":
        base_cmd.extend([
            "--sparsities", "0.1", "0.3", "0.5", "0.7", "0.85",
            "--sparsity_lambda", str(BASE_CONFIG["sparsity_lambda"]),
            "--sparsity_loss_type", BASE_CONFIG["sparsity_loss_type"],
            "--gate_nudge_strength", str(BASE_CONFIG["gate_nudge_strength"]),
            "--use_projection",
        ])
    elif method in ["magnitude", "random", "structured", "ablation_gates_only", "ablation_random_gates"]:
        base_cmd.extend([
            "--sparsities", "0.1", "0.3", "0.5", "0.7", "0.85",
        ])
        if method == "ablation_gates_only":
            base_cmd.extend(["--sparsity_lambda", str(BASE_CONFIG["sparsity_lambda"])])
    elif method == "factorization":
        base_cmd.extend([
            "--rank_ratios", "0.9", "0.7", "0.5", "0.3", "0.15",
        ])
    elif method == "distillation":
        base_cmd.extend([
            "--kd_epochs", "3",
        ])
    # ablation_projection_only and ablation_no_privacy need no extra args
    
    out_json = f"rq1_{method}_{model_short}.json"
    log_file = f"rq1_{method}_{model_short}.log"
    base_cmd.extend(["--out_json", out_json])
    
    cmd = " ".join(base_cmd)
    return cmd, log_file


def build_rq2_command(method: str, model_key: str, gpu: int) -> Tuple[str, str]:
    """Build RQ2 command and log filename."""
    model_name = MODELS[model_key]["name"]
    model_short = model_key
    
    base_cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "python", "-u", "experiments_rq2_attribute_inference.py",
        "--method", method,
        "--model", model_name,
        "--dataset", "blog_authorship_prepared",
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
    
    out_json = f"rq2_{method}_{model_short}.json"
    log_file = f"rq2_{method}_{model_short}.log"
    base_cmd.extend(["--out_json", out_json])
    
    cmd = " ".join(base_cmd)
    return cmd, log_file


def build_rq3_command(method: str, model_key: str, gpu: int) -> Tuple[str, str]:
    """Build RQ3 command and log filename."""
    model_name = MODELS[model_key]["name"]
    model_short = model_key
    
    base_cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "python", "-u", "experiments_rq3_wikitext_memorization.py",
        "--method", method,
        "--model", model_name,
        "--batch_size", "2",  # Smaller for LM
        "--block_size", "256",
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
    
    out_json = f"rq3_{method}_{model_short}.json"
    log_file = f"rq3_{method}_{model_short}.log"
    base_cmd.extend(["--out_json", out_json])
    
    cmd = " ".join(base_cmd)
    return cmd, log_file


def build_rq4_command(method: str, model_key: str, gpu: int) -> Tuple[str, str]:
    """Build RQ4 command and log filename."""
    model_name = MODELS[model_key]["name"]
    model_short = model_key
    
    base_cmd = [
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "python", "-u", "experiments_rq4_prefix_extraction.py",
        "--method", method,
        "--model", model_name,
        "--canary", "CANARY-UNIQUE-STRING-9487-ABCD-XYZ",
        "--n", "50",
        "--seed", str(BASE_CONFIG["seed"]),
    ]
    
    # Method-specific arguments
    if method == "wpp_se":
        base_cmd.extend([
            "--target_sparsity", "0.5",
        ])
    elif method in ["magnitude", "random"]:
        base_cmd.extend([
            "--target_sparsity", "0.5",
        ])
    # dense needs no extra args
    
    out_json = f"rq4_{method}_{model_short}.json"
    log_file = f"rq4_{method}_{model_short}.log"
    base_cmd.extend(["--out_json", out_json])
    
    cmd = " ".join(base_cmd)
    return cmd, log_file


# =============================================================================
# Runner Logic
# =============================================================================

def get_commands_for_rq(rq: str, model_filter: str, gpu: int) -> List[Tuple[str, str]]:
    """Get all commands for a given RQ and model filter."""
    commands = []
    methods = RQ_METHODS.get(rq, [])
    
    # Determine which models to use
    if model_filter == "all":
        model_keys = [k for k, v in MODELS.items() if rq in v["rq_support"]]
    else:
        if model_filter in MODELS and rq in MODELS[model_filter]["rq_support"]:
            model_keys = [model_filter]
        else:
            print(f"[warning] Model '{model_filter}' does not support RQ {rq}")
            return []
    
    # Build commands
    for model_key in model_keys:
        for method in methods:
            if rq == "one":
                cmd, log = build_rq1_command(method, model_key, gpu)
            elif rq == "two":
                cmd, log = build_rq2_command(method, model_key, gpu)
            elif rq == "three":
                cmd, log = build_rq3_command(method, model_key, gpu)
            elif rq == "four":
                cmd, log = build_rq4_command(method, model_key, gpu)
            else:
                continue
            commands.append((cmd, log))
    
    return commands


def run_command(cmd: str, log_file: str, dry_run: bool = False) -> bool:
    """Run a single command with nohup-style logging."""
    full_cmd = f"nohup {cmd} > {log_file} 2>&1"
    
    print(f"\n{'='*70}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Running: {log_file.replace('.log', '')}")
    print(f"{'='*70}")
    
    if dry_run:
        print(f"[DRY RUN] {full_cmd}")
        return True
    
    print(f"Command: {cmd[:100]}...")
    print(f"Log: {log_file}")
    
    # Run synchronously (not as background process) so we run sequentially
    try:
        # Use shell=True to handle the CUDA_VISIBLE_DEVICES env var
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
    ap = argparse.ArgumentParser(description="Run WPP-SE experiments")
    ap.add_argument("--rq", type=str, required=True,
                    choices=["one", "two", "three", "four", "all"],
                    help="Research question to run: one, two, three, four, or all")
    ap.add_argument("--model", type=str, default="all",
                    choices=["bert", "gpt2", "pythia", "all"],
                    help="Model to use (default: all applicable)")
    ap.add_argument("--gpu", type=int, default=0,
                    help="GPU device ID (default: 0)")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print commands without executing")
    ap.add_argument("--list", action="store_true",
                    help="List all commands and exit")
    
    args = ap.parse_args()
    
    # Determine which RQs to run
    if args.rq == "all":
        rqs = ["one", "two", "three", "four"]
    else:
        rqs = [args.rq]
    
    # Collect all commands
    all_commands = []
    for rq in rqs:
        commands = get_commands_for_rq(rq, args.model, args.gpu)
        all_commands.extend(commands)
    
    if not all_commands:
        print("[error] No valid commands to run. Check model/RQ compatibility.")
        sys.exit(1)
    
    # Print summary
    print(f"\n{'#'*70}")
    print(f"# WPP-SE Experiment Runner")
    print(f"# RQ: {args.rq}")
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
