#!/bin/bash
#
# runner_mask_transfer.sh
# =======================
# Run mask transfer experiments across models and sparsity levels
#
# Usage:
#   ./runner_mask_transfer.sh [--gpu 0] [--model bert] [--comprehensive]
#

set -e

# Defaults
GPU=1
MODEL="all"
COMPREHENSIVE=false
SPARSITIES="0.3 0.5 0.7"
FINETUNE_EPOCHS=1
BATCH_SIZE=16
MAX_LEN=128

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            GPU="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --comprehensive)
            COMPREHENSIVE=true
            shift
            ;;
        --sparsities)
            SPARSITIES="$2"
            shift 2
            ;;
        --epochs)
            FINETUNE_EPOCHS="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Model definitions
declare -A MODELS
MODELS[bert]="bert-base-uncased"
MODELS[gpt2]="gpt2-medium"
MODELS[pythia]="EleutherAI/pythia-410m"

# Determine which models to run
if [[ "$MODEL" == "all" ]]; then
    MODEL_LIST="bert gpt2 pythia"
else
    MODEL_LIST="$MODEL"
fi

# Script selection
if [[ "$COMPREHENSIVE" == true ]]; then
    SCRIPT="experiments_mask_transfer_comprehensive.py"
    SCRIPT_NAME="comprehensive"
else
    SCRIPT="experiments_mask_transfer.py"
    SCRIPT_NAME="basic"
fi

echo "######################################################################"
echo "# Mask Transfer Experiment Runner"
echo "# Mode: $SCRIPT_NAME"
echo "# GPU: $GPU"
echo "# Models: $MODEL_LIST"
echo "# Sparsities: $SPARSITIES"
echo "# Finetune epochs: $FINETUNE_EPOCHS"
echo "######################################################################"
echo ""

# Track results
TOTAL=0
SUCCESS=0
FAILED=0
START_TIME=$(date +%s)

# Run experiments
for model_key in $MODEL_LIST; do
    model_name="${MODELS[$model_key]}"
    
    if [[ -z "$model_name" ]]; then
        echo "[ERROR] Unknown model: $model_key"
        continue
    fi
    
    if [[ "$COMPREHENSIVE" == true ]]; then
        # Comprehensive: single run with multiple sparsities
        TOTAL=$((TOTAL + 1))
        
        out_json="mask_transfer_comprehensive_${model_key}.json"
        log_file="mask_transfer_comprehensive_${model_key}.log"
        
        echo "======================================================================"
        echo "[$(date +%H:%M:%S)] Running: $SCRIPT_NAME on $model_key"
        echo "======================================================================"
        echo "Model: $model_name"
        echo "Output: $out_json"
        echo "Log: $log_file"
        echo ""
        
        if CUDA_VISIBLE_DEVICES=$GPU python -u $SCRIPT \
            --model "$model_name" \
            --sparsities $SPARSITIES \
            --finetune_epochs $FINETUNE_EPOCHS \
            --batch_size $BATCH_SIZE \
            --max_len $MAX_LEN \
            --out_json "$out_json" \
            > "$log_file" 2>&1; then
            echo "[SUCCESS] $model_key"
            SUCCESS=$((SUCCESS + 1))
        else
            echo "[FAILED] $model_key - check $log_file"
            FAILED=$((FAILED + 1))
        fi
        echo ""
        
    else
        # Basic: separate run for each sparsity
        for sparsity in $SPARSITIES; do
            TOTAL=$((TOTAL + 1))
            
            # Convert sparsity to filename-safe format (0.5 -> 50)
            sp_pct=$(echo "$sparsity * 100" | bc | cut -d. -f1)
            
            out_json="mask_transfer_${model_key}_sp${sp_pct}.json"
            log_file="mask_transfer_${model_key}_sp${sp_pct}.log"
            
            echo "======================================================================"
            echo "[$(date +%H:%M:%S)] Running: $model_key @ ${sp_pct}% sparsity"
            echo "======================================================================"
            echo "Model: $model_name"
            echo "Output: $out_json"
            echo "Log: $log_file"
            echo ""
            
            if CUDA_VISIBLE_DEVICES=$GPU python -u $SCRIPT \
                --model "$model_name" \
                --sparsity $sparsity \
                --finetune_epochs $FINETUNE_EPOCHS \
                --batch_size $BATCH_SIZE \
                --max_len $MAX_LEN \
                --out_json "$out_json" \
                > "$log_file" 2>&1; then
                echo "[SUCCESS] $model_key @ ${sp_pct}%"
                SUCCESS=$((SUCCESS + 1))
            else
                echo "[FAILED] $model_key @ ${sp_pct}% - check $log_file"
                FAILED=$((FAILED + 1))
            fi
            echo ""
        done
    fi
done

# Summary
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

echo "######################################################################"
echo "# COMPLETED"
echo "# Success: $SUCCESS/$TOTAL"
echo "# Failed: $FAILED/$TOTAL"
echo "# Duration: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "######################################################################"

# List output files
echo ""
echo "Output files:"
ls -la mask_transfer_*.json 2>/dev/null || echo "  (none)"