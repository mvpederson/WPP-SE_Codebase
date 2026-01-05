#!/bin/bash
#
# run_all_mask_transfer.sh
# ========================
# Run ALL mask transfer experiments (basic + comprehensive) for all models
#
# Usage:
#   nohup ./run_all_mask_transfer.sh --gpu 1 > run_all_mask_transfer.log 2>&1 &
#

cd "$(dirname "$0")"

GPU=${1:-1}
if [[ "$1" == "--gpu" ]]; then
    GPU="$2"
fi

SPARSITIES="0.3 0.5 0.7"
FINETUNE_EPOCHS=1
BATCH_SIZE=16
MAX_LEN=128

# Models
declare -A MODELS
MODELS[bert]="bert-base-uncased"
MODELS[gpt2]="gpt2-medium"
MODELS[pythia]="EleutherAI/pythia-410m"

MODEL_LIST="bert gpt2 pythia"

echo "######################################################################"
echo "# FULL MASK TRANSFER EXPERIMENT SUITE"
echo "# Started: $(date)"
echo "# GPU: $GPU"
echo "# Models: $MODEL_LIST"
echo "# Sparsities: $SPARSITIES"
echo "######################################################################"
echo ""

TOTAL=0
SUCCESS=0
FAILED=0
START_TIME=$(date +%s)

# ============================================================================
# PART 1: Basic Mask Transfer (each model × each sparsity)
# ============================================================================
echo ""
echo "######################################################################"
echo "# PART 1: Basic Mask Transfer"
echo "# (3 models × 3 sparsities = 9 experiments)"
echo "######################################################################"
echo ""

for model_key in $MODEL_LIST; do
    model_name="${MODELS[$model_key]}"
    
    for sparsity in $SPARSITIES; do
        TOTAL=$((TOTAL + 1))
        
        sp_pct=$(echo "$sparsity * 100" | bc | cut -d. -f1)
        out_json="mask_transfer_${model_key}_sp${sp_pct}.json"
        log_file="mask_transfer_${model_key}_sp${sp_pct}.log"
        
        echo "======================================================================"
        echo "[$TOTAL] $(date +%H:%M:%S) | Basic: $model_key @ ${sp_pct}% sparsity"
        echo "======================================================================"
        
        if CUDA_VISIBLE_DEVICES=$GPU python -u experiments_mask_transfer.py \
            --model "$model_name" \
            --sparsity $sparsity \
            --finetune_epochs $FINETUNE_EPOCHS \
            --batch_size $BATCH_SIZE \
            --max_len $MAX_LEN \
            --out_json "$out_json" \
            > "$log_file" 2>&1; then
            echo "[SUCCESS] $out_json"
            SUCCESS=$((SUCCESS + 1))
        else
            echo "[FAILED] Check $log_file"
            tail -5 "$log_file" 2>/dev/null
            FAILED=$((FAILED + 1))
        fi
        echo ""
    done
done

# ============================================================================
# PART 2: Comprehensive Mask Transfer (WPP-SE vs Random vs Magnitude)
# ============================================================================
echo ""
echo "######################################################################"
echo "# PART 2: Comprehensive Mask Transfer"
echo "# (3 models × 1 comprehensive run each = 3 experiments)"
echo "# Each comprehensive run tests 3 mask types × 4 conditions × 3 sparsities"
echo "######################################################################"
echo ""

for model_key in $MODEL_LIST; do
    model_name="${MODELS[$model_key]}"
    TOTAL=$((TOTAL + 1))
    
    out_json="mask_transfer_comprehensive_${model_key}.json"
    log_file="mask_transfer_comprehensive_${model_key}.log"
    
    echo "======================================================================"
    echo "[$TOTAL] $(date +%H:%M:%S) | Comprehensive: $model_key"
    echo "======================================================================"
    
    if CUDA_VISIBLE_DEVICES=$GPU python -u experiments_mask_transfer_comprehensive.py \
        --model "$model_name" \
        --sparsities $SPARSITIES \
        --finetune_epochs $FINETUNE_EPOCHS \
        --batch_size $BATCH_SIZE \
        --max_len $MAX_LEN \
        --out_json "$out_json" \
        > "$log_file" 2>&1; then
        echo "[SUCCESS] $out_json"
        SUCCESS=$((SUCCESS + 1))
    else
        echo "[FAILED] Check $log_file"
        tail -5 "$log_file" 2>/dev/null
        FAILED=$((FAILED + 1))
    fi
    echo ""
done

# ============================================================================
# SUMMARY
# ============================================================================
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

echo ""
echo "######################################################################"
echo "# COMPLETED"
echo "# Finished: $(date)"
echo "# Success: $SUCCESS/$TOTAL"
echo "# Failed: $FAILED/$TOTAL"
echo "# Duration: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "######################################################################"
echo ""

echo "Output files (Basic):"
ls -lh mask_transfer_*_sp*.json 2>/dev/null | head -20 || echo "  (none)"
echo ""
echo "Output files (Comprehensive):"
ls -lh mask_transfer_comprehensive_*.json 2>/dev/null | head -20 || echo "  (none)"
echo ""

# Quick results summary
echo "######################################################################"
echo "# QUICK RESULTS SUMMARY"
echo "######################################################################"
for f in mask_transfer_*.json; do
    if [[ -f "$f" ]]; then
        echo ""
        echo "=== $f ==="
        python3 -c "
import json
import sys
try:
    with open('$f') as f:
        data = json.load(f)
    if isinstance(data, list):
        # Comprehensive format
        for exp in data:
            sp = exp.get('target_sparsity', '?')
            print(f\"Sparsity {sp*100:.0f}%:\")
            for cond, res in exp.get('conditions', {}).items():
                acc = res.get('final_acc', res.get('accuracy', '?'))
                print(f\"  {cond}: {acc:.1f}%\" if isinstance(acc, float) else f\"  {cond}: {acc}\")
    else:
        # Basic format
        baseline = data.get('baseline', {}).get('classification', {}).get('accuracy', '?')
        no_ft = data.get('masked_no_finetune', {}).get('classification', {}).get('accuracy', '?')
        with_ft = data.get('masked_with_finetune', {}).get('classification', {}).get('accuracy', '?')
        print(f\"Baseline (no mask):     {baseline}\")
        print(f\"Masked (no finetune):   {no_ft}\")
        print(f\"Masked (with finetune): {with_ft}\")
except Exception as e:
    print(f'Error parsing: {e}')
" 2>/dev/null || echo "  (could not parse)"
    fi
done