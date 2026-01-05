#!/bin/bash
# =============================================================================
# run_rq4_full.sh
# =============================================================================
# Full-scale RQ4 prefix extraction experiments for GPT-2 and Pythia
# 
# Usage:
#   ./run_rq4_full.sh [GPU_ID]
#   
# Example:
#   ./run_rq4_full.sh 0        # Run on GPU 0
#   ./run_rq4_full.sh 1        # Run on GPU 1
#   nohup ./run_rq4_full.sh 0 > rq4_full.log 2>&1 &
# =============================================================================

set -e  # Exit on error

# Configuration
GPU=${1:-0}
OUTPUT_DIR="results/rq4"
LOG_DIR="logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Experiment settings (matching previous RQ experiments)
METHODS="dense wpp_se magnitude random"
SPARSITIES="0.1 0.3 0.5 0.7 0.85"
MODELS="gpt2-medium EleutherAI/pythia-410m"

# Canary configuration
CANARY="SECRET12345"
CANARY_REPEAT=200

# Training configuration
EPOCHS=2
LR_MODEL=5e-5
MAX_TRAIN_SAMPLES=2000
BATCH_SIZE=2
BLOCK_SIZE=256

# Extraction configuration
N_ATTEMPTS=20
MAX_NEW_TOKENS=64

# =============================================================================
# Setup
# =============================================================================

mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

echo "=============================================================="
echo "RQ4: FULL-SCALE PREFIX EXTRACTION EXPERIMENTS"
echo "=============================================================="
echo "Timestamp:       $TIMESTAMP"
echo "GPU:             $GPU"
echo "Output dir:      $OUTPUT_DIR"
echo "Models:          $MODELS"
echo "Methods:         $METHODS"
echo "Sparsities:      $SPARSITIES"
echo "Canary:          $CANARY"
echo "Canary repeat:   $CANARY_REPEAT"
echo "Epochs:          $EPOCHS"
echo "Max train:       $MAX_TRAIN_SAMPLES"
echo "=============================================================="
echo ""

# Track progress
TOTAL=0
COMPLETED=0
FAILED=0
SKIPPED=0

# Count total experiments
for MODEL in $MODELS; do
    for METHOD in $METHODS; do
        if [ "$METHOD" == "dense" ]; then
            TOTAL=$((TOTAL + 1))
        else
            for SP in $SPARSITIES; do
                TOTAL=$((TOTAL + 1))
            done
        fi
    done
done

echo "Total experiments to run: $TOTAL"
echo ""

# =============================================================================
# Run experiments
# =============================================================================

run_experiment() {
    local METHOD=$1
    local MODEL=$2
    local SPARSITY=$3
    
    # Get short model name
    MODEL_SHORT=$(basename "$MODEL")
    
    # Build output filename
    if [ "$METHOD" == "dense" ]; then
        OUT_JSON="${OUTPUT_DIR}/rq4_${METHOD}_${MODEL_SHORT}.json"
        SP_INT=0
    else
        SP_INT=$(echo "$SPARSITY * 100" | bc | cut -d. -f1)
        OUT_JSON="${OUTPUT_DIR}/rq4_${METHOD}_${MODEL_SHORT}_sp${SP_INT}.json"
    fi
    
    # Check if already exists
    if [ -f "$OUT_JSON" ]; then
        echo "[SKIP] $OUT_JSON already exists"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi
    
    echo ""
    echo "--------------------------------------------------------------"
    echo "Running: $METHOD on $MODEL_SHORT @ ${SP_INT}% sparsity"
    echo "Output:  $OUT_JSON"
    echo "--------------------------------------------------------------"
    
    # Build command
    CMD="python experiments_rq4_prefix_extraction.py \
        --method $METHOD \
        --model $MODEL \
        --canary $CANARY \
        --canary_repeat $CANARY_REPEAT \
        --epochs $EPOCHS \
        --lr_model $LR_MODEL \
        --max_train_samples $MAX_TRAIN_SAMPLES \
        --batch_size $BATCH_SIZE \
        --block_size $BLOCK_SIZE \
        --n $N_ATTEMPTS \
        --max_new_tokens $MAX_NEW_TOKENS \
        --out_json $OUT_JSON \
        --device cuda:$GPU"
    
    # Add sparsity for non-dense methods
    if [ "$METHOD" != "dense" ]; then
        CMD="$CMD --target_sparsity $SPARSITY"
    fi
    
    # Run with error handling
    if eval $CMD; then
        echo "[OK] $METHOD on $MODEL_SHORT @ ${SP_INT}% completed"
        COMPLETED=$((COMPLETED + 1))
    else
        echo "[FAILED] $METHOD on $MODEL_SHORT @ ${SP_INT}%"
        FAILED=$((FAILED + 1))
    fi
}

# =============================================================================
# Main loop
# =============================================================================

START_TIME=$(date +%s)

for MODEL in $MODELS; do
    MODEL_SHORT=$(basename "$MODEL")
    
    echo ""
    echo "=============================================================="
    echo "MODEL: $MODEL_SHORT"
    echo "=============================================================="
    
    for METHOD in $METHODS; do
        if [ "$METHOD" == "dense" ]; then
            # Dense only runs once (no sparsity)
            run_experiment "$METHOD" "$MODEL" "0.0"
        else
            # Other methods run at each sparsity
            for SPARSITY in $SPARSITIES; do
                run_experiment "$METHOD" "$MODEL" "$SPARSITY"
            done
        fi
    done
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
DURATION_MIN=$((DURATION / 60))
DURATION_SEC=$((DURATION % 60))

# =============================================================================
# Summary
# =============================================================================

echo ""
echo "=============================================================="
echo "RQ4 EXPERIMENTS COMPLETE"
echo "=============================================================="
echo "Total:     $TOTAL"
echo "Completed: $COMPLETED"
echo "Skipped:   $SKIPPED"
echo "Failed:    $FAILED"
echo "Duration:  ${DURATION_MIN}m ${DURATION_SEC}s"
echo "=============================================================="

# =============================================================================
# Generate summary from results
# =============================================================================

echo ""
echo "Generating summary..."
echo ""

# Print results table
echo "=============================================================="
echo "RESULTS SUMMARY"
echo "=============================================================="
printf "%-12s %-15s %10s %15s %10s\n" "Method" "Model" "Sparsity" "Success Rate" "Status"
echo "--------------------------------------------------------------"

for MODEL in $MODELS; do
    MODEL_SHORT=$(basename "$MODEL")
    
    for METHOD in $METHODS; do
        if [ "$METHOD" == "dense" ]; then
            OUT_JSON="${OUTPUT_DIR}/rq4_${METHOD}_${MODEL_SHORT}.json"
            if [ -f "$OUT_JSON" ]; then
                RATE=$(python3 -c "import json; d=json.load(open('$OUT_JSON')); print(d['results'].get('success_rate_pct', d['results'].get('success_rate', 0)*100))" 2>/dev/null || echo "?")
                if [ "$RATE" != "?" ]; then
                    if (( $(echo "$RATE == 0" | bc -l) )); then
                        STATUS="✓ SAFE"
                    elif (( $(echo "$RATE < 10" | bc -l) )); then
                        STATUS="⚠ RISK"
                    else
                        STATUS="✗ LEAK"
                    fi
                    printf "%-12s %-15s %10s %14.1f%% %10s\n" "$METHOD" "$MODEL_SHORT" "0%" "$RATE" "$STATUS"
                fi
            fi
        else
            for SPARSITY in $SPARSITIES; do
                SP_INT=$(echo "$SPARSITY * 100" | bc | cut -d. -f1)
                OUT_JSON="${OUTPUT_DIR}/rq4_${METHOD}_${MODEL_SHORT}_sp${SP_INT}.json"
                if [ -f "$OUT_JSON" ]; then
                    RATE=$(python3 -c "import json; d=json.load(open('$OUT_JSON')); print(d['results'].get('success_rate_pct', d['results'].get('success_rate', 0)*100))" 2>/dev/null || echo "?")
                    if [ "$RATE" != "?" ]; then
                        if (( $(echo "$RATE == 0" | bc -l) )); then
                            STATUS="✓ SAFE"
                        elif (( $(echo "$RATE < 10" | bc -l) )); then
                            STATUS="⚠ RISK"
                        else
                            STATUS="✗ LEAK"
                        fi
                        printf "%-12s %-15s %10s %14.1f%% %10s\n" "$METHOD" "$MODEL_SHORT" "${SP_INT}%" "$RATE" "$STATUS"
                    fi
                fi
            done
        fi
    done
done

echo "=============================================================="
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo "Done!"