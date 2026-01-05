#!/bin/bash
# =============================================================================
# run_missing_rq1.sh
# =============================================================================
# Run RQ1 experiments that don't have JSON results yet
# =============================================================================

set -e

GPU=${1:-0}
RESULTS_DIR="results/rq1"

echo "=============================================================="
echo "Running missing RQ1 experiments on GPU $GPU"
echo "=============================================================="

# Model name mappings
get_model_name() {
    local MODEL=$1
    case $MODEL in
        bert) echo "bert-base-uncased" ;;
        gpt2) echo "gpt2-medium" ;;
        pythia) echo "EleutherAI/pythia-410m" ;;
        *) echo "$MODEL" ;;
    esac
}

run_if_missing() {
    local METHOD=$1
    local MODEL=$2
    
    local JSON_FILE="${RESULTS_DIR}/rq1_${METHOD}_${MODEL}.json"
    local LOG_FILE="${RESULTS_DIR}/rq1_${METHOD}_${MODEL}.log"
    
    if [ -f "$JSON_FILE" ]; then
        echo "[SKIP] $JSON_FILE already exists"
        return 0
    fi
    
    local MODEL_NAME=$(get_model_name "$MODEL")
    
    echo ""
    echo "--------------------------------------------------------------"
    echo "Running: $METHOD on $MODEL"
    echo "Model: $MODEL_NAME"
    echo "Output: $JSON_FILE"
    echo "--------------------------------------------------------------"
    
    # Match parameters from successful runs
    python experiments_rq1_utility_sparsity.py \
        --method "$METHOD" \
        --model "$MODEL_NAME" \
        --dataset "stanfordnlp/sst2" \
        --text_col "sentence" \
        --label_col "label" \
        --num_labels 2 \
        --max_len 128 \
        --batch_size 16 \
        --epochs 1 \
        --sparsities 0.1 0.3 0.5 0.7 0.85 \
        --sparsity_lambda 20.0 \
        --sparsity_schedule "fixed" \
        --sparsity_loss_type "quadratic" \
        --gate_nudge_strength 0.05 \
        --use_projection \
        --proj_every 200 \
        --sens_schema "basic_pii" \
        --sens_rank 64 \
        --device "cuda:$GPU" \
        --out_json "$JSON_FILE" \
        2>&1 | tee "$LOG_FILE"
    
    if [ -f "$JSON_FILE" ]; then
        echo "[OK] $METHOD on $MODEL completed"
    else
        echo "[FAILED] $METHOD on $MODEL"
    fi
}

# Create results directory if needed
mkdir -p "$RESULTS_DIR"

# All methods that should have results
METHODS="wpp_se magnitude random structured distillation factorization ablation_gates_only ablation_projection_only ablation_no_privacy ablation_random_gates"
MODELS="bert gpt2 pythia"

# Count missing
echo ""
echo "Checking for missing experiments..."
MISSING=0
for METHOD in $METHODS; do
    for MODEL in $MODELS; do
        JSON_FILE="${RESULTS_DIR}/rq1_${METHOD}_${MODEL}.json"
        if [ ! -f "$JSON_FILE" ]; then
            echo "  Missing: rq1_${METHOD}_${MODEL}.json"
            MISSING=$((MISSING + 1))
        fi
    done
done
echo "Total missing: $MISSING"
echo ""

# Run missing experiments
for METHOD in $METHODS; do
    for MODEL in $MODELS; do
        run_if_missing "$METHOD" "$MODEL"
    done
done

echo ""
echo "=============================================================="
echo "Done! Final check..."
echo "=============================================================="

# Count results
TOTAL_JSON=$(ls -1 ${RESULTS_DIR}/rq1_*.json 2>/dev/null | wc -l)
echo "Total JSON results: $TOTAL_JSON"

# List any still missing
echo ""
echo "Still missing (if any):"
STILL_MISSING=0
for METHOD in $METHODS; do
    for MODEL in $MODELS; do
        JSON_FILE="${RESULTS_DIR}/rq1_${METHOD}_${MODEL}.json"
        if [ ! -f "$JSON_FILE" ]; then
            echo "  - rq1_${METHOD}_${MODEL}.json"
            STILL_MISSING=$((STILL_MISSING + 1))
        fi
    done
done

if [ $STILL_MISSING -eq 0 ]; then
    echo "  None! All experiments complete."
fi

echo ""
echo "Done!"