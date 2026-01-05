#!/bin/bash
# =============================================================================
# run_missing_rq2.sh
# =============================================================================
# Run RQ2 experiments that don't have JSON results yet
# =============================================================================

set -e

GPU=${1:-0}
RESULTS_DIR="results/rq2"

# Dataset paths
AGE_DATASET="blog_authorship_age_prepared"
GENDER_DATASET="blog_authorship_prepared"

echo "=============================================================="
echo "Running missing RQ2 experiments on GPU $GPU"
echo "=============================================================="
echo "Age dataset: $AGE_DATASET"
echo "Gender dataset: $GENDER_DATASET"
echo "=============================================================="

# Model name mappings
get_model_name() {
    local MODEL=$1
    case $MODEL in
        bert) echo "bert-base-uncased" ;;
        gpt2) echo "gpt2" ;;
        pythia) echo "EleutherAI/pythia-410m" ;;
        *) echo "$MODEL" ;;
    esac
}

run_if_missing() {
    local METHOD=$1
    local MODEL=$2
    local ATTR=$3
    
    local JSON_FILE="${RESULTS_DIR}/rq2_${METHOD}_${MODEL}_${ATTR}.json"
    local LOG_FILE="${RESULTS_DIR}/rq2_${METHOD}_${MODEL}_${ATTR}.log"
    
    if [ -f "$JSON_FILE" ]; then
        echo "[SKIP] $JSON_FILE already exists"
        return 0
    fi
    
    local MODEL_NAME=$(get_model_name "$MODEL")
    
    # Dataset and attr_classes based on attribute
    local DATASET
    local ATTR_CLASSES
    if [ "$ATTR" == "age" ]; then
        DATASET="$AGE_DATASET"
        ATTR_CLASSES=3  # Age has 3 classes in the attr column
    else
        DATASET="$GENDER_DATASET"
        ATTR_CLASSES=2  # Gender has 2 classes
    fi
    
    echo ""
    echo "--------------------------------------------------------------"
    echo "Running: $METHOD on $MODEL for $ATTR"
    echo "Model: $MODEL_NAME"
    echo "Dataset: $DATASET"
    echo "Attr classes: $ATTR_CLASSES"
    echo "Output: $JSON_FILE"
    echo "--------------------------------------------------------------"
    
    # Match the parameters from successful BERT runs
    python experiments_rq2_attribute_inference.py \
        --method "$METHOD" \
        --model "$MODEL_NAME" \
        --dataset "$DATASET" \
        --text_col "text" \
        --label_col "label" \
        --attr_col "attr" \
        --num_labels 21 \
        --attr_classes "$ATTR_CLASSES" \
        --batch_size 16 \
        --max_len 128 \
        --target_sparsity 0.5 \
        --epochs 1 \
        --use_projection \
        --device "cuda:$GPU" \
        --out_json "$JSON_FILE" \
        2>&1 | tee "$LOG_FILE"
    
    if [ -f "$JSON_FILE" ]; then
        echo "[OK] $METHOD on $MODEL for $ATTR completed"
    else
        echo "[FAILED] $METHOD on $MODEL for $ATTR"
    fi
}

# Create results directory if needed
mkdir -p "$RESULTS_DIR"

# Run all missing GPT2 experiments
METHODS="dense wpp_se magnitude random ablation_gates_only ablation_projection_only"
ATTRS="age gender"

for METHOD in $METHODS; do
    for ATTR in $ATTRS; do
        run_if_missing "$METHOD" "gpt2" "$ATTR"
    done
done

echo ""
echo "=============================================================="
echo "Done! Checking results..."
echo "=============================================================="

# Count results
TOTAL_JSON=$(ls -1 ${RESULTS_DIR}/rq2_*.json 2>/dev/null | wc -l)
echo "Total JSON results: $TOTAL_JSON"

# List any still missing
echo ""
echo "Missing results (if any):"
for METHOD in dense wpp_se magnitude random ablation_gates_only ablation_projection_only; do
    for MODEL in bert gpt2 pythia; do
        for ATTR in age gender; do
            JSON_FILE="${RESULTS_DIR}/rq2_${METHOD}_${MODEL}_${ATTR}.json"
            if [ ! -f "$JSON_FILE" ]; then
                echo "  - $JSON_FILE"
            fi
        done
    done
done

echo ""
echo "Done!"