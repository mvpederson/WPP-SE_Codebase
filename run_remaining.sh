#!/bin/bash
# Run remaining experiments

cd /mnt/user-data/outputs

echo "=============================================="
echo "REMAINING EXPERIMENTS"
echo "=============================================="

# 1. Re-run failed RQ1 experiments
echo ""
echo "[1] Re-running failed RQ1 experiments..."

# RQ1 factorization BERT
echo "  - RQ1 factorization BERT"
CUDA_VISIBLE_DEVICES=0 python -u experiments_rq1_utility_sparsity.py \
    --method factorization \
    --model bert-base-uncased \
    --sparsities 0.1 0.3 0.5 0.7 0.85 \
    --epochs 1 \
    --batch_size 16 \
    --max_len 128 \
    --out_json rq1_factorization_bert.json \
    > rq1_factorization_bert_rerun.log 2>&1

# RQ1 ablation_gates_only GPT-2
echo "  - RQ1 ablation_gates_only GPT-2"
CUDA_VISIBLE_DEVICES=0 python -u experiments_rq1_utility_sparsity.py \
    --method ablation_gates_only \
    --model gpt2-medium \
    --sparsities 0.1 0.3 0.5 0.7 0.85 \
    --sparsity_lambda 20.0 \
    --epochs 1 \
    --batch_size 16 \
    --max_len 128 \
    --out_json rq1_ablation_gates_only_gpt2.json \
    > rq1_ablation_gates_only_gpt2_rerun.log 2>&1

# 2. RQ1 Pythia (all 10 methods)
echo ""
echo "[2] Running RQ1 Pythia (all methods)..."

for method in wpp_se magnitude random structured factorization distillation ablation_gates_only ablation_projection_only ablation_random_gates ablation_no_privacy; do
    echo "  - RQ1 ${method} Pythia"
    
    extra_args=""
    if [[ "$method" == "wpp_se" || "$method" == ablation_* ]]; then
        extra_args="--sparsity_lambda 20.0"
    fi
    
    CUDA_VISIBLE_DEVICES=0 python -u experiments_rq1_utility_sparsity.py \
        --method $method \
        --model EleutherAI/pythia-410m \
        --sparsities 0.1 0.3 0.5 0.7 0.85 \
        --epochs 1 \
        --batch_size 16 \
        --max_len 128 \
        $extra_args \
        --out_json rq1_${method}_pythia.json \
        > rq1_${method}_pythia.log 2>&1
done

# 3. RQ2 GPT-2 (gender + age)
echo ""
echo "[3] Running RQ2 GPT-2..."

for attr in gender age; do
    for method in wpp_se magnitude random dense ablation_gates_only ablation_projection_only; do
        echo "  - RQ2 ${method} GPT-2 ${attr}"
        
        CUDA_VISIBLE_DEVICES=0 python -u experiments_rq2_attribute_inference.py \
            --method $method \
            --model gpt2-medium \
            --attribute $attr \
            --sparsities 0.3 0.5 0.7 \
            --epochs 1 \
            --batch_size 16 \
            --max_len 128 \
            --out_json rq2_${method}_gpt2_${attr}.json \
            > rq2_${method}_gpt2_${attr}.log 2>&1
    done
done

# 4. RQ2 Pythia (gender + age)
echo ""
echo "[4] Running RQ2 Pythia..."

for attr in gender age; do
    for method in wpp_se magnitude random dense ablation_gates_only ablation_projection_only; do
        echo "  - RQ2 ${method} Pythia ${attr}"
        
        CUDA_VISIBLE_DEVICES=0 python -u experiments_rq2_attribute_inference.py \
            --method $method \
            --model EleutherAI/pythia-410m \
            --attribute $attr \
            --sparsities 0.3 0.5 0.7 \
            --epochs 1 \
            --batch_size 16 \
            --max_len 128 \
            --out_json rq2_${method}_pythia_${attr}.json \
            > rq2_${method}_pythia_${attr}.log 2>&1
    done
done

echo ""
echo "=============================================="
echo "ALL REMAINING EXPERIMENTS COMPLETE"
echo "=============================================="