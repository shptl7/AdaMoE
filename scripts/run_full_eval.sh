
# =============================================================
# AdaMoE: Evaluate all model variants
# =============================================================
# This script evaluates every checkpoint and produces all the
# numbers for the technical report.
#
# Prerequisites:
#   1. Train all models 
#   2. Install lm-eval: pip install lm-eval
#
# Usage:
#   bash scripts/run_full_eval.sh
#   bash scripts/run_full_eval.sh --skip_downstream  # faster
# =============================================================

set -e  # exit on error

EXTRA_ARGS="$@"
EVAL_DIR="eval_results"
CKPT_DIR="checkpoints"

mkdir -p $EVAL_DIR

echo "============================================="
echo "  AdaMoE Full Evaluation Pipeline"
echo "============================================="

# ── 1. Dense Baseline ──────────────────────────────────────
if [ -f "$CKPT_DIR/dense_baseline_v1/latest.pt" ]; then
    echo ""
    echo "  [1/8] Evaluating Dense Baseline..."
    python scripts/evaluate.py \
        --checkpoint $CKPT_DIR/dense_baseline_v1/latest.pt \
        --model_type dense \
        --output $EVAL_DIR/dense_baseline.json \
        $EXTRA_ARGS
fi

# ── 2. Standard MoE ───────────────────────────────────────
if [ -f "$CKPT_DIR/moe_baseline_v1/latest.pt" ]; then
    echo ""
    echo "  [2/8] Evaluating Standard MoE..."
    python scripts/evaluate.py \
        --checkpoint $CKPT_DIR/moe_baseline_v1/latest.pt \
        --model_type moe \
        --output $EVAL_DIR/moe_baseline.json \
        $EXTRA_ARGS
fi

# ── 3-8. AdaMoE Ablation Variants ─────────────────────────
VARIANTS=("baseline" "crit_only" "no_bias" "no_capacity" "no_dropout" "full")
COUNTER=3

for variant in "${VARIANTS[@]}"; do
    CKPT="$CKPT_DIR/adamoe_${variant}_v1/latest.pt"
    ALT_CKPT="$CKPT_DIR/ablation_${variant}/latest.pt"
    
    if [ -f "$CKPT" ]; then
        ACTUAL_CKPT=$CKPT
    elif [ -f "$ALT_CKPT" ]; then
        ACTUAL_CKPT=$ALT_CKPT
    else
        echo "  [$COUNTER/8] Skipping adamoe_${variant} (no checkpoint)"
        COUNTER=$((COUNTER + 1))
        continue
    fi
    
    echo ""
    echo "  [$COUNTER/8] Evaluating AdaMoE (${variant})..."
    python scripts/evaluate.py \
        --checkpoint $ACTUAL_CKPT \
        --model_type adamoe \
        --variant $variant \
        --output $EVAL_DIR/adamoe_${variant}.json \
        $EXTRA_ARGS
    
    COUNTER=$((COUNTER + 1))
done

# ── Generate tables ────────────────────────────────────────
echo ""
echo "  Generating comparison tables..."
python -m src.evaluation.results_aggregator \
    --results_dir $EVAL_DIR \
    --output_dir tables

# ── Run expert analysis on best model ──────────────────────
BEST_CKPT="$CKPT_DIR/adamoe_full_v1/latest.pt"
if [ -f "$BEST_CKPT" ]; then
    echo ""
    echo "  Running expert analysis on AdaMoE (full)..."
    python -m src.evaluation.expert_analysis \
        --checkpoint $BEST_CKPT \
        --variant full \
        --log_dir logs/adamoe_full_v1 \
        --output_dir analysis_output
fi

echo ""
echo "============================================="
echo "  ✅ All evaluations complete!"
echo "  Tables:   tables/"
echo "  Results:  $EVAL_DIR/"
echo "  Analysis: analysis_output/"
echo "============================================="
