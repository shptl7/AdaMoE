"""Evaluate a single trained checkpoint (perplexity, downstream metrics, pruning).

Usage:
    # Quick eval (perplexity + routing stats only)
    python src/evaluation/evaluate.py \
        --checkpoint checkpoints/adamoe_full_v1/latest.pt \
        --model_type adamoe \
        --variant full \
        --skip_downstream

    # Full eval (perplexity + downstream + pruning)
    python src/evaluation/evaluate.py \
        --checkpoint checkpoints/adamoe_full_v1/latest.pt \
        --model_type adamoe \
        --variant full \
        --output eval_results/adamoe_full.json

    # Evaluate dense baseline
    python src/evaluation/evaluate.py \
        --checkpoint checkpoints/dense_baseline_v1/latest.pt \
        --model_type dense \
        --output eval_results/dense_baseline.json
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="AdaMoE Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--model_type", type=str, default="adamoe",
                        choices=["dense", "moe", "adamoe"],
                        help="Type of model to load")
    parser.add_argument("--variant", type=str, default="full",
                        help="AdaMoE variant (only for model_type=adamoe)")
    parser.add_argument("--skip_downstream", action="store_true",
                        help="Skip downstream task evaluation (faster)")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results JSON to this path")
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    
    from src.evaluation.eval_harness import run_full_evaluation
    
    results = run_full_evaluation(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        variant=args.variant,
        skip_downstream=args.skip_downstream,
        device_str=args.device,
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  RESULTS: {results.model_name}")
    print(f"{'='*60}")
    print(f"  Params:       {results.total_params_m:.0f}M total / {results.active_params_m:.0f}M active")
    print(f"  Val PPL:      {results.val_perplexity:.2f}")
    if results.downstream:
        print(f"  Downstream:   {results.downstream_avg:.1f}% avg")
        for t, s in results.downstream.items():
            print(f"    {t:>18s}: {s:.1f}%")
    if results.prune_perplexities:
        print(f"  Pruning:")
        for n, p in sorted(results.prune_perplexities.items()):
            deg = ((p - results.val_perplexity) / results.val_perplexity * 100)
            print(f"    prune {n}: {p:.1f} (+{deg:.1f}%)")
    if results.num_super_experts > 0:
        print(f"  Super experts: {results.num_super_experts}")
    
    # Save
    if args.output:
        import json
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results.to_dict(), f, indent=2)
        print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()