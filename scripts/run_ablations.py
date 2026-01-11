#!/usr/bin/env python3
"""
Run the full AdaMoE ablation table.

This script trains 6 model variants and produces the ablation
results table for the technical report.

| Run | Crit Bias | Adapt Cap | Mod Loss | Expert Drop | Variant Key |
|-----|-----------|-----------|----------|-------------|-------------|
| 1   |     ✗     |     ✗     |    ✗     |      ✗      | baseline    |
| 2   |     ✗     |     ✗     |    ✗     |      ✗      | crit_only   |
| 3   |     ✗     |     ✓     |    ✓     |      ✓      | no_bias     |
| 4   |     ✓     |     ✗     |    ✓     |      ✓      | no_capacity |
| 5   |     ✓     |     ✓     |    ✓     |      ✗      | no_dropout  |
| 6   |     ✓     |     ✓     |    ✓     |      ✓      | full        |

Usage:
    # Full ablation (long! ~6× single training time)
    python scripts/run_ablations.py

    # Quick ablation test (100 steps each)
    python scripts/run_ablations.py --max_steps 100 --no_wandb

    # Specific variants only
    python scripts/run_ablations.py --variants full baseline no_dropout
"""

import sys
import json
import time
from pathlib import Path
from datetime import timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse


def main():
    parser = argparse.ArgumentParser(description="AdaMoE Ablation Study")
    parser.add_argument(
        "--variants", nargs="+",
        default=["baseline", "crit_only", "no_bias", "no_capacity", "no_dropout", "full"],
        help="Which variants to run",
    )
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    from configs.train_config import TrainConfig
    from src.training.adamoe_trainer import train_adamoe
    
    results = {}
    total_start = time.time()
    
    print("=" * 70)
    print("  AdaMoE ABLATION STUDY")
    print(f"  Variants: {args.variants}")
    print("=" * 70)
    
    for i, variant in enumerate(args.variants):
        print(f"\n{'='*70}")
        print(f"  [{i+1}/{len(args.variants)}] Training variant: {variant}")
        print(f"{'='*70}")
        
        # Create config for this variant
        config = TrainConfig()
        config.run_name = f"ablation_{variant}"
        config.seed = args.seed  # same seed for fair comparison
        
        if args.max_steps is not None:
            config.max_steps = args.max_steps
            config.eval_interval = max(args.max_steps // 5, 10)
            config.save_interval = args.max_steps
            config.log_interval = max(args.max_steps // 20, 5)
        
        if args.no_wandb:
            config.use_wandb = False
        
        if args.no_compile:
            config.compile_model = False
        
        config.__post_init__()
        
        variant_start = time.time()
        _, metrics = train_adamoe(config, variant=variant)
        variant_time = time.time() - variant_start
        
        results[variant] = {
            "val_perplexity": metrics["val_perplexity"],
            "val_lm_loss": metrics["val_lm_loss"],
            "prune_results": metrics.get("prune_results", {}),
            "training_time_sec": variant_time,
        }
        
        print(f"\n  ✅ {variant} done in {timedelta(seconds=int(variant_time))}")
        print(f"     val_ppl: {metrics['val_perplexity']:.2f}")
    
    # ── Print results table ─────────────────────────────────────
    total_time = time.time() - total_start
    
    print(f"\n{'='*70}")
    print(f"  ABLATION RESULTS")
    print(f"  Total time: {timedelta(seconds=int(total_time))}")
    print(f"{'='*70}")
    
    print(f"\n  {'Variant':>15s} | {'Val PPL':>8s} | {'Val Loss':>8s} | "
          f"{'Prune1 PPL':>10s} | {'Prune2 PPL':>10s} | {'Time':>8s}")
    print(f"  {'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}")
    
    for variant, data in results.items():
        prune = data.get("prune_results", {})
        p1 = prune.get("prune_1", "-")
        p2 = prune.get("prune_2", "-")
        p1_str = f"{p1:.2f}" if isinstance(p1, float) else str(p1)
        p2_str = f"{p2:.2f}" if isinstance(p2, float) else str(p2)
        t = str(timedelta(seconds=int(data["training_time_sec"])))
        
        print(
            f"  {variant:>15s} | "
            f"{data['val_perplexity']:>8.2f} | "
            f"{data['val_lm_loss']:>8.4f} | "
            f"{p1_str:>10s} | "
            f"{p2_str:>10s} | "
            f"{t:>8s}"
        )
    
    # Save results
    results_path = Path("logs") / "ablation_results.json"
    results_path.parent.mkdir(exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")


if __name__ == "__main__":
    main()
