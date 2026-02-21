"""Training entry point for AdaMoE (criticality-aware MoE).

Variants: full, no_bias, no_capacity, no_loss, no_dropout, crit_only, baseline,
uniform_drop.

Examples:
    # Full AdaMoE
    python scripts/train_adamoe.py --variant full --run_name adamoe_full

    # Ablation: no expert dropout
    python scripts/train_adamoe.py --variant no_dropout --run_name adamoe_no_drop

    # Stronger expert dropout (default delta is 0.1)
    python scripts/train_adamoe.py --variant full --delta 0.5 --run_name adamoe_full_d0.5

    # Quick smoke test (CPU)
    python scripts/train_adamoe.py --variant full --run_name adamoe_smoke \
        --max_steps 100 --micro_batch_size 2 --gradient_accumulation_steps 1 \
        --no_wandb --no_compile

See RUNBOOK.md for the full training recipe.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AdaMoE Training")
    parser.add_argument("--variant", type=str, default="full",
                        choices=["full", "no_bias", "no_capacity",
                                 "no_loss", "no_dropout", "crit_only", "baseline",
                                 "uniform_drop"])
    parser.add_argument("--delta", type=float, default=None,
                        help="expert dropout strength (default: the variant's, 0.1)")
    args, remaining = parser.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining

    from configs.train_config import parse_args_into_config
    from src.training.adamoe_trainer import train_adamoe

    config = parse_args_into_config()
    model, metrics = train_adamoe(config, variant=args.variant, delta=args.delta)
    print(f"\nFinal metrics: {metrics}")


if __name__ == "__main__":
    main()
