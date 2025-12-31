"""Training entry point for the MoE baseline.

Examples:
    # Quick smoke test (CPU)
    python scripts/train_moe.py --run_name moe_smoke --max_steps 100 \
        --micro_batch_size 2 --gradient_accumulation_steps 1 --no_wandb --no_compile

    # Full MoE baseline
    python scripts/train_moe.py --run_name moe_baseline

See RUNBOOK.md for the full training recipe.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.moe_trainer import train_moe
from configs.train_config import parse_args_into_config


def main():
    config = parse_args_into_config()
    if config.run_name == "dense_baseline_v1":
        config.run_name = "moe_baseline_v1"
    model, metrics = train_moe(config)
    print(f"\nFinal metrics: {metrics}")


if __name__ == "__main__":
    main()
