"""Training entry point for the dense baseline.

Examples:
    # Quick smoke test (CPU)
    python scripts/train.py --run_name test --max_steps 100 \
        --micro_batch_size 2 --gradient_accumulation_steps 1 --no_wandb --no_compile

    # Resume from the latest checkpoint of a run
    python scripts/train.py --run_name dense_baseline --resume auto

See RUNBOOK.md for the full training recipe.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import train
from configs.train_config import parse_args_into_config


def main():
    config = parse_args_into_config()
    model, metrics = train(config)
    print(f"\nFinal metrics: {metrics}")


if __name__ == "__main__":
    main()
