"""
AdaMoE Training Configuration
==============================
Single source of truth for all training hyperparameters.
Uses dataclasses (not YAML) — simpler, type-checked, IDE-friendly.

Override from CLI:
    python scripts/train.py --lr 3e-4 --batch_size 32 --run_name "exp_001"

All values are chosen to match modern LLM training conventions
(Chinchilla scaling, Llama training recipes).
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """Data pipeline configuration."""

    dataset_name: str = "DKYoon/SlimPajama-6B"
    # dataset_name: str = "gmongaras/SlimPajama-627B_Reupload"
    # dataset_name: str = "cerebras/SlimPajama-627B"
    # SlimPajama: 627B tokens, deduplicated, multi-domain
    # Good balance of quality and size. Alternatives: C4, RedPajama

    tokenizer_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    # Ungated copy of the Llama-2 tokenizer: exactly 32K vocab, matching the
    # model's vocab_size, so the >=32000 clamp in data.py never fires.
    # The previous default, GPT-NeoX (50K vocab), had every id >=32000 clamped
    # to 0, which in NeoX is <|endoftext|> -- rare tokens became fake EOS.

    max_seq_len: int = 1024

    # Streaming: don't download the full 627B dataset
    streaming: bool = True

    # Number of data loading workers
    num_workers: int = 4

    # Buffer size for shuffling streaming data
    shuffle_buffer_size: int = 10_000

    # Seed for reproducibility
    seed: int = 42


@dataclass
class OptimizerConfig:
    """
    Optimizer configuration following Chinchilla/Llama conventions.

    Key choices:
    - AdamW with β1=0.9, β2=0.95 (not 0.999 — more aggressive for LLMs)
    - Weight decay 0.1 (standard for LLM pretraining)
    - Gradient clipping at 1.0 (prevents spikes)
    - Cosine LR schedule with warmup (smooth, well-understood)
    """

    # Optimizer
    optimizer: str = "adamw"
    lr: float = 3e-4  # Peak learning rate
    min_lr: float = 3e-5  # Minimum LR (10% of peak, after cosine decay)
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    # LR Schedule
    scheduler: str = "cosine"  # "cosine" or "linear"
    warmup_steps: int = 1000  # Linear warmup steps
    # Total steps set in TrainConfig based on tokens/batch size


@dataclass
class TrainConfig:
    """
    Main training configuration.

    Token budget: 10B tokens (Chinchilla-optimal for ~177M params would be ~3.5B,
    but we train longer for better quality + more expert specialization data).

    Effective batch size:
        micro_batch_size × gradient_accumulation_steps × num_gpus
        = 16 × 8 × 1 = 128 sequences
        = 128 × 1024 tokens = 131,072 tokens per step (~128K)

    Total steps: 10B / 131,072 ≈ 76,294 steps
    """

    # --- Run Identity ---
    run_name: str = "dense_baseline_v1"
    project_name: str = "adamoe"
    output_dir: str = "checkpoints"
    log_dir: str = "logs"

    # --- Resume ---
    # Path to a .pt checkpoint to resume from, or the literal "auto" to pick
    # the latest checkpoint from {output_dir}/{run_name}/. None = train fresh.
    resume: Optional[str] = None

    # --- Batch Size ---
    micro_batch_size: int = 16  # Per-GPU batch size
    gradient_accumulation_steps: int = 8  # Accumulate before optimizer step
    # Effective batch = 16 * 8 = 128 sequences = 131K tokens

    # --- Training Duration ---
    total_tokens: int = 10_000_000_000  # 10B tokens
    max_steps: Optional[int] = None  # Auto-calculated from total_tokens

    # --- Precision ---
    dtype: str = "bfloat16"  # bf16 mixed precision (A100/H100)
    # Falls back to fp16 on older GPUs (V100)
    compile_model: bool = os.name != "nt"  # disabled on Windows due to MSVC path space issues

    # --- Logging ---
    log_interval: int = 10  # Log every N steps
    eval_interval: int = 500  # Evaluate every N steps
    save_interval: int = 2000  # Save checkpoint every N steps
    eval_steps: int = 50  # Number of eval batches

    # --- Wandb ---
    use_wandb: bool = True
    wandb_project: str = "adamoe"
    wandb_entity: Optional[str] = None  # Your W&B username/team

    # --- Reproducibility ---
    seed: int = 42

    # --- Device ---
    device: str = "cuda"
    num_gpus: int = 1  # Set > 1 for DDP

    # --- Sub-configs ---
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    def __post_init__(self):
        """Compute derived values."""
        self.tokens_per_step = (
            self.micro_batch_size
            * self.gradient_accumulation_steps
            * self.num_gpus
            * self.data.max_seq_len
        )
        if self.max_steps is None:
            self.max_steps = self.total_tokens // self.tokens_per_step

        # Create output directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # Set dtype
        import torch

        self.torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16

    def print_summary(self):
        """Print a human-readable training summary."""
        print("=" * 60)
        print("  AdaMoE Training Configuration")
        print("=" * 60)
        print(f"  Run name:           {self.run_name}")
        print(f"  Total tokens:       {self.total_tokens / 1e9:.1f}B")
        print(f"  Max steps:          {self.max_steps:,}")
        print(f"  Tokens per step:    {self.tokens_per_step:,}")
        print(f"  Micro batch size:   {self.micro_batch_size}")
        print(f"  Grad accum steps:   {self.gradient_accumulation_steps}")
        print(
            f"  Effective batch:    {self.micro_batch_size * self.gradient_accumulation_steps} seqs"
        )
        print(f"  Sequence length:    {self.data.max_seq_len}")
        print(f"  Peak LR:            {self.optimizer.lr}")
        print(f"  Warmup steps:       {self.optimizer.warmup_steps}")
        print(f"  Weight decay:       {self.optimizer.weight_decay}")
        print(f"  Precision:          {self.dtype}")
        print(f"  torch.compile:      {self.compile_model}")
        print(f"  GPUs:               {self.num_gpus}")
        print("=" * 60)


# =============================================================================
# CLI Override Helper
# =============================================================================


def parse_args_into_config() -> TrainConfig:
    """
    Parse command-line arguments and override config defaults.

    Usage:
        python scripts/train.py --lr 1e-4 --run_name my_experiment
    """
    import argparse

    parser = argparse.ArgumentParser(description="AdaMoE Training")

    # Top-level
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help='Path to a .pt checkpoint, or "auto" to pick the latest from '
             '{output_dir}/{run_name}/.',
    )

    # Batch / duration
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--total_tokens", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)

    # Optimizer
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--grad_clip", type=float, default=None)

    # Precision / compile
    parser.add_argument("--dtype", type=str, default=None, choices=["bfloat16", "float16"])
    parser.add_argument("--no_compile", action="store_true")

    # Data
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)

    # Logging
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_entity", type=str, default=None)

    # Device
    parser.add_argument("--num_gpus", type=int, default=None)

    args = parser.parse_args()
    config = TrainConfig()

    # Apply overrides (only non-None values)
    simple_fields = [
        "run_name",
        "output_dir",
        "seed",
        "resume",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "total_tokens",
        "max_steps",
        "dtype",
        "log_interval",
        "eval_interval",
        "save_interval",
        "num_gpus",
    ]
    for f in simple_fields:
        val = getattr(args, f, None)
        if val is not None:
            setattr(config, f, val)

    # Optimizer overrides
    opt_fields = ["lr", "min_lr", "weight_decay", "warmup_steps", "grad_clip"]
    for f in opt_fields:
        val = getattr(args, f, None)
        if val is not None:
            setattr(config.optimizer, f, val)

    # Data overrides
    data_fields = ["dataset_name", "tokenizer_name", "max_seq_len"]
    for f in data_fields:
        val = getattr(args, f, None)
        if val is not None:
            setattr(config.data, f, val)

    # Boolean flags
    if args.no_compile:
        config.compile_model = False
    if args.no_wandb:
        config.use_wandb = False
    if args.wandb_entity:
        config.wandb_entity = args.wandb_entity

    # Recompute derived values. TrainConfig() already derived max_steps from the
    # default total_tokens, so clear it or --total_tokens would be ignored.
    if args.max_steps is None:
        config.max_steps = None
    config.__post_init__()

    return config


if __name__ == "__main__":
    config = TrainConfig()
    config.print_summary()
