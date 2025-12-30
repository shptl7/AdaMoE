"""
AdaMoE Trainer
===============
Complete training loop with:
  - Mixed precision (bf16/fp16)
  - Gradient accumulation
  - Cosine LR schedule with warmup
  - Gradient clipping
  - Wandb logging
  - Periodic evaluation + checkpointing
  - torch.compile support
  - Expert utilization logging

Usage:
    python scripts/train.py
    python scripts/train.py --lr 1e-4 --run_name "exp_002" --no_wandb
"""

import os
import sys
import math
import time
import json
from pathlib import Path
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.transformer import AdaMoEConfig, DenseTransformer
from src.training.data import create_dataloaders, create_val_dataloader
from configs.train_config import TrainConfig, parse_args_into_config


# =============================================================================
# Helpers
# =============================================================================


@torch.no_grad()
def _global_param_norm(model: nn.Module) -> float:
    """L2 norm of all trainable parameters concatenated. Used for the
    update/weight ratio metric — a sanity check that updates are not too
    large or too small relative to the weights they're updating."""
    sq = 0.0
    for p in model.parameters():
        if p.requires_grad:
            sq += p.detach().float().pow(2).sum().item()
    return math.sqrt(sq)


def _format_eta(seconds: float) -> str:
    """Human-friendly ETA string (e.g., '4h 12m')."""
    if seconds <= 0 or not math.isfinite(seconds):
        return "—"
    h, rem = divmod(int(seconds), 3600)
    m = rem // 60
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m"


# =============================================================================
# Learning Rate Scheduler
# =============================================================================

def get_lr(step: int, config: TrainConfig) -> float:
    """
    Cosine learning rate schedule with linear warmup.
    
    Profile:
        [0, warmup_steps]:          linear 0 → peak_lr
        [warmup_steps, max_steps]:  cosine peak_lr → min_lr
    
    This is the standard LR schedule for LLM pretraining.
    Smooth decay avoids the sharp drops of step schedules.
    """
    warmup = config.optimizer.warmup_steps
    peak_lr = config.optimizer.lr
    min_lr = config.optimizer.min_lr
    max_steps = config.max_steps
    
    # Linear warmup
    if step < warmup:
        return peak_lr * (step / max(warmup, 1))
    
    # Cosine decay
    if step >= max_steps:
        return min_lr
    
    # Progress through decay: 0.0 → 1.0
    progress = (step - warmup) / max(max_steps - warmup, 1)
    
    # Cosine annealing
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * coeff


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader,
    config: TrainConfig,
    device: torch.device,
    amp_ctx,
) -> dict:
    """
    Run evaluation on validation set.
    
    Returns:
        dict with "val_loss" and "val_perplexity"
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for batch in val_loader:
        if num_batches >= config.eval_steps:
            break
        
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        
        with amp_ctx:
            out = model(input_ids, labels=labels)
        
        total_loss += out["loss"].item()
        num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    perplexity = math.exp(min(avg_loss, 20))  # cap to avoid overflow
    
    model.train()
    return {
        "val_loss": avg_loss,
        "val_perplexity": perplexity,
    }


# =============================================================================
# Checkpointing
# =============================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: TrainConfig,
    metrics: dict,
):
    """Save model checkpoint with training state."""
    ckpt_dir = Path(config.output_dir) / config.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_path = ckpt_dir / f"step_{step}.pt"
    
    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": {
            "model": vars(AdaMoEConfig()),
            "training": {
                "run_name": config.run_name,
                "total_tokens": config.total_tokens,
                "lr": config.optimizer.lr,
            },
        },
    }
    
    torch.save(checkpoint, ckpt_path)
    print(f"  💾 Checkpoint saved: {ckpt_path}")
    
    # Also save a "latest" symlink
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.exists() or latest_path.is_symlink():
        latest_path.unlink()
    latest_path.symlink_to(ckpt_path.name)
    
    return ckpt_path


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict:
    """
    Load a checkpoint into the given model (and optionally optimizer).

    Returns the full checkpoint dict so callers can pull additional state
    (step count, tokens processed, best metrics) saved alongside weights.

    Strips the ``_orig_mod.`` prefix added by ``torch.compile`` so the same
    checkpoint round-trips between compiled and uncompiled models.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    # Normalize compile-prefixed keys
    prefix = "_orig_mod."
    if any(k.startswith(prefix) for k in state_dict):
        state_dict = {
            (k[len(prefix):] if k.startswith(prefix) else k): v
            for k, v in state_dict.items()
        }

    # If the live model itself is wrapped by torch.compile, route into ._orig_mod
    target = getattr(model, "_orig_mod", model)
    target.load_state_dict(state_dict)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    step = checkpoint.get("step", 0)
    print(f"  📂 Resumed from checkpoint: {path} (step {step})")
    return checkpoint


def _resolve_resume_path(config: "TrainConfig") -> Optional[Path]:
    """
    Translate ``config.resume`` into a concrete checkpoint path.

    - None / empty       → no resume (returns None)
    - "auto"             → newest step_*.pt in {output_dir}/{run_name}/
                           (or latest.pt if the symlink survived)
    - any other string   → treated as a literal path
    """
    if not config.resume:
        return None

    if config.resume == "auto":
        ckpt_dir = Path(config.output_dir) / config.run_name
        if not ckpt_dir.exists():
            print(f"  ⚠️  --resume auto: no checkpoint dir at {ckpt_dir}; starting fresh.")
            return None

        latest = ckpt_dir / "latest.pt"
        if latest.exists():
            return latest

        candidates = sorted(
            ckpt_dir.glob("step_*.pt"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if candidates:
            return candidates[-1]

        print(f"  ⚠️  --resume auto: no checkpoints found in {ckpt_dir}; starting fresh.")
        return None

    path = Path(config.resume)
    if not path.exists():
        raise FileNotFoundError(f"--resume path does not exist: {path}")
    return path


# =============================================================================
# Expert Routing Logger
# =============================================================================

class RoutingLogger:
    """
    Collects expert routing statistics during training.
    
    Design: We attach hooks to MoE layers to capture routing decisions
    without modifying the forward pass.
    """
    
    def __init__(self, log_dir: str, enabled: bool = False):
        self.log_dir = Path(log_dir)
        self.enabled = enabled
        self.buffer = []
    
    def log_step(self, step: int, routing_data: Optional[dict] = None):
        """Log routing statistics for one training step."""
        if not self.enabled or routing_data is None:
            return
        
        self.buffer.append({"step": step, **routing_data})
        
        # Flush every 100 steps
        if len(self.buffer) >= 100:
            self.flush()
    
    def flush(self):
        """Write buffered routing data to disk."""
        if not self.buffer:
            return
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / "routing_logs.jsonl"
        with open(path, "a") as f:
            for entry in self.buffer:
                f.write(json.dumps(entry) + "\n")
        self.buffer = []


# =============================================================================
# Main Training Loop
# =============================================================================

def train(config: Optional[TrainConfig] = None):
    """
    Main training function.
    
    This handles the full lifecycle:
    1. Setup (model, optimizer, data, logging)
    2. Training loop (forward, backward, optimizer step)
    3. Periodic evaluation and checkpointing
    4. Final evaluation and model saving
    """
    
    # ── Config ──────────────────────────────────────────────────
    if config is None:
        config = parse_args_into_config()
    config.print_summary()
    
    # ── Seed ────────────────────────────────────────────────────
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
    
    # ── Device ──────────────────────────────────────────────────
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # ── Model ───────────────────────────────────────────────────
    print("\n  Building model...")
    model_config = AdaMoEConfig()
    model = DenseTransformer(model_config)
    model = model.to(device)

    # ── Optimizer ───────────────────────────────────────────────
    # Built BEFORE torch.compile so optimizer references the original
    # parameter tensors (compile wraps the module without rebinding params).
    # Separate weight decay: apply to weights only, not biases/norms.
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.optimizer.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.optimizer.lr,
        betas=(config.optimizer.beta1, config.optimizer.beta2),
        eps=config.optimizer.eps,
        fused=True if device.type == "cuda" else False,  # fused AdamW is faster
    )

    n_decay = sum(p.numel() for p in decay_params)
    n_nodecay = sum(p.numel() for p in no_decay_params)
    print(f"\n  Optimizer: AdamW (fused={device.type == 'cuda'})")
    print(f"    Params with weight decay:    {n_decay/1e6:.1f}M")
    print(f"    Params without weight decay:  {n_nodecay/1e6:.1f}M")

    # ── Resume (must run before torch.compile so state-dict keys match) ──
    resume_step = 0
    resume_tokens = 0
    resume_best_val = float("inf")
    resume_path = _resolve_resume_path(config)
    if resume_path is not None:
        print(f"\n  ▶ Resuming from {resume_path}")
        ckpt = load_checkpoint(str(resume_path), model, optimizer)
        resume_step = ckpt.get("step", 0)
        resume_tokens = ckpt.get("metrics", {}).get(
            "tokens_processed", resume_step * config.tokens_per_step
        )
        resume_best_val = ckpt.get("metrics", {}).get(
            "best_val_loss", float("inf")
        )

    # Optional: torch.compile for speedup (after resume so loading is clean)
    if config.compile_model and hasattr(torch, "compile"):
        print("  Compiling model with torch.compile...")
        model = torch.compile(model)
    
    # ── Mixed Precision ─────────────────────────────────────────
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=config.torch_dtype)
        if device.type == "cuda"
        else nullcontext()
    )
    # GradScaler only needed for fp16, not bf16
    use_scaler = config.dtype == "float16" and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_scaler)
    
    # ── Data ────────────────────────────────────────────────────
    print("\n  Loading data...")
    train_loader, val_loader = create_dataloaders(config)
    train_iter = iter(train_loader)
    
    # ── Logging ─────────────────────────────────────────────────
    routing_logger = RoutingLogger(
        log_dir=os.path.join(config.log_dir, config.run_name),
        enabled=False,  # Enable when MoE layers exist
    )
    
    if config.use_wandb:
        try:
            import wandb
            wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.run_name,
                config={
                    "model": vars(model_config),
                    "training": {
                        "lr": config.optimizer.lr,
                        "batch_size": config.micro_batch_size,
                        "grad_accum": config.gradient_accumulation_steps,
                        "total_tokens": config.total_tokens,
                        "max_steps": config.max_steps,
                        "dtype": config.dtype,
                    },
                },
            )
        except ImportError:
            print("  ⚠️  wandb not installed. Logging to console only.")
            config.use_wandb = False
    
    # ── Training Loop ───────────────────────────────────────────
    print(f"\n{'='*60}")
    if resume_step > 0:
        remaining = max(config.max_steps - resume_step, 0)
        print(f"  Resuming training: step {resume_step:,} → {config.max_steps:,} "
              f"({remaining:,} remaining)")
    else:
        print(f"  Starting training: {config.max_steps:,} steps")
    print(f"{'='*60}\n")

    model.train()
    global_step = resume_step
    tokens_processed = resume_tokens
    best_val_loss = resume_best_val

    # Metrics accumulators (reset every log_interval)
    accum_loss = 0.0
    accum_tokens = 0
    step_start_time = time.time()
    train_start_time = step_start_time

    # Reset CUDA peak-memory stats so the per-interval gpu/memory_peak_gb
    # metric reflects only what happened since the previous log.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    
    while global_step < config.max_steps:
        
        # ── Gradient Accumulation Loop ──────────────────────────
        optimizer.zero_grad(set_to_none=True)
        micro_loss_sum = 0.0
        
        for micro_step in range(config.gradient_accumulation_steps):
            # Get next batch (restart iterator if exhausted)
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            # Forward pass
            with amp_ctx:
                out = model(input_ids, labels=labels)
                loss = out["loss"]
                # Scale loss by accumulation steps
                scaled_loss = loss / config.gradient_accumulation_steps
            
            # Backward pass
            scaler.scale(scaled_loss).backward()
            micro_loss_sum += loss.item()
        
        # ── Optimizer Step ──────────────────────────────────────
        # Gradient clipping (unscale first if using scaler)
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.optimizer.grad_clip
        )
        
        # Update LR
        lr = get_lr(global_step, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        
        # Step optimizer
        scaler.step(optimizer)
        scaler.update()
        
        # ── Bookkeeping ─────────────────────────────────────────
        global_step += 1
        step_tokens = config.tokens_per_step
        tokens_processed += step_tokens
        avg_loss = micro_loss_sum / config.gradient_accumulation_steps
        accum_loss += avg_loss
        accum_tokens += step_tokens
        
        # ── Logging ─────────────────────────────────────────────
        if global_step % config.log_interval == 0:
            now = time.time()
            elapsed = now - step_start_time
            steps_per_sec = config.log_interval / elapsed
            tokens_per_sec = accum_tokens / elapsed
            seqs_per_sec = (
                config.log_interval
                * config.micro_batch_size
                * config.gradient_accumulation_steps
                / elapsed
            )
            step_time_ms = (elapsed / config.log_interval) * 1000
            avg_train_loss = accum_loss / config.log_interval

            # Perplexity
            train_ppl = math.exp(min(avg_train_loss, 20))

            # Progress + ETA
            progress = global_step / config.max_steps * 100
            tokens_b = tokens_processed / 1e9
            total_elapsed = now - train_start_time
            steps_remaining = max(config.max_steps - global_step, 0)
            eta_sec = steps_remaining / max(steps_per_sec, 1e-9)

            # Update/weight ratio (Karpathy): how big is each update relative
            # to the weights it's modifying? Healthy range ~1e-4 to 1e-3.
            grad_norm_val = (
                grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
            )
            param_norm_val = _global_param_norm(model)
            update_ratio = (
                lr * grad_norm_val / param_norm_val if param_norm_val > 0 else 0.0
            )

            print(
                f"  step {global_step:>6d}/{config.max_steps} "
                f"({progress:5.1f}%) | "
                f"loss {avg_train_loss:.4f} | "
                f"ppl {train_ppl:8.2f} | "
                f"lr {lr:.2e} | "
                f"grad_norm {grad_norm_val:.2f} | "
                f"{tokens_per_sec/1e3:.1f}K tok/s | "
                f"{tokens_b:.2f}B tokens | "
                f"ETA {_format_eta(eta_sec)}"
            )

            if config.use_wandb:
                import wandb
                log_dict = {
                    # Loss + LR
                    "train/loss": avg_train_loss,
                    "train/perplexity": train_ppl,
                    "train/learning_rate": lr,
                    # Gradient/weight health
                    "train/grad_norm": grad_norm_val,
                    "train/param_norm": param_norm_val,
                    "train/update_ratio": update_ratio,
                    # Throughput
                    "train/tokens_per_sec": tokens_per_sec,
                    "train/seqs_per_sec": seqs_per_sec,
                    "train/steps_per_sec": steps_per_sec,
                    "train/step_time_ms": step_time_ms,
                    # Progress / wall clock
                    "train/tokens_processed": tokens_processed,
                    "train/tokens_processed_b": tokens_b,
                    "train/step": global_step,
                    "train/progress_pct": progress,
                    "train/elapsed_hours": total_elapsed / 3600.0,
                    "train/eta_hours": eta_sec / 3600.0,
                }
                # if device.type == "cuda":
                #     log_dict.update({
                #         "gpu/memory_alloc_gb": torch.cuda.memory_allocated() / 1e9,
                #         "gpu/memory_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                #         "gpu/memory_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                #     })
                #     torch.cuda.reset_peak_memory_stats()
                wandb.log(log_dict, step=global_step)

            # Reset accumulators
            accum_loss = 0.0
            accum_tokens = 0
            step_start_time = time.time()
        
        # ── Evaluation ──────────────────────────────────────────
        if global_step % config.eval_interval == 0:
            print(f"\n  📊 Evaluating at step {global_step}...")
            eval_metrics = evaluate(model, val_loader, config, device, amp_ctx)

            improved = eval_metrics["val_loss"] < best_val_loss
            prev_best = best_val_loss
            if improved:
                best_val_loss = eval_metrics["val_loss"]

            print(
                f"  → val_loss: {eval_metrics['val_loss']:.4f} | "
                f"val_ppl: {eval_metrics['val_perplexity']:.2f}"
                + (f"  ⭐ new best (was {prev_best:.4f})" if improved else "")
            )

            if config.use_wandb:
                import wandb
                wandb.log({
                    "val/loss": eval_metrics["val_loss"],
                    "val/perplexity": eval_metrics["val_perplexity"],
                    "val/best_loss": best_val_loss,
                    "val/improved": int(improved),
                }, step=global_step)

            # Re-create val_loader (streaming iterator gets exhausted)
            val_loader = create_val_dataloader(config)

            # Reset timing after eval (so eval cost doesn't pollute tok/s)
            step_start_time = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

        # ── Checkpointing ───────────────────────────────────────
        if global_step % config.save_interval == 0:
            metrics = {
                "train_loss": avg_loss,
                "tokens_processed": tokens_processed,
                "best_val_loss": best_val_loss,
            }
            save_checkpoint(model, optimizer, global_step, config, metrics)
    
    # ── Final Evaluation & Save ─────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training complete! {tokens_processed/1e9:.1f}B tokens processed.")
    print(f"{'='*60}")
    
    print("\n  Running final evaluation...")
    val_loader = create_val_dataloader(config)
    final_metrics = evaluate(model, val_loader, config, device, amp_ctx)
    print(f"  → Final val_loss: {final_metrics['val_loss']:.4f}")
    print(f"  → Final val_ppl:  {final_metrics['val_perplexity']:.2f}")
    print(f"  → Best val_loss:  {best_val_loss:.4f}")
    
    # Save final checkpoint
    save_checkpoint(
        model, optimizer, global_step, config,
        {**final_metrics, "best_val_loss": best_val_loss, "tokens_processed": tokens_processed},
    )
    
    # Flush routing logs
    routing_logger.flush()
    
    if config.use_wandb:
        import wandb
        wandb.log({
            "final/val_loss": final_metrics["val_loss"],
            "final/val_perplexity": final_metrics["val_perplexity"],
            "final/best_val_loss": best_val_loss,
        })
        wandb.finish()
    
    print("\n  ✅ Done!")
    return model, final_metrics


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    train()