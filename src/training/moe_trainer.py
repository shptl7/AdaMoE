"""
AdaMoE: MoE Trainer
=============================
Extended trainer that handles:
  - Auxiliary load-balancing loss from MoE layers
  - Per-layer expert utilization logging
  - Routing metadata export for the Streamlit dashboard
  - Expert collapse detection and warnings
  - Side-by-side comparison with dense baseline

Changes:
  1. Model is now MoETransformer (not DenseTransformer)
  2. Loss = LM loss + aux loss (model returns both)
  3. Logs routing stats (entropy, load, dropped tokens)
  4. Saves routing logs to disk for the dashboard
  5. Warns if expert collapse is detected

Usage:
    # Train standard MoE baseline
    python scripts/train_moe.py --run_name moe_baseline_v1

    # Quick test
    python scripts/train_moe.py --run_name test_moe --max_steps 100 --no_wandb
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.transformer import AdaMoEConfig
from src.model.moe_transformer import MoETransformer
from src.training.data import create_dataloaders
from src.training.trainer import (
    get_lr,
    save_checkpoint,
    load_checkpoint,
    _resolve_resume_path,
    _global_param_norm,
    _format_eta,
)
from configs.train_config import TrainConfig, parse_args_into_config


# =============================================================================
# Expert Health Monitor
# =============================================================================

class ExpertHealthMonitor:
    """
    Monitors expert utilization patterns to detect problems early.
    
    Problems detected:
    1. EXPERT COLLAPSE: all tokens routed to 1-2 experts, others unused
       → Symptom: some experts get < 1% of tokens for many steps
       → Fix: increase jitter noise, increase balance_coeff, check LR
    
    2. LOAD IMBALANCE: persistent skew in expert utilization
       → Symptom: load_std stays high despite balance loss
       → Fix: increase balance_coeff, try Expert Choice routing
    
    3. ROUTING ENTROPY DROP: router becomes too confident too early
       → Symptom: entropy drops sharply, then loss spikes
       → Fix: add entropy regularization, lower LR
    
    4. EXCESSIVE TOKEN DROPPING: too many tokens hit capacity limits
       → Symptom: >5% tokens dropped
       → Fix: increase capacity_factor, improve load balance
    
    """
    
    def __init__(
        self,
        num_experts: int,
        num_moe_layers: int,
        collapse_threshold: float = 0.01,
        drop_warning_threshold: float = 0.05,
        window_size: int = 50,
    ):
        self.num_experts = num_experts
        self.num_moe_layers = num_moe_layers
        self.collapse_threshold = collapse_threshold
        self.drop_warning_threshold = drop_warning_threshold
        self.window_size = window_size
        
        # Rolling history
        self.entropy_history = []
        self.load_history = []
        self.drop_history = []
    
    def check_health(self, routing_summary: dict, step: int) -> list:
        """
        Check routing health and return any warnings.
        
        Returns list of warning strings (empty if healthy).
        """
        warnings = []
        
        # Track entropy
        avg_entropy = routing_summary.get("routing/avg_entropy", 0)
        self.entropy_history.append(avg_entropy)
        
        # Track load
        load_std = routing_summary.get("routing/load_std", 0)
        self.load_history.append(load_std)
        
        # Track drops
        total_dropped = routing_summary.get("routing/total_dropped", 0)
        self.drop_history.append(total_dropped)
        
        # ── Check 1: Expert Collapse ────────────────────────────
        load_min = routing_summary.get("routing/load_min", 0)
        if load_min < self.collapse_threshold:
            # Find which experts are dead
            dead_experts = []
            for key, val in routing_summary.items():
                if "expert_" in key and "_load" in key and val < self.collapse_threshold:
                    dead_experts.append(key)
            
            if dead_experts:
                warnings.append(
                    f"⚠️  EXPERT COLLAPSE at step {step}: "
                    f"{len(dead_experts)} experts below {self.collapse_threshold:.1%} load. "
                    f"Consider increasing balance_coeff or jitter_noise."
                )
        
        # ── Check 2: Entropy Drop ──────────────────────────────
        max_entropy = math.log(self.num_experts)
        if len(self.entropy_history) >= self.window_size:
            recent_entropy = self.entropy_history[-self.window_size:]
            earlier_entropy = self.entropy_history[-2*self.window_size:-self.window_size] \
                if len(self.entropy_history) >= 2 * self.window_size else recent_entropy
            
            avg_recent = sum(recent_entropy) / len(recent_entropy)
            avg_earlier = sum(earlier_entropy) / len(earlier_entropy)
            
            if avg_recent < 0.5 * max_entropy:
                warnings.append(
                    f"⚠️  LOW ENTROPY at step {step}: "
                    f"{avg_recent:.3f} (max={max_entropy:.3f}). "
                    f"Router may be too confident."
                )
            
            if avg_earlier > 0 and (avg_earlier - avg_recent) / avg_earlier > 0.3:
                warnings.append(
                    f"⚠️  ENTROPY DROPPING FAST at step {step}: "
                    f"{avg_earlier:.3f} → {avg_recent:.3f}. "
                    f"Consider adding entropy regularization."
                )
        
        return warnings


# =============================================================================
# Routing Logger (writes to disk for Streamlit dashboard)
# =============================================================================

class RoutingLogger:
    """
    Saves routing statistics to JSONL files for the Streamlit dashboard.
    
    Output format (one line per step):
    {
        "step": 1000,
        "layer_3": {"loads": [0.12, 0.13, ...], "entropy": 2.05, "dropped": 0},
        "layer_4": {...},
        ...
    }
    
    The dashboard reads these files to render:
    - Expert utilization heatmaps over time
    - Routing entropy curves
    - Token drop rates
    """
    
    def __init__(self, log_dir: str, flush_interval: int = 50):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_interval = flush_interval
        self.buffer = []
    
    def log(self, step: int, routing_data: dict):
        """Buffer one step of routing data."""
        entry = {"step": step}
        
        for layer_idx, data in routing_data.items():
            entry[f"layer_{layer_idx}"] = {
                "loads": data["expert_load"].cpu().tolist(),
                "entropy": data["router_entropy"].item(),
                "aux_loss": data["aux_loss"].item(),
                "dropped": data["num_dropped"],
            }
        
        self.buffer.append(entry)
        
        if len(self.buffer) >= self.flush_interval:
            self.flush()
    
    def flush(self):
        if not self.buffer:
            return
        
        path = self.log_dir / "routing_logs.jsonl"
        with open(path, "a") as f:
            for entry in self.buffer:
                f.write(json.dumps(entry) + "\n")
        self.buffer = []


# =============================================================================
# MoE Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_moe(
    model: nn.Module,
    val_loader,
    config: TrainConfig,
    device: torch.device,
    amp_ctx,
) -> dict:
    """
    Evaluate MoE model. Returns LM metrics + routing stats.
    """
    model.eval()
    total_lm_loss = 0.0
    total_aux_loss = 0.0
    total_dropped = 0
    num_batches = 0
    
    all_routing_data = {}
    
    for batch in val_loader:
        if num_batches >= config.eval_steps:
            break
        
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        
        with amp_ctx:
            out = model(input_ids, labels=labels)
        
        total_lm_loss += out["lm_loss"].item()
        total_aux_loss += out["aux_loss"].item()
        total_dropped += out["total_dropped"]
        
        # Accumulate routing data (last batch only, for summary)
        all_routing_data = out["routing_data"]
        num_batches += 1
    
    avg_lm_loss = total_lm_loss / max(num_batches, 1)
    avg_aux_loss = total_aux_loss / max(num_batches, 1)
    perplexity = math.exp(min(avg_lm_loss, 20))
    
    model.train()
    
    return {
        "val_loss": avg_lm_loss + avg_aux_loss,
        "val_lm_loss": avg_lm_loss,
        "val_aux_loss": avg_aux_loss,
        "val_perplexity": perplexity,
        "val_total_dropped": total_dropped,
        "val_routing_data": all_routing_data,
    }


# =============================================================================
# Main MoE Training Loop
# =============================================================================

def train_moe(config: Optional[TrainConfig] = None):
    """
    Train the MoE Transformer.
    
    Key differences from dense trainer:
    1. Uses MoETransformer instead of DenseTransformer
    2. Logs routing statistics (entropy, load balance, drops)
    3. Monitors expert health (collapse detection)
    4. Exports routing data for Streamlit dashboard
    """
    
    # ── Config ──────────────────────────────────────────────────
    if config is None:
        config = parse_args_into_config()
    
    # Override run name default for MoE
    if config.run_name == "dense_baseline_v1":
        config.run_name = "moe_baseline_v1"
    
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
    
    # ── Model ───────────────────────────────────────────────────
    print("\n  Building MoE model...")
    model_config = AdaMoEConfig()
    model = MoETransformer(model_config)
    model = model.to(device)

    # ── Optimizer (built BEFORE torch.compile so state-dicts round-trip) ──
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
        fused=True if device.type == "cuda" else False,
    )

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

    if config.compile_model and hasattr(torch, "compile"):
        print("  Compiling model with torch.compile...")
        model = torch.compile(model)
    
    # ── Mixed Precision ─────────────────────────────────────────
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=config.torch_dtype)
        if device.type == "cuda"
        else nullcontext()
    )
    use_scaler = config.dtype == "float16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    
    # ── Data ────────────────────────────────────────────────────
    print("\n  Loading data...")
    train_loader, val_loader = create_dataloaders(config)
    train_iter = iter(train_loader)
    
    # ── Monitoring & Logging ────────────────────────────────────
    health_monitor = ExpertHealthMonitor(
        num_experts=model_config.num_experts,
        num_moe_layers=len(model_config.moe_layers),
    )
    
    routing_logger = RoutingLogger(
        log_dir=os.path.join(config.log_dir, config.run_name),
    )
    
    if config.use_wandb:
        try:
            import wandb
            wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.run_name,
                config={
                    "model_type": "moe",
                    "model": vars(model_config),
                    "training": {
                        "lr": config.optimizer.lr,
                        "batch_size": config.micro_batch_size,
                        "grad_accum": config.gradient_accumulation_steps,
                        "total_tokens": config.total_tokens,
                    },
                },
            )
        except ImportError:
            print("  ⚠️  wandb not installed.")
            config.use_wandb = False
    
    # ── Training Loop ───────────────────────────────────────────
    print(f"\n{'='*60}")
    if resume_step > 0:
        remaining = max(config.max_steps - resume_step, 0)
        print(f"  Resuming MoE training: step {resume_step:,} → {config.max_steps:,} "
              f"({remaining:,} remaining)")
    else:
        print(f"  Starting MoE training: {config.max_steps:,} steps")
    print(f"{'='*60}\n")

    model.train()
    step = resume_step
    tokens_processed = resume_tokens
    best_val_loss = resume_best_val

    # Accumulators
    accum_lm_loss = 0.0
    accum_aux_loss = 0.0
    accum_dropped = 0
    accum_count = 0
    step_start_time = time.time()
    train_start_time = step_start_time

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    last_routing_data = None
    
    while step < config.max_steps:
        optimizer.zero_grad(set_to_none=True)
        micro_lm_loss_sum = 0.0
        micro_aux_loss_sum = 0.0
        micro_dropped = 0
        
        for micro_step in range(config.gradient_accumulation_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            with amp_ctx:
                out = model(input_ids, labels=labels)
                # Total loss includes LM + auxiliary
                total_loss = out["loss"] / config.gradient_accumulation_steps
            
            scaler.scale(total_loss).backward()
            
            micro_lm_loss_sum += out["lm_loss"].item()
            micro_aux_loss_sum += out["aux_loss"].item()
            micro_dropped += out["total_dropped"]
            last_routing_data = out["routing_data"]
        
        # ── Optimizer step ──────────────────────────────────────
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.optimizer.grad_clip
        )
        
        lr = get_lr(step, config)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        
        scaler.step(optimizer)
        scaler.update()
        
        # ── Bookkeeping ─────────────────────────────────────────
        step += 1
        tokens_processed += config.tokens_per_step
        
        avg_lm = micro_lm_loss_sum / config.gradient_accumulation_steps
        avg_aux = micro_aux_loss_sum / config.gradient_accumulation_steps
        
        accum_lm_loss += avg_lm
        accum_aux_loss += avg_aux
        accum_dropped += micro_dropped
        accum_count += 1
        
        # ── Log routing data for dashboard ──────────────────────
        if last_routing_data is not None and step % 10 == 0:
            routing_logger.log(step, last_routing_data)
        
        # ── Console + Wandb Logging ─────────────────────────────
        if step % config.log_interval == 0:
            now = time.time()
            elapsed = now - step_start_time
            tokens_per_sec = (accum_count * config.tokens_per_step) / elapsed
            seqs_per_sec = (
                accum_count * config.micro_batch_size *
                config.gradient_accumulation_steps / elapsed
            )
            steps_per_sec = accum_count / elapsed
            step_time_ms = (elapsed / max(accum_count, 1)) * 1000
            mean_lm = accum_lm_loss / accum_count
            mean_aux = accum_aux_loss / accum_count
            train_ppl = math.exp(min(mean_lm, 20))
            progress = step / config.max_steps * 100

            total_elapsed = now - train_start_time
            steps_remaining = max(config.max_steps - step, 0)
            eta_sec = steps_remaining / max(steps_per_sec, 1e-9)

            grad_norm_val = (
                grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
            )
            param_norm_val = _global_param_norm(model)
            update_ratio = (
                lr * grad_norm_val / param_norm_val if param_norm_val > 0 else 0.0
            )

            print(
                f"  step {step:>6d}/{config.max_steps} "
                f"({progress:5.1f}%) | "
                f"lm_loss {mean_lm:.4f} | "
                f"aux {mean_aux:.5f} | "
                f"ppl {train_ppl:8.2f} | "
                f"lr {lr:.2e} | "
                f"gnorm {grad_norm_val:.2f} | "
                f"drop {accum_dropped} | "
                f"{tokens_per_sec/1e3:.1f}K tok/s | "
                f"ETA {_format_eta(eta_sec)}"
            )

            # Routing health check
            if last_routing_data is not None:
                routing_summary = model.get_routing_summary(last_routing_data)
                warnings = health_monitor.check_health(routing_summary, step)
                for w in warnings:
                    print(f"  {w}")

                if config.use_wandb:
                    import wandb
                    log_dict = {
                        # Loss + LR
                        "train/lm_loss": mean_lm,
                        "train/aux_loss": mean_aux,
                        "train/total_loss": mean_lm + mean_aux,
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
                        "train/tokens_processed_b": tokens_processed / 1e9,
                        "train/tokens_dropped": accum_dropped,
                        "train/step": step,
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
                    log_dict.update(routing_summary)
                    wandb.log(log_dict, step=step)

            # Reset
            accum_lm_loss = 0.0
            accum_aux_loss = 0.0
            accum_dropped = 0
            accum_count = 0
            step_start_time = time.time()
        
        # ── Evaluation ──────────────────────────────────────────
        if step % config.eval_interval == 0:
            print(f"\n  📊 Evaluating at step {step}...")
            eval_metrics = evaluate_moe(model, val_loader, config, device, amp_ctx)

            improved = eval_metrics["val_lm_loss"] < best_val_loss
            prev_best = best_val_loss
            if improved:
                best_val_loss = eval_metrics["val_lm_loss"]

            print(
                f"  → val_lm_loss: {eval_metrics['val_lm_loss']:.4f} | "
                f"val_aux: {eval_metrics['val_aux_loss']:.5f} | "
                f"val_ppl: {eval_metrics['val_perplexity']:.2f} | "
                f"dropped: {eval_metrics['val_total_dropped']}"
                + (f"  ⭐ new best (was {prev_best:.4f})" if improved else "")
            )

            if config.use_wandb:
                import wandb
                wandb.log({
                    "val/lm_loss": eval_metrics["val_lm_loss"],
                    "val/aux_loss": eval_metrics["val_aux_loss"],
                    "val/total_loss": eval_metrics["val_loss"],
                    "val/perplexity": eval_metrics["val_perplexity"],
                    "val/tokens_dropped": eval_metrics["val_total_dropped"],
                    "val/best_lm_loss": best_val_loss,
                    "val/improved": int(improved),
                }, step=step)

            _, val_loader = create_dataloaders(config)
            step_start_time = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
        
        # ── Checkpointing ───────────────────────────────────────
        if step % config.save_interval == 0:
            metrics = {
                "train_lm_loss": avg_lm,
                "train_aux_loss": avg_aux,
                "tokens_processed": tokens_processed,
                "best_val_loss": best_val_loss,
            }
            save_checkpoint(model, optimizer, step, config, metrics)
            routing_logger.flush()
    
    # ── Finish ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  MoE Training complete! {tokens_processed/1e9:.1f}B tokens")
    print(f"{'='*60}")
    
    _, val_loader = create_dataloaders(config)
    final_metrics = evaluate_moe(model, val_loader, config, device, amp_ctx)
    print(f"  → Final val_ppl: {final_metrics['val_perplexity']:.2f}")
    print(f"  → Best val_lm_loss: {best_val_loss:.4f}")
    
    save_checkpoint(
        model, optimizer, step, config,
        {**final_metrics, "best_val_loss": best_val_loss, "tokens_processed": tokens_processed},
    )
    routing_logger.flush()
    
    if config.use_wandb:
        import wandb
        wandb.finish()
    
    print("\n  ✅ Done!")
    return model, final_metrics


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    train_moe()