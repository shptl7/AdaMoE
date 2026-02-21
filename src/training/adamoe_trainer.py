"""
AdaMoE: Adaptive MoE Trainer
======================================
Training loop for the AdaMoE model with criticality estimation.

Key additions:
    1. Calls model.update_criticality_with_routing() after each backward pass
    2. Logs criticality scores and super expert counts
    3. Exports criticality data for the Streamlit dashboard
    4. Supports running the full ablation table from a single script
    5. Expert pruning robustness test after training

Usage:
    # Full AdaMoE training
    python scripts/train_adamoe.py --run_name adamoe_full_v1

    # Specific ablation variant
    python scripts/train_adamoe.py --run_name adamoe_no_dropout --variant no_dropout

    # Run ALL ablation variants
    python scripts/run_ablations.py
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
from src.model.adamoe_transformer import (
    AdaMoETransformer,
    AdaMoEHyperparams,
    create_adamoe_model,
)
from src.training.data import create_dataloaders
from src.training.trainer import (
    get_lr,
    save_checkpoint,
    load_checkpoint,
    _resolve_resume_path,
    _global_param_norm,
    _format_eta,
)
from src.training.moe_trainer import (
    ExpertHealthMonitor,
    RoutingLogger,
    evaluate_moe,
)
from configs.train_config import TrainConfig, parse_args_into_config


# =============================================================================
# Criticality Logger (for dashboard)
# =============================================================================

class CriticalityLogger:
    """
    Logs criticality data to disk for the Streamlit dashboard.
    
    Captures per-step:
    - Criticality scores per expert per layer
    - Super expert masks
    - Gradient magnitudes
    - Adaptive capacity allocations
    
    Output format (JSONL):
    {
        "step": 1000,
        "layer_3": {
            "criticality": [0.1, 0.9, 0.2, ...],
            "is_super": [false, true, false, ...],
            "grad_norms": [0.5, 2.1, 0.3, ...],
            "capacities": [80, 104, 72, ...]
        },
        ...
    }
    """
    
    def __init__(self, log_dir: str, flush_interval: int = 50):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_interval = flush_interval
        self.buffer = []
    
    def log(self, step: int, routing_data: dict):
        entry = {"step": step}
        
        for layer_idx, data in routing_data.items():
            layer_entry = {}
            
            if "criticality_scores" in data and data["criticality_scores"] is not None:
                layer_entry["criticality"] = data["criticality_scores"].tolist()
            
            if "is_super_expert" in data and data["is_super_expert"] is not None:
                layer_entry["is_super"] = data["is_super_expert"].tolist()
            
            if "gradient_magnitudes" in data and data["gradient_magnitudes"] is not None:
                layer_entry["grad_norms"] = data["gradient_magnitudes"].tolist()
            
            if "adaptive_capacities" in data and data["adaptive_capacities"] is not None:
                layer_entry["capacities"] = data["adaptive_capacities"].tolist()
            
            if "expert_dropout_mask" in data and data["expert_dropout_mask"] is not None:
                layer_entry["dropout_mask"] = data["expert_dropout_mask"].tolist()
            
            entry[f"layer_{layer_idx}"] = layer_entry
        
        self.buffer.append(entry)
        if len(self.buffer) >= self.flush_interval:
            self.flush()
    
    def flush(self):
        if not self.buffer:
            return
        path = self.log_dir / "criticality_logs.jsonl"
        with open(path, "a") as f:
            for entry in self.buffer:
                f.write(json.dumps(entry) + "\n")
        self.buffer = []


# =============================================================================
# Expert Pruning Robustness Test
# =============================================================================

@torch.no_grad()
def evaluate_pruning_robustness(
    model: AdaMoETransformer,
    val_loader,
    config: TrainConfig,
    device: torch.device,
    amp_ctx,
    max_prune: int = 4,
) -> dict:
    """
    Test how robust the model is to expert pruning.
    
    For each N in [0, 1, 2, ..., max_prune]:
        1. Zero out the N least-critical experts per layer
        2. Evaluate perplexity
        3. Restore experts
    
    Returns:
        {"prune_0": ppl, "prune_1": ppl, ...}
    
    The key hypothesis: AdaMoE should degrade more gracefully than
    standard MoE because it has developed intentional redundancy
    through expert dropout regularization.
    """
    model.eval()
    results = {}
    
    # Get criticality rankings
    snapshots = model.get_criticality_snapshots()
    
    # Save original expert weights
    original_states = {}
    for layer in model.layers:
        if layer.is_moe:
            for e, expert in enumerate(layer.ffn.experts.experts):
                key = f"{layer.layer_idx}_{e}"
                original_states[key] = {
                    name: param.clone()
                    for name, param in expert.named_parameters()
                }
    
    for n_prune in range(max_prune + 1):
        # Zero out the n_prune least critical experts per MoE layer
        if n_prune > 0:
            for layer in model.layers:
                if not layer.is_moe:
                    continue
                
                snap = snapshots[layer.layer_idx]
                crit = snap.criticality_scores
                
                # Sort by criticality ascending (least critical first)
                _, sort_idx = crit.sort()
                prune_indices = sort_idx[:n_prune].tolist()
                
                for e in prune_indices:
                    expert = layer.ffn.experts.experts[e]
                    for param in expert.parameters():
                        param.zero_()
        
        # Evaluate
        _, eval_loader = create_dataloaders(config)
        metrics = evaluate_moe(model, eval_loader, config, device, amp_ctx)
        results[f"prune_{n_prune}"] = metrics["val_perplexity"]
        
        print(f"    Prune {n_prune} experts/layer → ppl: {metrics['val_perplexity']:.2f}")
        
        # Restore original weights
        for layer in model.layers:
            if layer.is_moe:
                for e, expert in enumerate(layer.ffn.experts.experts):
                    key = f"{layer.layer_idx}_{e}"
                    for name, param in expert.named_parameters():
                        param.copy_(original_states[key][name])
    
    model.train()
    return results


# =============================================================================
# Main AdaMoE Training Loop
# =============================================================================

def train_adamoe(
    config: Optional[TrainConfig] = None,
    variant: str = "full",
    delta: Optional[float] = None,
) -> tuple:
    """
    Train the AdaMoE model.
    """
    
    # ── Config ──────────────────────────────────────────────────
    if config is None:
        config = parse_args_into_config()
    
    if config.run_name in ["dense_baseline_v1", "moe_baseline_v1"]:
        config.run_name = f"adamoe_{variant}_v1"
    
    config.print_summary()
    print(f"  AdaMoE variant: {variant}")
    
    # ── Setup ───────────────────────────────────────────────────
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
    
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    
    # ── Model ───────────────────────────────────────────────────
    print(f"\n  Building AdaMoE model (variant={variant})...")
    model_config = AdaMoEConfig()
    model = create_adamoe_model(model_config, variant=variant, delta=delta)
    model = model.to(device)

    # ── Optimizer (built BEFORE torch.compile so state-dicts round-trip) ──
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.optimizer.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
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
        print("  Compiling model...")
        model = torch.compile(model)
    
    # ── Precision ───────────────────────────────────────────────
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
    
    # ── Logging ─────────────────────────────────────────────────
    log_base = os.path.join(config.log_dir, config.run_name)
    
    health_monitor = ExpertHealthMonitor(
        num_experts=model_config.num_experts,
        num_moe_layers=len(model_config.moe_layers),
    )
    routing_logger = RoutingLogger(log_dir=log_base)
    criticality_logger = CriticalityLogger(log_dir=log_base)
    
    if config.use_wandb:
        try:
            import wandb
            wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.run_name,
                config={
                    "model_type": "adamoe",
                    "variant": variant,
                    "model": vars(model_config),
                    "hyperparams": vars(model.hyperparams),
                    "training": {
                        "lr": config.optimizer.lr,
                        "total_tokens": config.total_tokens,
                    },
                },
                tags=["adamoe", variant],
            )
        except ImportError:
            config.use_wandb = False
    
    # ── Training Loop ───────────────────────────────────────────
    print(f"\n{'='*60}")
    if resume_step > 0:
        remaining = max(config.max_steps - resume_step, 0)
        print(f"  Resuming AdaMoE training ({variant}): "
              f"step {resume_step:,} → {config.max_steps:,} "
              f"({remaining:,} remaining)")
    else:
        print(f"  Starting AdaMoE training ({variant}): {config.max_steps:,} steps")
    print(f"{'='*60}\n")

    model.train()
    step = resume_step
    tokens_processed = resume_tokens
    best_val_loss = resume_best_val

    accum_lm = 0.0
    accum_aux = 0.0
    accum_dropped = 0
    accum_count = 0
    step_t0 = time.time()
    train_start_time = step_t0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    last_routing_data = None
    
    while step < config.max_steps:
        optimizer.zero_grad(set_to_none=True)
        micro_lm = 0.0
        micro_aux = 0.0
        micro_drop = 0
        
        for _ in range(config.gradient_accumulation_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            with amp_ctx:
                out = model(input_ids, labels=labels)
                total_loss = out["loss"] / config.gradient_accumulation_steps
            
            scaler.scale(total_loss).backward()
            
            # ════════════════════════════════════════════════════
            # THE KEY ADDITION: update criticality after backward
            # ════════════════════════════════════════════════════
            model.update_criticality_with_routing(out["routing_data"])
            
            micro_lm += out["lm_loss"].item()
            micro_aux += out["aux_loss"].item()
            micro_drop += out["total_dropped"]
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
        
        avg_lm = micro_lm / config.gradient_accumulation_steps
        avg_aux = micro_aux / config.gradient_accumulation_steps
        accum_lm += avg_lm
        accum_aux += avg_aux
        accum_dropped += micro_drop
        accum_count += 1
        
        # Log routing + criticality data for dashboard
        if last_routing_data is not None and step % 10 == 0:
            routing_logger.log(step, last_routing_data)
            criticality_logger.log(step, last_routing_data)
        
        # ── Console Logging ─────────────────────────────────────
        if step % config.log_interval == 0:
            now = time.time()
            elapsed = now - step_t0
            tok_per_sec = (accum_count * config.tokens_per_step) / elapsed
            seqs_per_sec = (
                accum_count * config.micro_batch_size *
                config.gradient_accumulation_steps / elapsed
            )
            steps_per_sec = accum_count / elapsed
            step_time_ms = (elapsed / max(accum_count, 1)) * 1000
            mean_lm = accum_lm / accum_count
            mean_aux = accum_aux / accum_count
            ppl = math.exp(min(mean_lm, 20))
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

            # Count super experts
            n_super = 0
            if last_routing_data:
                for data in last_routing_data.values():
                    if data.get("is_super_expert") is not None:
                        n_super += data["is_super_expert"].sum().item()

            print(
                f"  step {step:>6d}/{config.max_steps} "
                f"({progress:5.1f}%) | "
                f"lm {mean_lm:.4f} | "
                f"aux {mean_aux:.5f} | "
                f"ppl {ppl:8.2f} | "
                f"lr {lr:.2e} | "
                f"gnorm {grad_norm_val:.2f} | "
                f"⭐{int(n_super)} | "
                f"drop {accum_dropped} | "
                f"{tok_per_sec/1e3:.1f}K t/s | "
                f"ETA {_format_eta(eta_sec)}"
            )

            # Health check
            if last_routing_data:
                summary = model.get_routing_summary(last_routing_data)
                for w in health_monitor.check_health(summary, step):
                    print(f"  {w}")

                if config.use_wandb:
                    import wandb
                    log_dict = {
                        # Loss + LR
                        "train/lm_loss": mean_lm,
                        "train/aux_loss": mean_aux,
                        "train/total_loss": mean_lm + mean_aux,
                        "train/perplexity": ppl,
                        "train/learning_rate": lr,
                        # Gradient/weight health
                        "train/grad_norm": grad_norm_val,
                        "train/param_norm": param_norm_val,
                        "train/update_ratio": update_ratio,
                        # Throughput
                        "train/tokens_per_sec": tok_per_sec,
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
                        # AdaMoE-specific
                        "train/super_experts": n_super,
                    }
                    # if device.type == "cuda":
                    #     log_dict.update({
                    #         "gpu/memory_alloc_gb": torch.cuda.memory_allocated() / 1e9,
                    #         "gpu/memory_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                    #         "gpu/memory_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                    #     })
                    #     torch.cuda.reset_peak_memory_stats()
                    log_dict.update(summary)
                    wandb.log(log_dict, step=step)

            accum_lm = accum_aux = 0.0
            accum_dropped = accum_count = 0
            step_t0 = time.time()
        
        # ── Evaluation ──────────────────────────────────────────
        if step % config.eval_interval == 0:
            print(f"\n  📊 Eval at step {step}...")
            eval_m = evaluate_moe(model, val_loader, config, device, amp_ctx)

            improved = eval_m["val_lm_loss"] < best_val_loss
            prev_best = best_val_loss
            if improved:
                best_val_loss = eval_m["val_lm_loss"]

            print(
                f"  → val_lm: {eval_m['val_lm_loss']:.4f} | "
                f"val_ppl: {eval_m['val_perplexity']:.2f}"
                + (f"  ⭐ new best (was {prev_best:.4f})" if improved else "")
            )

            if config.use_wandb:
                import wandb
                wandb.log({
                    "val/lm_loss": eval_m["val_lm_loss"],
                    "val/aux_loss": eval_m["val_aux_loss"],
                    "val/total_loss": eval_m["val_loss"],
                    "val/perplexity": eval_m["val_perplexity"],
                    "val/tokens_dropped": eval_m["val_total_dropped"],
                    "val/best_lm_loss": best_val_loss,
                    "val/improved": int(improved),
                }, step=step)

            _, val_loader = create_dataloaders(config)
            step_t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

        # ── Checkpoint ──────────────────────────────────────────
        if step % config.save_interval == 0:
            save_checkpoint(model, optimizer, step, config, {
                "train_lm_loss": avg_lm,
                "train_aux_loss": avg_aux,
                "tokens_processed": tokens_processed,
                "best_val_loss": best_val_loss,
                "variant": variant,
            })
            routing_logger.flush()
            criticality_logger.flush()
    
    # ── Final evaluation ────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training complete! {tokens_processed/1e9:.1f}B tokens")
    print(f"{'='*60}")
    
    _, val_loader = create_dataloaders(config)
    final_m = evaluate_moe(model, val_loader, config, device, amp_ctx)
    print(f"  → Final val_ppl: {final_m['val_perplexity']:.2f}")
    print(f"  → Best val_loss: {best_val_loss:.4f}")
    
    # ── Expert pruning robustness test ──────────────────────────
    print(f"\n  🔬 Expert pruning robustness test:")
    _, prune_loader = create_dataloaders(config)
    prune_results = evaluate_pruning_robustness(
        model, prune_loader, config, device, amp_ctx, max_prune=4
    )
    
    if config.use_wandb:
        import wandb
        for k, v in prune_results.items():
            wandb.log({f"pruning/{k}_ppl": v})
        wandb.log({
            "final/val_ppl": final_m["val_perplexity"],
            "final/best_val_loss": best_val_loss,
        })
        wandb.finish()
    
    # Save final
    save_checkpoint(model, optimizer, step, config, {
        **final_m,
        "prune_results": prune_results,
        "variant": variant,
        "best_val_loss": best_val_loss,
        "tokens_processed": tokens_processed,
    })
    routing_logger.flush()
    criticality_logger.flush()
    
    # Save pruning results
    prune_path = Path(config.log_dir) / config.run_name / "prune_results.json"
    with open(prune_path, "w") as f:
        json.dump(prune_results, f, indent=2)
    
    print(f"\n  ✅ Done! Variant: {variant}")
    return model, {**final_m, "prune_results": prune_results}


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="full",
                        choices=["full", "no_bias", "no_capacity",
                                 "no_loss", "no_dropout", "crit_only", "baseline",
                                 "uniform_drop"])
    args, remaining = parser.parse_known_args()
    
    # Pass remaining args to config parser
    sys.argv = [sys.argv[0]] + remaining
    config = parse_args_into_config()
    
    train_adamoe(config, variant=args.variant)