"""
AdaMoE: Evaluation Harness
=====================================
Unified evaluation across all model variants:
  - Perplexity on validation set
  - Downstream tasks via lm-eval-harness
  - Expert pruning robustness curves
  - Routing efficiency metrics

This runs against saved checkpoints, so you can evaluate
after training without re-training.

Usage:
    # Evaluate a single checkpoint
    python scripts/evaluate.py --checkpoint checkpoints/adamoe_full_v1/latest.pt

    # Compare all variants
    python scripts/evaluate.py --compare_dir checkpoints/

    # Quick eval (skip downstream tasks)
    python scripts/evaluate.py --checkpoint path/to/ckpt --skip_downstream
"""

import sys
import json
import math
import time
from pathlib import Path
from contextlib import nullcontext
from typing import Optional, Dict, List
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.transformer import AdaMoEConfig, DenseTransformer
from src.model.moe_transformer import MoETransformer
from src.model.adamoe_transformer import AdaMoETransformer, create_adamoe_model
from src.training.data import create_dataloaders
from configs.train_config import TrainConfig


@dataclass
class EvalResults:
    """Complete evaluation results for one model."""
    model_name: str
    variant: str = "unknown"
    
    # Perplexity
    val_perplexity: float = 0.0
    val_loss: float = 0.0
    
    # Downstream tasks
    downstream: Dict[str, float] = field(default_factory=dict)
    downstream_avg: float = 0.0
    
    # Pruning robustness
    prune_perplexities: Dict[int, float] = field(default_factory=dict)
    prune_degradation_at_2: float = 0.0  # % ppl increase when pruning 2 experts
    
    # Routing efficiency
    avg_entropy: float = 0.0
    load_std: float = 0.0
    total_dropped_pct: float = 0.0
    num_super_experts: int = 0
    
    # Model stats
    total_params_m: float = 0.0
    active_params_m: float = 0.0
    
    # Timing
    eval_time_sec: float = 0.0
    
    def to_dict(self):
        return asdict(self)


# =============================================================================
# Perplexity Evaluation
# =============================================================================

@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    config: TrainConfig,
    device: torch.device,
    amp_ctx,
    max_batches: int = 200,
) -> dict:
    """
    Compute perplexity on validation set.
    
    Uses more batches than training eval for a stable estimate.
    Reports both token-level and sequence-level perplexity.
    """
    model.eval()
    _, val_loader = create_dataloaders(config)
    
    total_loss = 0.0
    total_tokens = 0
    total_aux_loss = 0.0
    total_dropped = 0
    num_batches = 0
    
    # Routing stats accumulators
    all_entropies = []
    all_load_stds = []
    
    for batch in val_loader:
        if num_batches >= max_batches:
            break
        
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        
        with amp_ctx:
            out = model(input_ids, labels=labels)
        
        # Handle both dense and MoE outputs
        if "lm_loss" in out:
            lm_loss = out["lm_loss"].item()
        else:
            lm_loss = out["loss"].item()
        
        batch_tokens = (labels[:, 1:] != -100).sum().item()
        total_loss += lm_loss * batch_tokens
        total_tokens += batch_tokens
        
        if "aux_loss" in out:
            total_aux_loss += out["aux_loss"].item()
        if "total_dropped" in out:
            total_dropped += out["total_dropped"]
        
        # Routing stats
        if "routing_data" in out and out["routing_data"]:
            for layer_data in out["routing_data"].values():
                if "router_entropy" in layer_data:
                    all_entropies.append(layer_data["router_entropy"].item())
        
        num_batches += 1
    
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 20))
    
    total_eval_tokens = num_batches * config.micro_batch_size * config.data.max_seq_len
    dropped_pct = total_dropped / max(total_eval_tokens, 1) * 100
    
    return {
        "val_loss": avg_loss,
        "val_perplexity": perplexity,
        "val_aux_loss": total_aux_loss / max(num_batches, 1),
        "avg_entropy": sum(all_entropies) / max(len(all_entropies), 1),
        "dropped_pct": dropped_pct,
        "num_batches": num_batches,
        "total_tokens": total_tokens,
    }


# =============================================================================
# Downstream Task Evaluation (via lm-eval-harness)
# =============================================================================

def evaluate_downstream(
    model: nn.Module,
    config: AdaMoEConfig,
    device: torch.device,
    tasks: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Evaluate on downstream tasks using EleutherAI's lm-eval-harness.
    
    Tasks:
        - hellaswag: commonsense reasoning (sentence completion)
        - arc_easy: science QA (easy)
        - arc_challenge: science QA (hard)
        - piqa: physical intuition
        - winogrande: coreference resolution
    
    These are standard benchmarks for small LMs. They test different
    capabilities and give a multi-faceted view of model quality.
    
    Note: Requires `pip install lm-eval`. If not installed, returns empty.
    """
    if tasks is None:
        tasks = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
    
    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        print("  ⚠️  lm-eval not installed. Skipping downstream evaluation.")
        print("     Install with: pip install lm-eval")
        return {}
    
    # lm-eval-harness expects a specific model interface.
    # We wrap our model in a compatible adapter.
    # For simplicity, we save to a temp dir and load as HF-compatible.
    # Alternative: implement the LM interface directly.
    
    print("  Running downstream evaluation via lm-eval-harness...")
    print(f"  Tasks: {tasks}")
    
    # Wrap model in a simple evaluation adapter
    wrapper = AdaMoEEvalWrapper(model, config, device)
    
    results = {}
    for task in tasks:
        try:
            task_results = evaluator.simple_evaluate(
                model=wrapper,
                tasks=[task],
                batch_size=8,
                device=str(device),
                num_fewshot=0,  # zero-shot
            )
            
            # Extract accuracy
            if task in task_results["results"]:
                task_data = task_results["results"][task]
                # lm-eval uses "acc" or "acc_norm" depending on task
                acc = task_data.get("acc_norm,none", 
                      task_data.get("acc,none", 0))
                results[task] = round(acc * 100, 2)  # as percentage
                print(f"    {task}: {results[task]:.1f}%")
        except Exception as e:
            print(f"    {task}: FAILED ({e})")
            results[task] = 0.0
    
    return results


class AdaMoEEvalWrapper:
    """
    Minimal wrapper to make our model compatible with lm-eval-harness.
    
    lm-eval expects methods like loglikelihood(), generate(), etc.
    We implement the minimum needed for multiple-choice benchmarks.
    """
    
    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self._tokenizer = None
    
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                "EleutherAI/gpt-neox-20b",
                trust_remote_code=True,
            )
        return self._tokenizer
    
    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id
    
    @property 
    def max_length(self):
        return self.config.max_seq_len
    
    def loglikelihood(self, requests):
        """Compute log-likelihood for each (context, continuation) pair."""
        results = []
        self.model.eval()
        
        with torch.no_grad():
            for context, continuation in requests:
                ctx_ids = self.tokenizer.encode(context, add_special_tokens=False)
                cont_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
                
                input_ids = (ctx_ids + cont_ids)[-self.config.max_seq_len:]
                input_tensor = torch.tensor([input_ids], device=self.device)
                
                out = self.model(input_tensor)
                logits = out["logits"][0]  # (seq_len, vocab)
                
                # Compute log prob of continuation tokens
                cont_start = len(input_ids) - len(cont_ids)
                log_probs = F.log_softmax(logits, dim=-1)
                
                total_ll = 0.0
                for i, token_id in enumerate(cont_ids):
                    pos = cont_start + i - 1  # -1 because we predict next token
                    if 0 <= pos < len(input_ids) - 1:
                        total_ll += log_probs[pos, token_id].item()
                
                is_greedy = True  # simplified
                results.append((total_ll, is_greedy))
        
        return results
    
    def loglikelihood_rolling(self, requests):
        raise NotImplementedError
    
    def generate_until(self, requests):
        raise NotImplementedError


# =============================================================================
# Routing Efficiency Analysis
# =============================================================================

@torch.no_grad()
def evaluate_routing_efficiency(
    model: nn.Module,
    config: TrainConfig,
    device: torch.device,
    amp_ctx,
    max_batches: int = 100,
) -> dict:
    """
    Analyze routing patterns in detail.
    
    Returns:
        - Per-layer entropy
        - Per-layer load distribution
        - Token drop rates
        - Expert co-activation patterns
        - Super expert statistics 
    """
    model.eval()
    _, val_loader = create_dataloaders(config)
    
    # Accumulators
    layer_entropies = {}     # layer_idx → [entropy values]
    layer_loads = {}         # layer_idx → [load tensors]
    layer_drops = {}         # layer_idx → total drops
    coactivation = {}        # layer_idx → (num_experts, num_experts) co-occurrence
    
    num_experts = model.config.num_experts if hasattr(model, 'config') else 8
    
    for batch_idx, batch in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        
        with amp_ctx:
            out = model(input_ids, labels=labels)
        
        if "routing_data" not in out or not out["routing_data"]:
            continue
        
        for layer_idx, data in out["routing_data"].items():
            # Initialize accumulators
            if layer_idx not in layer_entropies:
                layer_entropies[layer_idx] = []
                layer_loads[layer_idx] = []
                layer_drops[layer_idx] = 0
                coactivation[layer_idx] = torch.zeros(num_experts, num_experts)
            
            layer_entropies[layer_idx].append(data["router_entropy"].item())
            layer_loads[layer_idx].append(data["expert_load"].cpu())
            layer_drops[layer_idx] += data["num_dropped"]
    
    # Aggregate
    results = {"per_layer": {}}
    all_entropies = []
    all_load_stds = []
    
    for layer_idx in sorted(layer_entropies.keys()):
        entropies = layer_entropies[layer_idx]
        loads = torch.stack(layer_loads[layer_idx])  # (num_batches, num_experts)
        
        avg_entropy = sum(entropies) / len(entropies)
        avg_load = loads.mean(dim=0)  # (num_experts,)
        load_std = loads.std(dim=0).mean().item()
        
        all_entropies.append(avg_entropy)
        all_load_stds.append(load_std)
        
        results["per_layer"][layer_idx] = {
            "avg_entropy": avg_entropy,
            "max_entropy": math.log(num_experts),
            "entropy_ratio": avg_entropy / math.log(num_experts),
            "avg_load": avg_load.tolist(),
            "load_std": load_std,
            "total_dropped": layer_drops[layer_idx],
            "load_gini": _gini_coefficient(avg_load).item(),
        }
    
    results["summary"] = {
        "avg_entropy": sum(all_entropies) / max(len(all_entropies), 1),
        "avg_load_std": sum(all_load_stds) / max(len(all_load_stds), 1),
    }
    
    return results


def _gini_coefficient(x: torch.Tensor) -> torch.Tensor:
    """
    Compute Gini coefficient of load distribution.
    0 = perfectly uniform, 1 = all load on one expert.
    Good for quantifying how imbalanced the routing is.
    """
    x = x.float()
    x = x / x.sum()
    n = x.shape[0]
    sorted_x, _ = x.sort()
    index = torch.arange(1, n + 1, dtype=torch.float32, device=x.device)
    return (2 * (index * sorted_x).sum() / (n * sorted_x.sum())) - (n + 1) / n


# =============================================================================
# Expert Pruning Robustness (Full Version)
# =============================================================================

@torch.no_grad()
def evaluate_pruning_robustness(
    model: nn.Module,
    config: TrainConfig,
    device: torch.device,
    amp_ctx,
    max_prune: int = 4,
    max_batches: int = 100,
    strategy: str = "least_critical",
    mode: str = "zero",
) -> dict:
    """
    Comprehensive expert pruning evaluation.
    
    Tests model robustness by progressively removing experts and
    measuring perplexity degradation.
    
    Strategies:
        - "least_critical": prune least-critical experts first (should be best)
        - "most_critical": prune most-critical first (should be worst)
        - "least_used": prune the least-routed experts first (training-time
          traffic EMA), the standard frequency-based pruning baseline
        - "random": prune randomly (baseline comparison); seed with
          torch.manual_seed before the call
    
    Modes:
        - "zero": zero the pruned experts' weights; the router still sends
          tokens to them, so those tokens lose that expert's share
        - "mask": remove the pruned experts from the router, so tokens
          re-route to the best remaining experts (how deployed pruning works)
    
    The key hypothesis: AdaMoE should degrade LESS when pruning
    least-critical experts (because it's developed redundancy),
    but degrade MORE when pruning most-critical (because super
    experts are more specialized).
    """
    model.eval()
    num_experts = model.config.num_experts
    results = {}
    
    # Get criticality scores (if available)
    has_criticality = hasattr(model, 'get_criticality_snapshots')
    if has_criticality:
        snapshots = model.get_criticality_snapshots()
    
    # Save original weights
    original_states = {}
    moe_layers = [l for l in model.layers if l.is_moe]
    
    for layer in moe_layers:
        for e, expert in enumerate(layer.ffn.experts.experts):
            key = f"{layer.layer_idx}_{e}"
            original_states[key] = {
                name: param.clone()
                for name, param in expert.named_parameters()
            }
    
    for n_prune in range(max_prune + 1):
        if n_prune > 0:
            for layer in moe_layers:
                if strategy == "least_critical" and has_criticality:
                    snap = snapshots[layer.layer_idx]
                    _, sort_idx = snap.criticality_scores.sort()
                    prune_idx = sort_idx[:n_prune].tolist()
                elif strategy == "most_critical" and has_criticality:
                    snap = snapshots[layer.layer_idx]
                    _, sort_idx = snap.criticality_scores.sort(descending=True)
                    prune_idx = sort_idx[:n_prune].tolist()
                elif strategy == "least_used" and has_criticality:
                    snap = snapshots[layer.layer_idx]
                    _, sort_idx = snap.utilization.sort()
                    prune_idx = sort_idx[:n_prune].tolist()
                else:  # random
                    prune_idx = torch.randperm(num_experts)[:n_prune].tolist()
                
                if mode == "mask":
                    mask = torch.zeros(num_experts, dtype=torch.bool)
                    mask[prune_idx] = True
                    layer.ffn.router.pruned_mask = mask
                else:
                    for e in prune_idx:
                        for param in layer.ffn.experts.experts[e].parameters():
                            param.zero_()
        
        # Evaluate
        _, val_loader = create_dataloaders(config)
        total_loss = 0.0
        total_tokens = 0
        n_batch = 0
        
        for batch in val_loader:
            if n_batch >= max_batches:
                break
            
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            with amp_ctx:
                out = model(input_ids, labels=labels)
            
            lm_loss = out.get("lm_loss", out["loss"]).item()
            batch_tokens = (labels[:, 1:] != -100).sum().item()
            total_loss += lm_loss * batch_tokens
            total_tokens += batch_tokens
            n_batch += 1
        
        avg_loss = total_loss / max(total_tokens, 1)
        ppl = math.exp(min(avg_loss, 20))
        results[n_prune] = ppl
        
        # Restore weights
        for layer in moe_layers:
            layer.ffn.router.pruned_mask = None
            for e, expert in enumerate(layer.ffn.experts.experts):
                key = f"{layer.layer_idx}_{e}"
                for name, param in expert.named_parameters():
                    param.copy_(original_states[key][name])
    
    # Compute degradation metrics
    base_ppl = results[0]
    degradation = {}
    for n, ppl in results.items():
        if n > 0:
            degradation[n] = ((ppl - base_ppl) / base_ppl) * 100
    
    return {
        "strategy": strategy,
        "mode": mode,
        "perplexities": results,
        "degradation_pct": degradation,
        "base_ppl": base_ppl,
    }


# =============================================================================
# Full Evaluation Pipeline
# =============================================================================

def run_full_evaluation(
    checkpoint_path: str,
    model_type: str = "adamoe",  # "dense", "moe", "adamoe"
    variant: str = "full",
    skip_downstream: bool = False,
    device_str: str = "cuda",
) -> EvalResults:
    """
    Run complete evaluation on a saved checkpoint.
    
    This produces all the numbers for the technical report.
    """
    t0 = time.time()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda" else nullcontext()
    )
    
    # Load config
    config = TrainConfig()
    model_config = AdaMoEConfig()
    
    # Build model
    print(f"\n  Loading model ({model_type}, variant={variant})...")
    if model_type == "dense":
        model = DenseTransformer(model_config)
    elif model_type == "moe":
        model = MoETransformer(model_config)
    elif model_type == "adamoe":
        model = create_adamoe_model(model_config, variant=variant)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    step = ckpt.get("step", 0)
    print(f"  Loaded checkpoint from step {step}")
    
    results = EvalResults(
        model_name=f"{model_type}_{variant}",
        variant=variant,
    )
    
    # Parameter counts
    total = sum(p.numel() for p in model.parameters())
    results.total_params_m = total / 1e6
    if hasattr(model, '_count_params'):
        _, active = model._count_params()
        results.active_params_m = active / 1e6
    else:
        results.active_params_m = results.total_params_m
    
    # ── 1. Perplexity ───────────────────────────────────────────
    print("\n  📊 Evaluating perplexity...")
    ppl_results = evaluate_perplexity(model, config, device, amp_ctx)
    results.val_perplexity = ppl_results["val_perplexity"]
    results.val_loss = ppl_results["val_loss"]
    print(f"     Perplexity: {results.val_perplexity:.2f}")
    
    # ── 2. Downstream tasks ─────────────────────────────────────
    if not skip_downstream:
        print("\n  📝 Evaluating downstream tasks...")
        results.downstream = evaluate_downstream(
            model, model_config, device
        )
        if results.downstream:
            results.downstream_avg = sum(results.downstream.values()) / len(results.downstream)
            print(f"     Average accuracy: {results.downstream_avg:.1f}%")
    
    # ── 3. Routing efficiency ───────────────────────────────────
    if model_type in ["moe", "adamoe"]:
        print("\n  🔀 Evaluating routing efficiency...")
        routing_results = evaluate_routing_efficiency(
            model, config, device, amp_ctx
        )
        results.avg_entropy = routing_results["summary"]["avg_entropy"]
        results.load_std = routing_results["summary"]["avg_load_std"]
        results.total_dropped_pct = ppl_results["dropped_pct"]
        
        # Super expert count
        if hasattr(model, 'get_criticality_snapshots'):
            snaps = model.get_criticality_snapshots()
            results.num_super_experts = sum(
                s.is_super_expert.sum().item() for s in snaps.values()
            )
        
        print(f"     Avg entropy: {results.avg_entropy:.3f}")
        print(f"     Load std: {results.load_std:.4f}")
        print(f"     Dropped: {results.total_dropped_pct:.2f}%")
    
    # ── 4. Pruning robustness ───────────────────────────────────
    if model_type in ["moe", "adamoe"]:
        print("\n  ✂️  Evaluating pruning robustness...")
        prune_results = evaluate_pruning_robustness(
            model, config, device, amp_ctx,
            max_prune=min(4, model_config.num_experts - 1),
            strategy="least_critical" if model_type == "adamoe" else "random",
        )
        results.prune_perplexities = {
            k: round(v, 2) for k, v in prune_results["perplexities"].items()
        }
        results.prune_degradation_at_2 = prune_results["degradation_pct"].get(2, 0)
        
        print(f"     Prune 0: {prune_results['perplexities'][0]:.2f}")
        print(f"     Prune 2: {prune_results['perplexities'].get(2, 'N/A')}")
        print(f"     Degradation at prune-2: {results.prune_degradation_at_2:.1f}%")
    
    results.eval_time_sec = time.time() - t0
    print(f"\n  ⏱️  Evaluation completed in {results.eval_time_sec:.0f}s")
    
    return results


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="AdaMoE Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="adamoe",
                        choices=["dense", "moe", "adamoe"])
    parser.add_argument("--variant", type=str, default="full")
    parser.add_argument("--skip_downstream", action="store_true")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results JSON to this path")
    
    args = parser.parse_args()
    
    results = run_full_evaluation(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        variant=args.variant,
        skip_downstream=args.skip_downstream,
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  EVALUATION SUMMARY: {results.model_name}")
    print(f"{'='*60}")
    print(f"  Params (total/active): {results.total_params_m:.1f}M / {results.active_params_m:.1f}M")
    print(f"  Val perplexity:        {results.val_perplexity:.2f}")
    if results.downstream:
        print(f"  Downstream avg:        {results.downstream_avg:.1f}%")
        for task, acc in results.downstream.items():
            print(f"    {task:>18s}: {acc:.1f}%")
    if results.prune_perplexities:
        print(f"  Pruning robustness:")
        for n, ppl in sorted(results.prune_perplexities.items()):
            print(f"    prune {n}: {ppl:.2f}")
    print(f"{'='*60}")
    
    # Save
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results.to_dict(), f, indent=2)
        print(f"\n  Results saved to {out_path}")
