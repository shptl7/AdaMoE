"""
AdaMoE: Criticality Estimator
=======================================
The core novelty of the project. This module answers the question:
"Which experts are disproportionately important to the model?"

Background:
    The ICLR 2026 "Super Experts" paper showed that a tiny fraction of
    experts are critical — pruning just 3 out of 6,144 can collapse a model.
    But they identified super experts POST-HOC (after training).
    
    We estimate criticality ONLINE, during training, and use it to
    make better routing decisions. This is the key insight.

How criticality is measured:
    For each expert i in each MoE layer, we track:
    
    1. GRADIENT MAGNITUDE: ||∂L/∂output_i||
       → How much does this expert's output affect the loss?
       → Experts whose outputs the model heavily relies on have large gradients.
    
    2. UTILIZATION: Mean routing probability assigned to expert i
       → How much traffic does this expert get?
    
    3. CRITICALITY SCORE: gradient_magnitude / (utilization + ε)
       → Importance per unit of traffic.
       → A rarely-used expert with high gradient impact = very critical
         (the model relies on it for specific important inputs)
       → A heavily-used expert with low gradient impact = replaceable
         (it handles generic inputs that other experts could also handle)
    
    All tracked via Exponential Moving Average (EMA) for stability.

Usage:
    estimator = CriticalityEstimator(num_experts=8, num_layers=6)
    
    # During training, after backward pass:
    estimator.update(layer_idx=3, expert_outputs, expert_grads, router_probs)
    
    # Query criticality:
    scores = estimator.get_criticality(layer_idx=3)
    # → tensor of shape (num_experts,), higher = more critical
"""

from typing import Dict, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import math


@dataclass
class CriticalitySnapshot:
    """
    Point-in-time criticality data for one MoE layer.
    Used for logging to the dashboard.
    """
    layer_idx: int
    criticality_scores: torch.Tensor   # (num_experts,) — the main signal
    gradient_magnitudes: torch.Tensor   # (num_experts,) — raw gradient importance
    utilization: torch.Tensor           # (num_experts,) — how much traffic each gets
    is_super_expert: torch.Tensor      # (num_experts,) — boolean mask
    super_expert_threshold: float       # threshold used for classification


class CriticalityEstimator(nn.Module):
    """
    Online estimator of per-expert criticality scores.
    
    Design decisions:
    
    1. WHY EMA (not raw values)?
       Raw gradient magnitudes are extremely noisy batch-to-batch.
       EMA smooths this out while still adapting to changes over training.
       We use a relatively long decay (0.999) for stability.
    
    2. WHY gradient magnitude (not Fisher information, etc.)?
       - Gradient magnitude is cheap to compute (we already have gradients)
       - It directly measures "how much does the loss care about this expert"
       - More complex alternatives (Fisher, Hessian) are too expensive per-step
       - At this scale, the simple signal works well
    
    3. WHY normalize by utilization?
       An expert that processes 50% of tokens and has high gradient impact
       is LESS surprising than one that processes 1% of tokens with the same
       gradient impact. The latter is a true "super expert" — the model
       routes very specific, important tokens to it.
    
    4. HOW are super experts identified?
       We classify an expert as "super" if its criticality score exceeds
       μ + k·σ (mean + k standard deviations). Default k=1.5.
       This is adaptive — the threshold adjusts as the distribution shifts.
    
    This module is a nn.Module but has NO learnable parameters.
    It only maintains running statistics as buffers.
    """
    
    def __init__(
        self,
        num_experts: int,
        num_moe_layers: int,
        moe_layer_indices: list,
        ema_decay: float = 0.999,
        super_expert_k: float = 1.5,
        warmup_steps: int = 100,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_moe_layers = num_moe_layers
        self.moe_layer_indices = moe_layer_indices
        self.ema_decay = ema_decay
        self.super_expert_k = super_expert_k
        self.warmup_steps = warmup_steps
        
        # ── Per-layer EMA buffers ───────────────────────────────
        # We register these as buffers so they're saved in checkpoints
        # but not treated as parameters by the optimizer.
        
        for layer_idx in moe_layer_indices:
            # EMA of gradient magnitudes per expert
            self.register_buffer(
                f"grad_ema_{layer_idx}",
                torch.zeros(num_experts),
            )
            # EMA of utilization (routing probability) per expert
            self.register_buffer(
                f"util_ema_{layer_idx}",
                torch.ones(num_experts) / num_experts,  # init uniform
            )
            # Step counter per layer (for warmup)
            self.register_buffer(
                f"step_count_{layer_idx}",
                torch.tensor(0, dtype=torch.long),
            )
    
    def _get_buffer(self, name: str, layer_idx: int) -> torch.Tensor:
        return getattr(self, f"{name}_{layer_idx}")
    
    def _set_buffer(self, name: str, layer_idx: int, value: torch.Tensor):
        getattr(self, f"{name}_{layer_idx}").copy_(value)
    
    @torch.no_grad()
    def update(
        self,
        layer_idx: int,
        expert_grad_norms: torch.Tensor,  # (num_experts,) — ||∂L/∂expert_output_i||
        expert_utilization: torch.Tensor,  # (num_experts,) — mean routing prob per expert
    ):
        """
        Update criticality estimates for one MoE layer.
        
        Called once per training step, after backward pass.
        
        Args:
            layer_idx: which MoE layer
            expert_grad_norms: L2 norm of gradients w.r.t. each expert's output
            expert_utilization: fraction of tokens routed to each expert
        """
        # Get current EMAs
        grad_ema = self._get_buffer("grad_ema", layer_idx)
        util_ema = self._get_buffer("util_ema", layer_idx)
        step = self._get_buffer("step_count", layer_idx)
        
        # Move inputs to same device as buffers
        expert_grad_norms = expert_grad_norms.to(grad_ema.device)
        expert_utilization = expert_utilization.to(util_ema.device)
        
        # ── Bias-corrected EMA ──────────────────────────────────
        # Standard EMA: x_t = decay * x_{t-1} + (1-decay) * sample
        # Bias correction: x_t / (1 - decay^t) to handle zero-initialization
        
        step_val = step.item() + 1
        decay = self.ema_decay
        
        # Update gradient magnitude EMA
        new_grad_ema = decay * grad_ema + (1 - decay) * expert_grad_norms
        # Bias correction
        correction = 1.0 - decay ** step_val
        
        # Update utilization EMA
        new_util_ema = decay * util_ema + (1 - decay) * expert_utilization
        
        # Store
        self._set_buffer("grad_ema", layer_idx, new_grad_ema)
        self._set_buffer("util_ema", layer_idx, new_util_ema)
        self._set_buffer("step_count", layer_idx, step + 1)
    
    def get_criticality(self, layer_idx: int) -> torch.Tensor:
        """
        Get current criticality scores for a layer.
        
        criticality_i = grad_magnitude_i / (utilization_i + ε)
        
        Then min-max normalize to [0, 1] for stability.
        
        Returns:
            (num_experts,) tensor, higher = more critical
        """
        step = self._get_buffer("step_count", layer_idx).item()
        
        # During warmup, return uniform scores (don't trust estimates yet)
        if step < self.warmup_steps:
            return torch.ones(self.num_experts, device=self._get_buffer("grad_ema", layer_idx).device)
        
        # Bias-corrected EMAs
        correction = 1.0 - self.ema_decay ** step
        grad_mag = self._get_buffer("grad_ema", layer_idx) / correction
        utilization = self._get_buffer("util_ema", layer_idx) / correction
        
        # Criticality = importance per unit of traffic
        criticality = grad_mag / (utilization + 1e-8)
        
        # Min-max normalize to [0, 1]
        c_min = criticality.min()
        c_max = criticality.max()
        if c_max - c_min > 1e-8:
            criticality = (criticality - c_min) / (c_max - c_min)
        else:
            criticality = torch.ones_like(criticality)
        
        return criticality
    
    def get_super_expert_mask(self, layer_idx: int) -> torch.Tensor:
        """
        Identify which experts are "super experts" (critical outliers).
        
        An expert is "super" if:
            criticality_i > mean(criticality) + k * std(criticality)
        
        Returns:
            (num_experts,) boolean tensor
        """
        criticality = self.get_criticality(layer_idx)
        
        mean_c = criticality.mean()
        std_c = criticality.std()
        
        threshold = mean_c + self.super_expert_k * std_c
        return criticality > threshold
    
    def get_snapshot(self, layer_idx: int) -> CriticalitySnapshot:
        """Full criticality data for logging/dashboard."""
        step = self._get_buffer("step_count", layer_idx).item()
        correction = max(1.0 - self.ema_decay ** max(step, 1), 1e-8)
        
        grad_mag = self._get_buffer("grad_ema", layer_idx) / correction
        utilization = self._get_buffer("util_ema", layer_idx) / correction
        criticality = self.get_criticality(layer_idx)
        is_super = self.get_super_expert_mask(layer_idx)
        
        mean_c = criticality.mean()
        std_c = criticality.std()
        threshold = mean_c + self.super_expert_k * std_c
        
        return CriticalitySnapshot(
            layer_idx=layer_idx,
            criticality_scores=criticality.detach().cpu(),
            gradient_magnitudes=grad_mag.detach().cpu(),
            utilization=utilization.detach().cpu(),
            is_super_expert=is_super.detach().cpu(),
            super_expert_threshold=threshold.item(),
        )
    
    def get_all_snapshots(self) -> Dict[int, CriticalitySnapshot]:
        """Get snapshots for all MoE layers."""
        return {
            idx: self.get_snapshot(idx) 
            for idx in self.moe_layer_indices
        }


class ExpertGradientTracker:
    """
    Utility to capture gradient norms for each expert's output.
    
    We use backward hooks to capture gradients without modifying
    the forward pass. This is cleaner than manual gradient computation.
    
    Usage:
        tracker = ExpertGradientTracker(num_experts)
        
        # In MoE layer forward:
        for e in range(num_experts):
            output = expert(tokens)
            tracker.register(e, output)  # registers hook
        
        # After loss.backward():
        grad_norms = tracker.get_grad_norms()  # (num_experts,)
        tracker.reset()
    """
    
    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self._grad_norms = {}
        self._hooks = []
    
    def register(self, expert_idx: int, tensor: torch.Tensor):
        """Register a backward hook on an expert's output tensor."""
        def hook_fn(grad, idx=expert_idx):
            # Compute L2 norm of gradient
            self._grad_norms[idx] = grad.detach().norm(2).item()
        
        if tensor.requires_grad:
            handle = tensor.register_hook(hook_fn)
            self._hooks.append(handle)
    
    def get_grad_norms(self, device: torch.device = None) -> torch.Tensor:
        """
        Get gradient norms for all experts.
        Experts that weren't used (no tokens routed) get norm=0.
        """
        norms = torch.zeros(self.num_experts)
        for idx, norm in self._grad_norms.items():
            norms[idx] = norm
        
        if device is not None:
            norms = norms.to(device)
        return norms
    
    def reset(self):
        """Clear hooks and stored gradients for next step."""
        for handle in self._hooks:
            handle.remove()
        self._hooks = []
        self._grad_norms = {}


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Criticality Estimator Sanity Check")
    print("=" * 60)
    
    num_experts = 8
    moe_layers = [3, 4, 5, 6, 7, 8]
    
    estimator = CriticalityEstimator(
        num_experts=num_experts,
        num_moe_layers=len(moe_layers),
        moe_layer_indices=moe_layers,
        warmup_steps=10,
    )
    
    print("\n  Simulating 200 training steps with non-uniform expert importance...")
    
    # Simulate: experts 0 and 3 are "super experts"
    # They have high gradient norms despite modest utilization
    for step in range(200):
        for layer_idx in moe_layers:
            # Base gradient norms (all experts ~1.0)
            grad_norms = torch.ones(num_experts) + torch.randn(num_experts) * 0.1
            
            # Experts 0 and 3 have 3x higher gradients
            grad_norms[0] *= 3.0
            grad_norms[3] *= 3.0
            grad_norms = grad_norms.abs()
            
            # Utilization: roughly uniform (balance loss working)
            utilization = torch.ones(num_experts) / num_experts
            utilization += torch.randn(num_experts) * 0.01
            utilization = utilization.abs()
            utilization = utilization / utilization.sum()
            
            estimator.update(layer_idx, grad_norms, utilization)
    
    # Check results
    for layer_idx in [3, 6]:  # sample two layers
        snapshot = estimator.get_snapshot(layer_idx)
        print(f"\n  Layer {layer_idx}:")
        print(f"    Criticality scores:")
        for e in range(num_experts):
            score = snapshot.criticality_scores[e].item()
            is_super = "⭐ SUPER" if snapshot.is_super_expert[e] else "       "
            bar = "█" * int(score * 30)
            print(f"      Expert {e}: {score:.3f} {bar} {is_super}")
        print(f"    Super expert threshold: {snapshot.super_expert_threshold:.3f}")
    
    # Verify super experts detected correctly
    snapshot = estimator.get_snapshot(3)
    assert snapshot.is_super_expert[0].item(), "Expert 0 should be super!"
    assert snapshot.is_super_expert[3].item(), "Expert 3 should be super!"
    
    # Verify non-super experts
    non_super_count = (~snapshot.is_super_expert).sum().item()
    assert non_super_count >= 4, "Too many super experts detected"
    
    # Test gradient tracker
    print(f"\n  Testing ExpertGradientTracker...")
    tracker = ExpertGradientTracker(num_experts=4)
    
    x = torch.randn(10, 64, requires_grad=True)
    linear = nn.Linear(64, 64)
    
    outputs = []
    for e in range(4):
        out = linear(x) * (e + 1)  # expert e has (e+1)x scale
        tracker.register(e, out)
        outputs.append(out)
    
    # Weight each expert's contribution so the upstream gradient
    # (what the hook captures) scales with the expert index.
    total = sum((e + 1) * o.sum() for e, o in enumerate(outputs))
    total.backward()
    
    grad_norms = tracker.get_grad_norms()
    print(f"    Grad norms: {grad_norms.tolist()}")
    # Expert 3 (4x scale) should have highest gradient norm
    assert grad_norms[3] > grad_norms[0], \
        "Expert with higher scale should have higher gradient norm"
    
    tracker.reset()
    
    print(f"\n  ✅ Criticality estimator working correctly!")
    print("=" * 60)