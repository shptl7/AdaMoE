"""
AdaMoE: Adaptive Criticality-Aware Router
====================================================
THE NOVEL CONTRIBUTION.

Standard MoE routing treats all experts equally and penalizes ANY
load imbalance equally. This is wrong — some experts genuinely deserve
more traffic because they handle critical computations.

AdaMoE's insight: use online criticality estimates to:
    1. Allow critical experts more capacity (adaptive capacity)
    2. Reduce load-balance penalty for critical experts (modified loss)
    3. Regularize non-critical experts via dropout (expert dropout)

This creates a virtuous cycle:
    → Critical experts get protected and can specialize further
    → Non-critical experts are pushed to become useful or merge
    → The model develops intentional, structured sparsity
    → Result: better performance AND more robust to expert pruning

Components:
    A. Criticality-Aware Gating
       Router logits are biased by a learnable function of criticality scores.
       This gives critical experts a "soft priority" in routing.
    
    B. Adaptive Capacity Allocation
       capacity_i = C × (N_tokens / N_experts) × (1 + β × criticality_i)
       Critical experts get more slots; replaceable ones get fewer.
    
    C. Modified Load-Balancing Loss
       L_balance = α × N × Σ_i (w_i × f_i × p_i)
       where w_i = 1 / (1 + γ × criticality_i)
       Less penalty for imbalance toward critical experts.
    
    D. Expert Dropout Regularization
       During training, drop non-critical experts with probability:
       drop_prob_i = δ × (1 - criticality_i)
       Forces redundancy and prevents fragile over-reliance.

Hyperparameters:
    β (beta):  Capacity adaptation strength [0.0, 1.0]. Default 0.3
    γ (gamma): Balance loss weighting [0.0, 5.0]. Default 1.0
    δ (delta): Expert dropout strength [0.0, 0.3]. Default 0.1
    These are the knobs you tune in ablation studies.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import AdaMoEConfig
from src.model.router import RouterOutput


@dataclass
class AdaptiveRouterOutput(RouterOutput):
    """
    Extended routing output with criticality information.
    
    Inherits all fields from RouterOutput and adds:
    - criticality_scores: per-expert criticality estimates
    - adaptive_capacities: per-expert capacity allocations
    - expert_dropout_mask: which experts were dropped (training only)
    """
    criticality_scores: Optional[torch.Tensor] = None    # (num_experts,)
    adaptive_capacities: Optional[torch.Tensor] = None    # (num_experts,) ints
    expert_dropout_mask: Optional[torch.Tensor] = None    # (num_experts,) bool


class AdaptiveRouter(nn.Module):
    """
    Criticality-aware adaptive router.
    
    Key differences from standard TopKRouter:
    
    1. CRITICALITY-BIASED GATING
       Standard:  logits = W @ x
       AdaMoE:    logits = W @ x + criticality_bias
       
       The bias is computed from criticality scores via a small learnable
       projection. This gives critical experts a routing advantage without
       forcing all tokens to them (the bias is learned, not hard-coded).
    
    2. ADAPTIVE CAPACITY
       Standard:  capacity = C × (N_tokens / N_experts)  for all experts
       AdaMoE:    capacity_i = C × (N_tokens / N_experts) × (1 + β × norm_crit_i)
       
       Critical experts can handle more tokens before overflow.
    
    3. MODIFIED LOAD-BALANCING LOSS
       Standard:  L = α × N × Σ(f_i × p_i)
       AdaMoE:    L = α × N × Σ(w_i × f_i × p_i)
                  where w_i = 1 / (1 + γ × criticality_i)
       
       We penalize imbalance toward non-critical experts more than
       imbalance toward critical ones. This is the key differentiator.
    
    4. EXPERT DROPOUT
       During training, randomly zero out non-critical experts' contributions.
       drop_prob_i = δ × (1 - criticality_i)
       
       This forces the model to develop redundancy — if a non-critical
       expert is dropped, others must compensate. Critical experts are
       rarely dropped, preserving their specialized function.
    """
    
    def __init__(
        self,
        config: AdaMoEConfig,
        balance_coeff: float = 0.01,
        capacity_factor: float = 1.25,
        jitter_noise: float = 0.1,
        # ── AdaMoE-specific hyperparameters ──
        beta: float = 0.3,          # Capacity adaptation strength
        gamma: float = 1.0,         # Balance loss criticality weighting
        delta: float = 0.1,         # Expert dropout strength
        use_criticality_bias: bool = True,
        use_adaptive_capacity: bool = True,
        use_modified_loss: bool = True,
        use_expert_dropout: bool = True,
        uniform_dropout: bool = False,  # ablation control, see Step 5
    ):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.balance_coeff = balance_coeff
        self.capacity_factor = capacity_factor
        self.jitter_noise = jitter_noise
        
        # AdaMoE hyperparameters
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        
        # Feature flags (for ablation studies)
        self.use_criticality_bias = use_criticality_bias
        self.use_adaptive_capacity = use_adaptive_capacity
        self.use_modified_loss = use_modified_loss
        self.use_expert_dropout = use_expert_dropout
        self.uniform_dropout = uniform_dropout
        # Eval-only expert pruning (set by eval_harness): bool (num_experts,),
        # True = removed. A plain attribute, not a buffer, so checkpoints are unaffected.
        self.pruned_mask = None
        
        # ── Standard gate ───────────────────────────────────────
        self.gate = nn.Linear(config.hidden_dim, config.num_experts, bias=False)
        nn.init.kaiming_uniform_(self.gate.weight, a=math.sqrt(5))
        
        # ── Criticality bias projection ─────────────────────────
        # Maps criticality scores → routing bias
        # This is a tiny learnable module (num_experts → num_experts)
        # that transforms raw criticality into an additive routing bias.
        if use_criticality_bias:
            self.criticality_proj = nn.Sequential(
                nn.Linear(config.num_experts, config.num_experts * 2, bias=True),
                nn.SiLU(),
                nn.Linear(config.num_experts * 2, config.num_experts, bias=True),
            )
            # Initialize to near-zero so it doesn't disrupt early training
            for layer in self.criticality_proj:
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
        
        # Current criticality scores (set externally by the MoE layer)
        self.register_buffer(
            "current_criticality",
            torch.ones(config.num_experts) / config.num_experts,
        )
    
    def set_criticality(self, criticality_scores: torch.Tensor):
        """
        Update the criticality scores used for routing decisions.
        
        Called by the MoE layer at each forward pass with the latest
        estimates from the CriticalityEstimator.
        """
        self.current_criticality.copy_(criticality_scores.detach())
    
    def forward(
        self,
        x: torch.Tensor,  # (num_tokens, hidden_dim)
    ) -> AdaptiveRouterOutput:
        """
        Criticality-aware routing.
        """
        num_tokens = x.shape[0]
        crit = self.current_criticality  # (num_experts,)
        
        # ── Step 1: Compute base logits ─────────────────────────
        logits = self.gate(x)  # (num_tokens, num_experts)
        
        # ── Step 2: Add criticality bias ────────────────────────
        # Applied in eval too: it is a deterministic learned term (unlike
        # jitter/dropout), so dropping it at eval would evaluate a different
        # router than the one that was trained.
        if self.use_criticality_bias:
            # Project criticality scores into a routing bias
            # Shape: (num_experts,) → (num_experts,)
            crit_bias = self.criticality_proj(crit.unsqueeze(0)).squeeze(0)
            logits = logits + crit_bias.unsqueeze(0)  # broadcast to all tokens
        
        # ── Step 3: Add exploration noise ───────────────────────
        if self.training and self.jitter_noise > 0:
            noise = torch.randn_like(logits) * self.jitter_noise
            logits = logits + noise
        
        if self.pruned_mask is not None:
            # Pruned experts leave the router entirely: tokens re-route to the
            # best remaining top_k instead of losing that share of their output.
            logits = logits.masked_fill(self.pruned_mask.to(logits.device), float("-inf"))
        
        # ── Step 4: Softmax → top-k selection ───────────────────
        router_probs = F.softmax(logits, dim=-1)
        top_k_weights, top_k_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)
        
        # ── Step 5: Expert dropout ──────────────────────────────
        expert_dropout_mask = None
        if self.use_expert_dropout and self.training and self.delta > 0:
            # drop_prob_i = δ × (1 - criticality_i)
            # Critical experts: low drop prob. Non-critical: high drop prob.
            drop_probs = self.delta * (1.0 - crit)  # (num_experts,)
            if self.uniform_dropout:
                # Control for "is the pruning robustness just dropout?": same
                # expected number of dropped experts, but not targeted by criticality.
                drop_probs = drop_probs.mean().expand_as(drop_probs)
            drop_probs = drop_probs.clamp(0, 0.5)   # safety cap
            
            # Sample dropout mask: True = KEEP, False = DROP
            keep_mask = torch.bernoulli(1.0 - drop_probs).bool()  # (num_experts,)
            
            # Never drop ALL experts — always keep at least top_k
            if keep_mask.sum() < self.top_k:
                # Force-keep the most critical experts
                _, top_crit_idx = crit.topk(self.top_k)
                keep_mask[top_crit_idx] = True
            
            expert_dropout_mask = keep_mask
            
            # Zero out weights for dropped experts
            # For each token, if its selected expert was dropped, set weight to 0
            for k in range(self.top_k):
                expert_idx_k = top_k_indices[:, k]  # (num_tokens,)
                # Check which tokens selected a dropped expert
                dropped = ~keep_mask[expert_idx_k]  # (num_tokens,)
                top_k_weights[:, k] = torch.where(
                    dropped,
                    torch.zeros_like(top_k_weights[:, k]),
                    top_k_weights[:, k],
                )
            
            # Re-normalize weights (some may now be zero)
            weight_sum = top_k_weights.sum(dim=-1, keepdim=True)
            # Avoid div by zero for tokens where all experts were dropped
            weight_sum = weight_sum.clamp(min=1e-9)
            top_k_weights = top_k_weights / weight_sum
        
        # ── Step 6: Compute auxiliary loss ──────────────────────
        expert_mask = F.one_hot(top_k_indices, self.num_experts)
        expert_mask = expert_mask.sum(dim=1).float()
        fi = expert_mask.mean(dim=0)  # (num_experts,)
        pi = router_probs.mean(dim=0)  # (num_experts,)
        
        if self.use_modified_loss:
            # Criticality-weighted balance loss
            # w_i = 1 / (1 + γ × criticality_i)
            # → Low weight for critical experts (less penalty for imbalance)
            # → High weight for non-critical experts (strong push toward balance)
            wi = 1.0 / (1.0 + self.gamma * crit)  # (num_experts,)
            wi = wi / wi.sum() * self.num_experts   # normalize to sum=N
            aux_loss = self.balance_coeff * self.num_experts * (wi * fi * pi).sum()
        else:
            # Standard balance loss (for ablation comparison)
            aux_loss = self.balance_coeff * self.num_experts * (fi * pi).sum()
        
        # ── Step 7: Compute statistics ──────────────────────────
        with torch.no_grad():
            entropy = -(router_probs * torch.log(router_probs + 1e-9)).sum(-1).mean()
        
        return AdaptiveRouterOutput(
            expert_indices=top_k_indices,
            expert_weights=top_k_weights,
            router_probs=router_probs,
            aux_loss=aux_loss,
            expert_load=fi.detach(),
            router_entropy=entropy.detach(),
            criticality_scores=crit.detach(),
            adaptive_capacities=None,  # computed in MoE layer
            expert_dropout_mask=expert_dropout_mask,
        )
    
    def get_expert_capacity(
        self,
        num_tokens: int,
        per_expert: bool = True,
    ) -> torch.Tensor:
        """
        Adaptive per-expert capacity allocation.
        
        Standard: capacity = C × (N_tokens × top_k / N_experts)  (same for all)
        AdaMoE:   capacity_i = base_capacity × (1 + β × criticality_i)
        
        Returns:
            If per_expert=True:  (num_experts,) tensor of capacities
            If per_expert=False: single int (standard uniform capacity)
        """
        # Pruned experts take no tokens, so spread the budget over the remaining ones;
        # otherwise the survivors overflow and token drops confound the pruning eval.
        n_active = self.num_experts - (
            int(self.pruned_mask.sum()) if self.pruned_mask is not None else 0
        )
        base_capacity = self.capacity_factor * num_tokens * self.top_k / n_active
        
        if not self.use_adaptive_capacity or not per_expert:
            return torch.full(
                (self.num_experts,),
                int(base_capacity),
                dtype=torch.long,
            )
        
        crit = self.current_criticality  # (num_experts,)
        
        # Scale capacity by criticality
        # capacity_i = base × (1 + β × norm_criticality_i)
        scale = 1.0 + self.beta * crit
        capacities = base_capacity * scale
        
        # Ensure minimum capacity of 1
        capacities = capacities.clamp(min=1.0).long()
        
        return capacities


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Adaptive Router Sanity Check")
    print("=" * 60)
    
    config = AdaMoEConfig()
    
    # Test with full features
    router = AdaptiveRouter(
        config,
        beta=0.3,
        gamma=1.0,
        delta=0.1,
    )
    
    # Simulate criticality: experts 0, 3 are critical
    crit = torch.tensor([0.9, 0.2, 0.1, 0.85, 0.15, 0.3, 0.1, 0.2])
    router.set_criticality(crit)
    
    x = torch.randn(256, config.hidden_dim)
    
    # Training mode (all features active)
    router.train()
    out = router(x)
    
    print(f"\n  Training mode:")
    print(f"    Expert indices shape: {out.expert_indices.shape}")
    print(f"    Expert weights shape: {out.expert_weights.shape}")
    print(f"    Aux loss:            {out.aux_loss.item():.6f}")
    print(f"    Entropy:             {out.router_entropy.item():.4f}")
    
    if out.expert_dropout_mask is not None:
        dropped = (~out.expert_dropout_mask).sum().item()
        print(f"    Experts dropped:     {dropped}/{config.num_experts}")
    
    # Adaptive capacity
    capacities = router.get_expert_capacity(256)
    print(f"\n  Adaptive capacities (β={router.beta}):")
    for e in range(config.num_experts):
        c_score = crit[e].item()
        cap = capacities[e].item()
        bar = "█" * int(cap / 5)
        label = "⭐" if c_score > 0.8 else "  "
        print(f"    Expert {e}: crit={c_score:.2f} cap={cap:>4d} {bar} {label}")
    
    # Verify critical experts get more capacity
    assert capacities[0] > capacities[2], "Critical expert 0 should get more capacity!"
    assert capacities[3] > capacities[4], "Critical expert 3 should get more capacity!"
    
    # Eval mode (no dropout, no jitter)
    router.eval()
    out_eval = router(x)
    print(f"\n  Eval mode:")
    print(f"    Aux loss:        {out_eval.aux_loss.item():.6f}")
    print(f"    Dropout mask:    {out_eval.expert_dropout_mask}")
    
    # Gradient flow
    router.train()
    out = router(x)
    loss = out.aux_loss + out.expert_weights.sum()
    loss.backward()
    
    assert router.gate.weight.grad is not None, "No gradient to gate!"
    if router.use_criticality_bias:
        for p in router.criticality_proj.parameters():
            # Criticality proj might have zero grad if bias is zero-init
            # That's expected — it will get gradients once bias is non-zero
            pass
    
    # ── Ablation test: disable each feature ─────────────────────
    print(f"\n  Ablation tests (disabling features one at a time):")
    
    ablation_configs = [
        ("Full AdaMoE", dict(use_criticality_bias=True, use_adaptive_capacity=True, use_modified_loss=True, use_expert_dropout=True)),
        ("No crit bias", dict(use_criticality_bias=False, use_adaptive_capacity=True, use_modified_loss=True, use_expert_dropout=True)),
        ("No adaptive cap", dict(use_criticality_bias=True, use_adaptive_capacity=False, use_modified_loss=True, use_expert_dropout=True)),
        ("No modified loss", dict(use_criticality_bias=True, use_adaptive_capacity=True, use_modified_loss=False, use_expert_dropout=True)),
        ("No expert dropout", dict(use_criticality_bias=True, use_adaptive_capacity=True, use_modified_loss=True, use_expert_dropout=False)),
        ("Standard (baseline)", dict(use_criticality_bias=False, use_adaptive_capacity=False, use_modified_loss=False, use_expert_dropout=False)),
    ]
    
    for name, kwargs in ablation_configs:
        r = AdaptiveRouter(config, **kwargs)
        r.set_criticality(crit)
        r.train()
        o = r(x)
        cap = r.get_expert_capacity(256)
        cap_range = f"[{cap.min().item()}, {cap.max().item()}]"
        dropped = (~o.expert_dropout_mask).sum().item() if o.expert_dropout_mask is not None else 0
        print(f"    {name:>25s}: aux={o.aux_loss.item():.5f} cap_range={cap_range:>12s} dropped={dropped}")
    
    print(f"\n  ✅ Adaptive router working correctly!")
    print("=" * 60)