"""
AdaMoE: Standard Top-K Router
=======================================
The router decides which experts process each token. This is the
standard baseline that AdaptiveRouter will improve upon.

Routing mechanism:
    1. Project each token to N scores (one per expert)
    2. Take softmax to get probabilities
    3. Select top-k experts per token
    4. Weight expert outputs by their routing probabilities

Load balancing:
    MoE models suffer from "expert collapse" — the router sends all
    tokens to 1-2 experts, leaving others unused. The auxiliary
    load-balancing loss penalizes this imbalance.

    L_balance = α · N · Σᵢ (fᵢ · pᵢ)
    where:
        fᵢ = fraction of tokens routed to expert i
        pᵢ = mean router probability assigned to expert i
        α  = balance coefficient (typically 0.01)
        N  = number of experts

    This loss is MINIMIZED when load is perfectly uniform.

This file implements the BASELINE router.additions:
    - Criticality-aware routing
    - Adaptive capacity allocation
    - Modified load-balancing loss

References:
    - Switch Transformer (Fedus et al., 2021)
    - GShard (Lepikhin et al., 2020)
    - ST-MoE (Zoph et al., 2022)
"""

from dataclasses import dataclass
from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import AdaMoEConfig


@dataclass
class RouterOutput:
    """
    Structured output from the router.
    
    Keeps routing decisions and metadata together for:
    - Dispatching tokens to experts (MoELayer uses this)
    - Computing auxiliary losses (trainer uses this)
    - Logging expert utilization (dashboard uses this)
    """
    # Core routing decisions
    expert_indices: torch.Tensor    # (num_tokens, top_k) — which experts
    expert_weights: torch.Tensor    # (num_tokens, top_k) — routing probabilities
    
    # For auxiliary loss computation
    router_probs: torch.Tensor      # (num_tokens, num_experts) — full softmax
    
    # Auxiliary loss (load balancing)
    aux_loss: torch.Tensor          # scalar
    
    # Logging metadata
    expert_load: torch.Tensor       # (num_experts,) — fraction of tokens per expert
    router_entropy: torch.Tensor    # scalar — entropy of routing distribution


class TopKRouter(nn.Module):
    """
    Standard Top-K routing with auxiliary load-balancing loss.
    
    Architecture:
        token (hidden_dim) → Linear → logits (num_experts)
                           → Softmax → probs
                           → Top-K → selected experts + weights
    
    The router is a single linear layer. This is intentionally simple —
    more complex routers (MLP, attention-based) don't consistently help
    and add computational overhead to every token.
    
    Key hyperparameters:
        - top_k: experts activated per token (usually 1 or 2)
        - balance_coeff: strength of load-balancing loss (0.01 typical)
        - capacity_factor: max tokens per expert = C × (total_tokens / num_experts)
        - jitter_noise: small noise added during training for exploration
    """
    
    def __init__(
        self,
        config: AdaMoEConfig,
        balance_coeff: float = 0.01,
        capacity_factor: float = 1.25,
        jitter_noise: float = 0.0,
    ):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.balance_coeff = balance_coeff
        self.capacity_factor = capacity_factor
        self.jitter_noise = jitter_noise
        
        # Router: single linear projection (no bias, following Mixtral)
        self.gate = nn.Linear(config.hidden_dim, config.num_experts, bias=False)
        
        # Initialize with small weights for stable early training
        nn.init.kaiming_uniform_(self.gate.weight, a=math.sqrt(5))
    
    def forward(
        self,
        x: torch.Tensor,          # (batch * seq_len, hidden_dim)
        return_all: bool = True,   # return full RouterOutput vs minimal
    ) -> RouterOutput:
        """
        Route tokens to top-k experts.
        
        Args:
            x: flattened token representations (num_tokens, hidden_dim)
            return_all: if True, compute all metadata (for logging)
        
        Returns:
            RouterOutput with routing decisions and aux loss
        """
        num_tokens = x.shape[0]
        
        # ── Compute router logits ───────────────────────────────
        logits = self.gate(x)  # (num_tokens, num_experts)
        
        # Optional: add noise during training for exploration
        # This helps prevent early routing collapse
        if self.training and self.jitter_noise > 0:
            noise = torch.randn_like(logits) * self.jitter_noise
            logits = logits + noise
        
        # ── Softmax to get routing probabilities ────────────────
        router_probs = F.softmax(logits, dim=-1)  # (num_tokens, num_experts)
        
        # ── Top-K selection ─────────────────────────────────────
        top_k_weights, top_k_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )
        # top_k_weights: (num_tokens, top_k)
        # top_k_indices: (num_tokens, top_k)
        
        # Renormalize weights so they sum to 1
        # (after selecting top-k, the probabilities no longer sum to 1)
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)
        
        # ── Auxiliary Load-Balancing Loss ───────────────────────
        # Goal: push toward uniform expert utilization
        #
        # fᵢ = fraction of tokens where expert i is in top-k
        # pᵢ = mean probability assigned to expert i across all tokens
        # L = α · N · Σᵢ(fᵢ · pᵢ)
        #
        # Intuition: if expert i gets lots of tokens (high fᵢ) AND the router
        # assigns it high probability (high pᵢ), the loss is high.
        # Uniform distribution minimizes this product.
        
        # fᵢ: create one-hot for each top-k selection, sum across tokens
        expert_mask = F.one_hot(top_k_indices, self.num_experts)  # (num_tokens, top_k, num_experts)
        expert_mask = expert_mask.sum(dim=1).float()  # (num_tokens, num_experts)
        fi = expert_mask.mean(dim=0)  # (num_experts,) — fraction of tokens per expert
        
        # pᵢ: mean router probability per expert
        pi = router_probs.mean(dim=0)  # (num_experts,)
        
        # Balance loss
        aux_loss = self.balance_coeff * self.num_experts * (fi * pi).sum()
        
        # ── Expert load statistics ──────────────────────────────
        # Compute entropy of routing distribution (higher = more uniform)
        with torch.no_grad():
            entropy = -(router_probs * torch.log(router_probs + 1e-9)).sum(dim=-1).mean()
            expert_load = fi  # already computed
        
        return RouterOutput(
            expert_indices=top_k_indices,
            expert_weights=top_k_weights,
            router_probs=router_probs,
            aux_loss=aux_loss,
            expert_load=expert_load.detach(),
            router_entropy=entropy.detach(),
        )
    
    def get_expert_capacity(self, num_tokens: int) -> int:
        """
        Maximum tokens any single expert can process.
        
        capacity = C × (num_tokens × top_k / num_experts)
        
        The capacity_factor C > 1.0 allows some imbalance before tokens
        are dropped. C=1.25 means experts can handle 25% more than
        their "fair share."
        
        Tokens exceeding capacity are dropped (not processed by any expert).
        This is a form of regularization but can hurt quality if too aggressive.
        """
        tokens_per_expert = num_tokens * self.top_k / self.num_experts
        return int(self.capacity_factor * tokens_per_expert)


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    from src.model.transformer import AdaMoEConfig
    
    print("=" * 60)
    print("  Router Sanity Check")
    print("=" * 60)
    
    config = AdaMoEConfig()
    router = TopKRouter(config)
    
    # Simulate 512 tokens
    x = torch.randn(512, config.hidden_dim)
    out = router(x)
    
    print(f"\n  Num tokens:       {x.shape[0]}")
    print(f"  Num experts:      {config.num_experts}")
    print(f"  Top-k:            {config.top_k}")
    print(f"\n  Expert indices:   {out.expert_indices.shape}")
    print(f"  Expert weights:   {out.expert_weights.shape}")
    print(f"  Router probs:     {out.router_probs.shape}")
    print(f"  Aux loss:         {out.aux_loss.item():.6f}")
    print(f"  Router entropy:   {out.router_entropy.item():.4f}")
    print(f"  Max entropy:      {math.log(config.num_experts):.4f} (perfectly uniform)")
    
    print(f"\n  Expert load distribution:")
    for i, load in enumerate(out.expert_load):
        bar = "*" * int(load.item() * 200)
        print(f"    Expert {i}: {load.item():.3f} {bar}")
    
    # Verify weights sum to 1
    w_sum = out.expert_weights.sum(dim=-1)
    assert torch.allclose(w_sum, torch.ones_like(w_sum), atol=1e-5), \
        "Expert weights don't sum to 1!"
    
    print(f"\n  ✅ Router working correctly!")
    print("=" * 60)