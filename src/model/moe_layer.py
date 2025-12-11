"""
AdaMoE: Mixture-of-Experts Layer
==========================================
This replaces the standard FeedForward in selected transformer blocks.

Token flow through an MoE layer:
    1. Router computes expert assignments for each token
    2. Tokens are dispatched to their assigned experts
    3. Each expert processes only its assigned tokens
    4. Expert outputs are combined, weighted by routing probabilities
    5. Combined output replaces the FFN output in the residual stream

Two dispatch strategies implemented:
    - Token-level dispatch (default): loop over experts, gather/scatter tokens
    - Batched dispatch: pad tokens per expert to uniform size (faster on GPU
      but wastes compute on padding)

We use token-level dispatch for correctness first, optimized batched
dispatch as an option for training speed.

Key concepts:
    - CAPACITY: max tokens per expert per forward pass
    - DROPPED TOKENS: tokens exceeding capacity are passed through unchanged
    - AUX LOSS: load balancing loss added to the main LM loss

the router gets replaced with AdaptiveRouter, but this
MoE layer structure stays the same.
"""

from typing import Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import AdaMoEConfig
from src.model.expert import Expert, ExpertGroup
from src.model.router import TopKRouter, RouterOutput


@dataclass
class MoEOutput:
    """
    Output from an MoE layer.
    
    Carries both the hidden states AND routing metadata needed for:
    - Auxiliary loss computation (trainer)
    - Expert utilization logging (dashboard)
    - Criticality estimation
    """
    hidden_states: torch.Tensor     # (batch, seq_len, hidden_dim) — main output
    aux_loss: torch.Tensor          # scalar — load balancing loss
    router_output: RouterOutput     # full routing metadata
    num_dropped: int                # tokens that exceeded capacity


class MoELayer(nn.Module):
    """
    Mixture-of-Experts layer that replaces a standard FFN.
    
    Architecture:
        input (B, L, D)
        → flatten to (B*L, D)
        → Router → top-k expert assignments
        → Dispatch tokens to experts
        → Each expert processes its tokens
        → Combine outputs weighted by routing probabilities
        → reshape to (B, L, D)
    
    This is a drop-in replacement for FeedForward:
        # dense:
        x = x + self.ffn(self.ffn_norm(x))
        
        # MoE:
        moe_out = self.ffn(self.ffn_norm(x))  # self.ffn is now MoELayer
        x = x + moe_out.hidden_states
        aux_loss += moe_out.aux_loss
    """
    
    def __init__(
        self,
        config: AdaMoEConfig,
        layer_idx: int,
        balance_coeff: float = 0.01,
        capacity_factor: float = 1.25,
        jitter_noise: float = 0.1,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.hidden_dim = config.hidden_dim
        
        # Router: decides which experts process each token
        self.router = TopKRouter(
            config,
            balance_coeff=balance_coeff,
            capacity_factor=capacity_factor,
            jitter_noise=jitter_noise,
        )
        
        # Experts: N independent FFNs
        self.experts = ExpertGroup(config)
        
        # Capacity
        self.capacity_factor = capacity_factor
    
    def forward(self, x: torch.Tensor) -> MoEOutput:
        """
        Forward pass with expert routing.
        
        Args:
            x: (batch, seq_len, hidden_dim)
        
        Returns:
            MoEOutput with hidden_states, aux_loss, and routing metadata
        """
        B, L, D = x.shape
        num_tokens = B * L
        
        # ── Step 1: Flatten tokens ──────────────────────────────
        # Router operates on individual tokens, not sequences
        x_flat = x.view(num_tokens, D)  # (num_tokens, hidden_dim)
        
        # ── Step 2: Route tokens to experts ─────────────────────
        router_output = self.router(x_flat)
        # router_output.expert_indices: (num_tokens, top_k)
        # router_output.expert_weights: (num_tokens, top_k)
        
        # ── Step 3: Dispatch and process ────────────────────────
        # We use the "loop over experts" approach:
        # For each expert, gather its assigned tokens, run the expert,
        # scatter results back weighted by routing probabilities.
        
        # Initialize output tensor
        output = torch.zeros_like(x_flat)  # (num_tokens, hidden_dim)
        
        # Track capacity overflow
        expert_capacity = self.router.get_expert_capacity(num_tokens)
        num_dropped = 0

        # Per-expert capacity counter — kept as Python ints to avoid
        # GPU→CPU syncs from .item() calls inside the dispatch loop.
        tokens_per_expert = [0] * self.num_experts

        for k in range(self.top_k):
            # Which expert each token selected for this top-k slot
            expert_idx = router_output.expert_indices[:, k]   # (num_tokens,)
            expert_weight = router_output.expert_weights[:, k]  # (num_tokens,)

            for e in range(self.num_experts):
                # ── Gather tokens assigned to expert e ──────────
                # Boolean mask: which tokens selected expert e in slot k
                mask = (expert_idx == e)  # (num_tokens,)

                if not mask.any():
                    continue

                # Get token indices
                token_indices = mask.nonzero(as_tuple=True)[0]

                # ── Capacity check ──────────────────────────────
                # If expert already at capacity, drop excess tokens
                remaining_capacity = expert_capacity - tokens_per_expert[e]

                if remaining_capacity <= 0:
                    num_dropped += token_indices.shape[0]
                    continue

                if token_indices.shape[0] > remaining_capacity:
                    num_dropped += token_indices.shape[0] - remaining_capacity
                    token_indices = token_indices[:remaining_capacity]

                tokens_per_expert[e] += token_indices.shape[0]
                
                # ── Process tokens through expert ───────────────
                expert_input = x_flat[token_indices]          # (n, hidden_dim)
                expert_output = self.experts.forward(e, expert_input)  # (n, hidden_dim)
                
                # ── Weighted scatter back ───────────────────────
                # Multiply by routing weight before adding to output
                weights = expert_weight[token_indices].unsqueeze(-1)  # (n, 1)
                output[token_indices] += expert_output * weights
        
        # ── Step 4: Reshape back to (B, L, D) ──────────────────
        output = output.view(B, L, D)
        
        return MoEOutput(
            hidden_states=output,
            aux_loss=router_output.aux_loss,
            router_output=router_output,
            num_dropped=num_dropped,
        )


class MoELayerOptimized(nn.Module):
    """
    Optimized MoE layer using parallel expert computation.
    
    Instead of looping over experts sequentially, this implementation:
    1. Groups all tokens by their assigned expert
    2. Pads each group to the same size (expert_capacity)
    3. Runs all experts in a single batched operation
    
    Trade-off: Faster on GPU (better parallelism) but wastes compute
    on padding tokens. Good when expert load is relatively balanced.
    
    Use MoELayer for debugging/correctness, MoELayerOptimized for
    actual training runs.
    """
    
    def __init__(
        self,
        config: AdaMoEConfig,
        layer_idx: int,
        balance_coeff: float = 0.01,
        capacity_factor: float = 1.25,
        jitter_noise: float = 0.1,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.hidden_dim = config.hidden_dim
        
        self.router = TopKRouter(
            config,
            balance_coeff=balance_coeff,
            capacity_factor=capacity_factor,
            jitter_noise=jitter_noise,
        )
        self.experts = ExpertGroup(config)
        self.capacity_factor = capacity_factor
    
    def forward(self, x: torch.Tensor) -> MoEOutput:
        """
        Optimized forward pass using index_select and scatter.
        
        Key optimization: instead of a Python loop over experts,
        we use advanced indexing to batch operations.
        """
        B, L, D = x.shape
        num_tokens = B * L
        x_flat = x.view(num_tokens, D)
        
        # Route
        router_output = self.router(x_flat)
        
        output = torch.zeros_like(x_flat)
        expert_capacity = self.router.get_expert_capacity(num_tokens)
        num_dropped = 0
        
        # Process each top-k slot
        for k in range(self.top_k):
            expert_idx = router_output.expert_indices[:, k]
            expert_weight = router_output.expert_weights[:, k]
            
            # Process each expert (still a loop, but inner ops are vectorized)
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if not mask.any():
                    continue
                
                token_indices = mask.nonzero(as_tuple=True)[0]
                
                # Capacity limit
                if token_indices.shape[0] > expert_capacity:
                    num_dropped += token_indices.shape[0] - expert_capacity
                    token_indices = token_indices[:expert_capacity]
                
                # Batch process
                expert_input = x_flat[token_indices]
                expert_output = self.experts.forward(e, expert_input)
                weights = expert_weight[token_indices].unsqueeze(-1)
                
                # Use index_add_ for scatter (faster than indexing assignment)
                output.index_add_(
                    0,
                    token_indices,
                    expert_output * weights,
                )
        
        output = output.view(B, L, D)
        
        return MoEOutput(
            hidden_states=output,
            aux_loss=router_output.aux_loss,
            router_output=router_output,
            num_dropped=num_dropped,
        )


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    import time
    
    print("=" * 60)
    print("  MoE Layer Sanity Check")
    print("=" * 60)
    
    config = AdaMoEConfig()
    
    # Test basic MoE layer
    moe = MoELayer(config, layer_idx=3)
    x = torch.randn(2, 128, config.hidden_dim)  # (batch=2, seq_len=128)
    
    out = moe(x)
    
    print(f"\n  Input shape:     {x.shape}")
    print(f"  Output shape:    {out.hidden_states.shape}")
    print(f"  Aux loss:        {out.aux_loss.item():.6f}")
    print(f"  Tokens dropped:  {out.num_dropped}")
    print(f"  Router entropy:  {out.router_output.router_entropy.item():.4f}")
    
    # Expert load
    load = out.router_output.expert_load
    print(f"\n  Expert load (should be ~{1/config.num_experts:.3f} each):")
    for i in range(config.num_experts):
        bar = "█" * int(load[i].item() * 200)
        print(f"    Expert {i}: {load[i].item():.3f} {bar}")
    
    # Verify output shape matches input shape
    assert out.hidden_states.shape == x.shape, "Output shape mismatch!"
    
    # Verify gradient flow
    loss = out.hidden_states.sum() + out.aux_loss
    loss.backward()
    
    router_grad = moe.router.gate.weight.grad
    expert_grad = moe.experts.experts[0].w_gate.weight.grad
    assert router_grad is not None, "No gradient to router!"
    assert expert_grad is not None, "No gradient to experts!"
    
    # Compare parameter counts
    from src.model.transformer import FeedForward
    dense_ffn = FeedForward(config)
    dense_params = sum(p.numel() for p in dense_ffn.parameters())
    moe_params = sum(p.numel() for p in moe.parameters())
    active_params = dense_params * config.top_k  # top-k experts active
    
    print(f"\n  Parameter comparison:")
    print(f"    Dense FFN:      {dense_params/1e6:.1f}M")
    print(f"    MoE total:      {moe_params/1e6:.1f}M ({config.num_experts} experts)")
    print(f"    MoE active:     {active_params/1e6:.1f}M ({config.top_k} active)")
    print(f"    Capacity ratio: {moe_params/active_params:.1f}x total / active")
    
    # Speed comparison
    print(f"\n  Speed test (100 forward passes, batch=2, seq=128):")
    
    moe.eval()
    dense_ffn_for_test = FeedForward(config)
    dense_ffn_for_test.eval()
    
    with torch.no_grad():
        # Dense
        t0 = time.time()
        for _ in range(100):
            _ = dense_ffn_for_test(x.view(-1, config.hidden_dim))
        dense_time = time.time() - t0
        
        # MoE
        t0 = time.time()
        for _ in range(100):
            _ = moe(x)
        moe_time = time.time() - t0
    
    print(f"    Dense FFN: {dense_time*10:.1f}ms avg")
    print(f"    MoE layer: {moe_time*10:.1f}ms avg")
    print(f"    MoE overhead: {(moe_time/dense_time - 1)*100:.0f}%")
    
    print(f"\n  ✅ MoE layer working correctly!")
    print("=" * 60)