"""
AdaMoE: Expert Networks
=================================
Each expert is a SwiGLU FFN — identical architecture to the dense FFN,
but now we have N of them per MoE layer.

Design decision: All experts share the same architecture but have
INDEPENDENT weights. This is the standard approach (Switch Transformer,
Mixtral, DeepSeek-MoE). Heterogeneous expert sizes are possible but
add complexity without clear gains at this scale.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import AdaMoEConfig


class Expert(nn.Module):
    """
    Single expert: a SwiGLU feed-forward network.
        
    Each expert has its own independent weights (~8M params at default config).
    With 8 experts per layer and 6 MoE layers, total expert params ≈ 384M.
    But only top-k=2 experts are active per token → ~16M active FFN params.
    
    This is the key MoE efficiency win: total capacity is 8x but compute is 2x.
    """
    
    def __init__(self, config: AdaMoEConfig, expert_id: int = 0):
        super().__init__()
        self.expert_id = expert_id
        
        self.w_gate = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.w_up   = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.w_down = nn.Linear(config.intermediate_dim, config.hidden_dim, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (num_tokens, hidden_dim) — only tokens routed to this expert
        Returns:
            (num_tokens, hidden_dim)
        """
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ExpertGroup(nn.Module):
    """
    Collection of N experts for one MoE layer.
    
    This wraps experts into a ModuleList for clean parameter management.
    The actual routing/dispatching is handled by MoELayer.
    
    Why a separate class:
    - Clean parameter namespacing (easy to count expert params)
    - Makes it simple to freeze/prune individual experts 
    - Serialization-friendly for checkpointing
    """
    
    def __init__(self, config: AdaMoEConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.experts = nn.ModuleList([
            Expert(config, expert_id=i)
            for i in range(config.num_experts)
        ])
    
    def forward(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Run a specific expert on its assigned tokens."""
        return self.experts[expert_idx](x)
    
    def count_params(self) -> int:
        """Total parameters across all experts."""
        return sum(p.numel() for p in self.parameters())
    
    def expert_param_count(self) -> int:
        """Parameters per individual expert."""
        return sum(p.numel() for p in self.experts[0].parameters())