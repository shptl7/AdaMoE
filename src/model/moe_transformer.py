"""
AdaMoE: MoE Transformer
==================================

Architecture:
    Layer 0:  Dense (Attention + FFN)
    Layer 1:  Dense
    Layer 2:  Dense
    Layer 3:  MoE  (Attention + MoE-FFN with 8 experts, top-2)
    Layer 4:  MoE
    Layer 5:  MoE
    Layer 6:  MoE
    Layer 7:  MoE
    Layer 8:  MoE
    Layer 9:  Dense
    Layer 10: Dense
    Layer 11: Dense

Design rationale:
    - First/last layers stay dense (they handle low-level token processing
      and final prediction — specialization is less useful here)
    - Middle layers become MoE (this is where semantic processing and
      knowledge storage happens — exactly where expert specialization shines)
    - This follows DeepSeek-MoE and Mixtral design patterns

Parameter count:
    Dense layers (6):  6 × (attn: ~4M + ffn: ~8M)   ≈  72M
    MoE layers (6):    6 × (attn: ~4M + moe: ~65M)   ≈ 414M
    Embedding + head:                                  ≈  33M
    ──────────────────────────────────────────────────────────
    Total:                                             ≈ 519M
    Active per token:  6 × 12M + 6 × (4M + 2×8M)     ≈ 192M
    
    So: 519M total params but only ~192M active per token.
    The model has 2.7x more capacity than a dense model of the same
    computational cost. This is the MoE efficiency win.
"""

import math
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import (
    AdaMoEConfig,
    RMSNorm,
    Attention,
    FeedForward,
)
from src.model.moe_layer import MoELayer, MoEOutput


class MoETransformerBlock(nn.Module):
    """
    Transformer block with MoE feed-forward layer.
    
    Structurally identical to TransformerBlock, but the FFN is replaced
    with an MoE layer. The attention mechanism is unchanged.
    
    The forward() signature changes slightly: it now returns both
    the hidden states AND the MoE auxiliary loss.
    """
    
    def __init__(self, config: AdaMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = True
        
        # Attention (same as dense)
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = Attention(config)
        
        # MoE feed-forward (replaces dense FFN)
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = MoELayer(
            config,
            layer_idx=layer_idx,
            balance_coeff=0.01,
            capacity_factor=1.25,
            jitter_noise=0.1,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        """
        Returns:
            (hidden_states, moe_output)
            where moe_output contains aux_loss and routing metadata
        """
        # Pre-Norm Attention (same as dense)
        x = x + self.attn(self.attn_norm(x), attention_mask)
        
        # Pre-Norm MoE FFN
        moe_out = self.ffn(self.ffn_norm(x))
        x = x + moe_out.hidden_states
        
        return x, moe_out


class DenseTransformerBlock(nn.Module):
    """
    Standard dense transformer block (for non-MoE layers).
    
    Returns a tuple (hidden_states, None) to match the MoE block signature.
    This keeps the main model forward() clean without if/else per layer.
    """
    
    def __init__(self, config: AdaMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = False
        
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = Attention(config)
        
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = FeedForward(config)
    
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Returns (hidden_states, None) to match MoE block signature."""
        x = x + self.attn(self.attn_norm(x), attention_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x, None


class MoETransformer(nn.Module):
    """
    Complete MoE Transformer for language modeling.
    
    This extends DenseTransformer by:
    1. Replacing FFN → MoE in selected layers
    2. Collecting auxiliary losses from all MoE layers
    3. Tracking per-layer routing metadata for logging
    
    The total loss becomes:
        L_total = L_lm + Σ_layer(L_aux_layer)
    
    Usage:
        config = AdaMoEConfig()
        model = MoETransformer(config)
        out = model(input_ids, labels=labels)
        
        total_loss = out["loss"]  # already includes aux losses
        aux_loss = out["aux_loss"]  # aux component only (for logging)
        routing_data = out["routing_data"]  # per-layer expert stats
    """
    
    def __init__(self, config: AdaMoEConfig):
        super().__init__()
        self.config = config
        
        # Token embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        
        # Build layers: some dense, some MoE
        self.layers = nn.ModuleList()
        for i in range(config.num_layers):
            if i in config.moe_layers:
                self.layers.append(MoETransformerBlock(config, layer_idx=i))
            else:
                self.layers.append(DenseTransformerBlock(config, layer_idx=i))
        
        # Final normalization
        self.final_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        
        # LM head (tied with embeddings)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        self._apply_scaled_init()
        
        # Report
        total, active = self._count_params()
        n_moe = sum(1 for l in self.layers if l.is_moe)
        n_dense = len(self.layers) - n_moe
        print(f"MoE Transformer initialized:")
        print(f"  {total/1e6:.1f}M total params | {active/1e6:.1f}M active per token")
        print(f"  {n_moe} MoE layers ({config.num_experts} experts, top-{config.top_k})")
        print(f"  {n_dense} dense layers")
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def _apply_scaled_init(self):
        """Scale output projections by 1/sqrt(2*num_layers)."""
        scale = (2 * self.config.num_layers) ** -0.5
        for layer in self.layers:
            # Attention output projection
            torch.nn.init.normal_(
                layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale
            )
            # FFN output projection(s)
            if layer.is_moe:
                # Scale each expert's output projection
                for expert in layer.ffn.experts.experts:
                    torch.nn.init.normal_(
                        expert.w_down.weight, mean=0.0, std=0.02 * scale
                    )
            else:
                torch.nn.init.normal_(
                    layer.ffn.w_down.weight, mean=0.0, std=0.02 * scale
                )
    
    def _count_params(self) -> tuple:
        """
        Returns (total_params, active_params_per_token).
        
        Active params: for MoE layers, only count top-k expert params
        (not all N experts), since only top-k run per token.
        """
        total = sum(p.numel() for p in self.parameters())
        
        # Active = total - (inactive expert params)
        inactive_expert_params = 0
        for layer in self.layers:
            if layer.is_moe:
                expert_params = layer.ffn.experts.expert_param_count()
                # N experts total, top-k active
                inactive = expert_params * (self.config.num_experts - self.config.top_k)
                inactive_expert_params += inactive
        
        active = total - inactive_expert_params
        return total, active
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass.
        
        Returns dict with:
            - logits: (batch, seq_len, vocab_size)
            - loss: total loss (LM + auxiliary) if labels provided
            - lm_loss: language modeling loss only
            - aux_loss: total auxiliary loss from all MoE layers
            - routing_data: per-layer routing statistics (for logging/dashboard)
            - hidden_states: final hidden representations
        """
        B, L = input_ids.shape
        
        # Token embeddings
        h = self.tok_emb(input_ids)
        
        # Collect auxiliary losses and routing data from all MoE layers
        total_aux_loss = torch.tensor(0.0, device=input_ids.device)
        routing_data = {}
        total_dropped = 0
        
        # Pass through transformer layers
        for layer in self.layers:
            h, moe_out = layer(h, attention_mask)
            
            if moe_out is not None:
                # Accumulate auxiliary loss
                total_aux_loss = total_aux_loss + moe_out.aux_loss
                total_dropped += moe_out.num_dropped
                
                # Store routing metadata for this layer
                routing_data[layer.layer_idx] = {
                    "expert_load": moe_out.router_output.expert_load,
                    "router_entropy": moe_out.router_output.router_entropy,
                    "aux_loss": moe_out.aux_loss.detach(),
                    "num_dropped": moe_out.num_dropped,
                }
        
        # Final norm + LM head
        h = self.final_norm(h)
        logits = self.lm_head(h)
        
        result = {
            "logits": logits,
            "hidden_states": h,
            "aux_loss": total_aux_loss,
            "routing_data": routing_data,
            "total_dropped": total_dropped,
        }
        
        # Compute loss
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            result["lm_loss"] = lm_loss
            # Total loss = LM loss + auxiliary losses
            result["loss"] = lm_loss + total_aux_loss
        
        return result
    
    def get_routing_summary(self, routing_data: dict) -> dict:
        """
        Aggregate routing statistics across all MoE layers.
        
        Returns a flat dict suitable for wandb logging:
            {
                "routing/layer_3/expert_0_load": 0.13,
                "routing/layer_3/entropy": 2.05,
                "routing/avg_entropy": 2.01,
                "routing/total_dropped": 15,
                ...
            }
        """
        summary = {}
        entropies = []
        loads_all = []
        
        for layer_idx, data in routing_data.items():
            prefix = f"routing/layer_{layer_idx}"
            
            # Per-expert load
            for e, load_val in enumerate(data["expert_load"]):
                summary[f"{prefix}/expert_{e}_load"] = load_val.item()
            
            # Layer entropy
            entropy = data["router_entropy"].item()
            summary[f"{prefix}/entropy"] = entropy
            entropies.append(entropy)
            
            # Layer aux loss
            summary[f"{prefix}/aux_loss"] = data["aux_loss"].item()
            
            # Dropped tokens
            summary[f"{prefix}/num_dropped"] = data["num_dropped"]
            
            loads_all.append(data["expert_load"])
        
        # Aggregates
        if entropies:
            summary["routing/avg_entropy"] = sum(entropies) / len(entropies)
            summary["routing/min_entropy"] = min(entropies)
            
            # Load imbalance: std of expert loads across all layers
            all_loads = torch.stack(loads_all)  # (num_moe_layers, num_experts)
            summary["routing/load_std"] = all_loads.std().item()
            summary["routing/load_max"] = all_loads.max().item()
            summary["routing/load_min"] = all_loads.min().item()
        
        summary["routing/total_dropped"] = sum(
            d["num_dropped"] for d in routing_data.values()
        )
        
        return summary
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> torch.Tensor:
        """Autoregressive generation (not optimized, for testing only)."""
        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -self.config.max_seq_len:]
            out = self(idx_cond)
            logits = out["logits"][:, -1, :] / temperature
            
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids
    
    def count_params(self) -> dict:
        """Detailed parameter breakdown."""
        counts = {
            "embedding": self.tok_emb.weight.numel(),
            "attention": 0,
            "dense_ffn": 0,
            "moe_router": 0,
            "moe_experts": 0,
            "norm": 0,
        }
        
        for layer in self.layers:
            counts["attention"] += sum(
                p.numel() for _, p in layer.attn.named_parameters()
            )
            # Fix: properly count attention params
            attn_params = sum(p.numel() for _, p in layer.attn.named_parameters())
            counts["attention"] = counts.get("attention", 0)
            
            if layer.is_moe:
                counts["moe_router"] += sum(
                    p.numel() for p in layer.ffn.router.parameters()
                )
                counts["moe_experts"] += sum(
                    p.numel() for p in layer.ffn.experts.parameters()
                )
            else:
                counts["dense_ffn"] += sum(
                    p.numel() for p in layer.ffn.parameters()
                )
            
            counts["norm"] += layer.attn_norm.weight.numel()
            counts["norm"] += layer.ffn_norm.weight.numel()
        
        counts["final_norm"] = self.final_norm.weight.numel()
        
        # Recount attention properly
        counts["attention"] = 0
        for layer in self.layers:
            counts["attention"] += sum(
                p.numel() for _, p in layer.attn.named_parameters()
            )
        
        counts["total"] = sum(p.numel() for p in self.parameters())
        
        total, active = self._count_params()
        counts["total_active"] = active
        
        return counts


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  MoE Transformer Sanity Check")
    print("=" * 60)
    
    config = AdaMoEConfig()
    model = MoETransformer(config)
    
    # Parameter breakdown
    counts = model.count_params()
    print(f"\n  Parameter breakdown:")
    for k, v in counts.items():
        print(f"    {k:>20s}: {v/1e6:>8.2f}M")
    
    # Forward pass
    batch_size, seq_len = 2, 128
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    out = model(input_ids, labels=input_ids)
    
    print(f"\n  Forward pass:")
    print(f"    Logits shape: {out['logits'].shape}")
    print(f"    LM loss:      {out['lm_loss'].item():.4f}")
    print(f"    Aux loss:     {out['aux_loss'].item():.6f}")
    print(f"    Total loss:   {out['loss'].item():.4f}")
    print(f"    Tokens dropped: {out['total_dropped']}")
    
    # Expected init loss
    expected = math.log(config.vocab_size)
    print(f"    Expected init: ~{expected:.4f}")
    
    # Routing summary
    summary = model.get_routing_summary(out["routing_data"])
    print(f"\n  Routing summary:")
    print(f"    Avg entropy:    {summary.get('routing/avg_entropy', 0):.4f} "
          f"(max: {math.log(config.num_experts):.4f})")
    print(f"    Load std:       {summary.get('routing/load_std', 0):.4f}")
    print(f"    Total dropped:  {summary.get('routing/total_dropped', 0)}")
    
    # Gradient flow check
    out["loss"].backward()
    
    moe_layer = model.layers[3]  # first MoE layer
    router_grad = moe_layer.ffn.router.gate.weight.grad
    expert_grad = moe_layer.ffn.experts.experts[0].w_gate.weight.grad
    
    assert router_grad is not None, "No gradient to router!"
    assert expert_grad is not None, "No gradient to expert!"
    print(f"\n  ✅ Gradient flow verified through router and experts!")
    
    # Generation test
    prompt = torch.randint(0, config.vocab_size, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20)
    print(f"  ✅ Generation works: {prompt.shape[1]} → {generated.shape[1]} tokens")
    
    print(f"\n  ✅ MoE Transformer ready for training!")
    print("=" * 60)