"""
AdaMoE: Adaptive MoE Transformer
==========================================
The complete model with criticality-aware routing.

This file contains:
    1. AdaptiveMoELayer — MoE layer using AdaptiveRouter + gradient tracking
    2. AdaMoETransformerBlock — transformer block with adaptive MoE
    3. AdaMoETransformer — full model with CriticalityEstimator

Key changes from MoETransformer:
    - Router is now AdaptiveRouter (criticality-biased gating, expert dropout)
    - Per-expert capacity is adaptive (critical experts get more)
    - Criticality estimator runs alongside training, updating each step
    - Gradient hooks capture per-expert importance signals
    - Extra logging: criticality scores, super expert counts, capacity usage

The model is designed for easy ablation: each AdaMoE feature can be
toggled via config flags. This produces the 6-row ablation table
from the project plan.
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import (
    AdaMoEConfig,
    RMSNorm,
    Attention,
    FeedForward,
)
from src.model.expert import ExpertGroup
from src.model.adaptive_router import AdaptiveRouter, AdaptiveRouterOutput
from src.model.criticality import (
    CriticalityEstimator,
    ExpertGradientTracker,
    CriticalitySnapshot,
)
from src.model.moe_layer import MoEOutput


# =============================================================================
# AdaMoE Configuration Extension
# =============================================================================

@dataclass
class AdaMoEHyperparams:
    """
    Hyperparameters specific to the AdaMoE adaptive routing.
    These are the knobs for ablation studies.
    """
    # Criticality estimator
    ema_decay: float = 0.999             # EMA smoothing for criticality
    super_expert_k: float = 1.5          # std devs above mean = "super"
    criticality_warmup: int = 200        # steps before using criticality
    
    # Adaptive router
    beta: float = 0.3                    # Capacity adaptation strength
    gamma: float = 1.0                   # Balance loss criticality weighting
    delta: float = 0.1                   # Expert dropout strength
    
    # Feature flags (for ablation table)
    use_criticality_bias: bool = True
    use_adaptive_capacity: bool = True
    use_modified_loss: bool = True
    use_expert_dropout: bool = True
    uniform_dropout: bool = False        # dropout not targeted by criticality (control)
    
    # Standard MoE params
    balance_coeff: float = 0.01
    capacity_factor: float = 1.25
    jitter_noise: float = 0.1


# =============================================================================
# Adaptive MoE Layer
# =============================================================================

class AdaptiveMoELayer(nn.Module):
    """
    MoE layer with criticality-aware adaptive routing.
    
    Compared to standard MoELayer:
    1. Uses AdaptiveRouter (criticality bias, expert dropout, modified loss)
    2. Per-expert capacity allocation based on criticality
    3. Registers gradient hooks for criticality estimation
    4. Returns enriched metadata for logging
    
    The gradient tracking works as follows:
    - During forward: we register a backward hook on each expert's output
    - During backward: hooks capture ||∂L/∂expert_output_i||
    - After backward: trainer calls update_criticality() with the norms
    
    This adds negligible overhead (just storing a scalar per expert per step).
    """
    
    def __init__(
        self,
        config: AdaMoEConfig,
        layer_idx: int,
        hyperparams: AdaMoEHyperparams,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.hidden_dim = config.hidden_dim
        
        # Adaptive router
        self.router = AdaptiveRouter(
            config,
            balance_coeff=hyperparams.balance_coeff,
            capacity_factor=hyperparams.capacity_factor,
            jitter_noise=hyperparams.jitter_noise,
            beta=hyperparams.beta,
            gamma=hyperparams.gamma,
            delta=hyperparams.delta,
            use_criticality_bias=hyperparams.use_criticality_bias,
            use_adaptive_capacity=hyperparams.use_adaptive_capacity,
            use_modified_loss=hyperparams.use_modified_loss,
            use_expert_dropout=hyperparams.use_expert_dropout,
            uniform_dropout=hyperparams.uniform_dropout,
        )
        
        # Experts
        self.experts = ExpertGroup(config)
        
        # Gradient tracker (for criticality estimation)
        self.grad_tracker = ExpertGradientTracker(config.num_experts)
    
    def forward(self, x: torch.Tensor) -> MoEOutput:
        """
        Forward pass with adaptive routing and gradient tracking.
        """
        B, L, D = x.shape
        num_tokens = B * L
        x_flat = x.view(num_tokens, D)
        
        # ── Route tokens ────────────────────────────────────────
        router_output = self.router(x_flat)

        # Get per-expert adaptive capacity. Materialize to a Python list once
        # so the inner dispatch loop avoids per-step GPU→CPU syncs.
        capacities = self.router.get_expert_capacity(num_tokens)
        capacity_list = capacities.tolist()

        # ── Dispatch to experts with gradient tracking ──────────
        output = torch.zeros_like(x_flat)
        tokens_per_expert = [0] * self.num_experts
        num_dropped = 0

        # Reset gradient tracker for this forward pass
        self.grad_tracker.reset()

        # Get dropout mask (if active). Pre-materialize to avoid bool-tensor
        # indexing and host syncs inside the loop.
        dropout_mask = router_output.expert_dropout_mask
        keep_list = (
            dropout_mask.tolist() if dropout_mask is not None else None
        )

        for k in range(self.top_k):
            expert_idx = router_output.expert_indices[:, k]
            expert_weight = router_output.expert_weights[:, k]

            for e in range(self.num_experts):
                # Skip dropped experts
                if keep_list is not None and not keep_list[e]:
                    continue

                mask = (expert_idx == e)
                if not mask.any():
                    continue

                token_indices = mask.nonzero(as_tuple=True)[0]

                # Adaptive capacity check
                remaining = capacity_list[e] - tokens_per_expert[e]

                if remaining <= 0:
                    num_dropped += token_indices.shape[0]
                    continue

                if token_indices.shape[0] > remaining:
                    num_dropped += token_indices.shape[0] - remaining
                    token_indices = token_indices[:remaining]

                tokens_per_expert[e] += token_indices.shape[0]
                
                # Process through expert
                expert_input = x_flat[token_indices]
                expert_output = self.experts.forward(e, expert_input)
                
                # Register gradient hook for criticality estimation
                # This captures ||∂L/∂expert_output|| during backward
                self.grad_tracker.register(e, expert_output)
                
                # Weighted contribution
                weights = expert_weight[token_indices].unsqueeze(-1)
                output[token_indices] += expert_output * weights
        
        output = output.view(B, L, D)
        
        # Attach adaptive capacity info to router output
        router_output.adaptive_capacities = capacities
        
        return MoEOutput(
            hidden_states=output,
            aux_loss=router_output.aux_loss,
            router_output=router_output,
            num_dropped=num_dropped,
        )
    
    def get_expert_grad_norms(self) -> torch.Tensor:
        """
        Retrieve gradient norms captured during backward pass.
        Call this AFTER loss.backward().
        
        Returns:
            (num_experts,) tensor of gradient L2 norms
        """
        return self.grad_tracker.get_grad_norms(
            device=next(self.parameters()).device
        )


# =============================================================================
# AdaMoE Transformer Block
# =============================================================================

class AdaMoETransformerBlock(nn.Module):
    """Transformer block with adaptive MoE feed-forward."""
    
    def __init__(
        self,
        config: AdaMoEConfig,
        layer_idx: int,
        hyperparams: AdaMoEHyperparams,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = True
        
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = Attention(config)
        
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = AdaptiveMoELayer(config, layer_idx, hyperparams)
    
    def forward(self, x, attention_mask=None):
        x = x + self.attn(self.attn_norm(x), attention_mask)
        moe_out = self.ffn(self.ffn_norm(x))
        x = x + moe_out.hidden_states
        return x, moe_out


class DenseBlock(nn.Module):
    """Dense transformer block (for non-MoE layers). Returns (x, None)."""
    
    def __init__(self, config: AdaMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = False
        
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = Attention(config)
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = FeedForward(config)
    
    def forward(self, x, attention_mask=None):
        x = x + self.attn(self.attn_norm(x), attention_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x, None


# =============================================================================
# Full AdaMoE Transformer
# =============================================================================

class AdaMoETransformer(nn.Module):
    """
    Complete AdaMoE Transformer with criticality-aware routing.
    
    This is the main model class. It combines:
    - Dense layers (first/last) for low-level processing
    - Adaptive MoE layers (middle) with criticality-aware routing
    - CriticalityEstimator that runs alongside training
    
    Training loop integration:
        model = AdaMoETransformer(config, hyperparams)
        
        for batch in data:
            out = model(input_ids, labels=labels)
            out["loss"].backward()
            
            # After backward: update criticality estimates
            model.update_criticality()
            
            optimizer.step()
    
    The update_criticality() call is the only addition to a standard
    training loop. It reads gradient hooks and updates the estimator.
    """
    
    def __init__(
        self,
        config: AdaMoEConfig,
        hyperparams: Optional[AdaMoEHyperparams] = None,
    ):
        super().__init__()
        self.config = config
        self.hyperparams = hyperparams or AdaMoEHyperparams()
        
        # Token embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        
        # Build layers
        self.layers = nn.ModuleList()
        for i in range(config.num_layers):
            if i in config.moe_layers:
                self.layers.append(
                    AdaMoETransformerBlock(config, i, self.hyperparams)
                )
            else:
                self.layers.append(DenseBlock(config, i))
        
        # Final norm + LM head
        self.final_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        
        # ── Criticality Estimator ───────────────────────────────
        self.criticality_estimator = CriticalityEstimator(
            num_experts=config.num_experts,
            num_moe_layers=len(config.moe_layers),
            moe_layer_indices=config.moe_layers,
            ema_decay=self.hyperparams.ema_decay,
            super_expert_k=self.hyperparams.super_expert_k,
            warmup_steps=self.hyperparams.criticality_warmup,
        )
        
        # Initialize weights
        self.apply(self._init_weights)
        self._apply_scaled_init()
        
        # Report
        total, active = self._count_params()
        n_moe = sum(1 for l in self.layers if l.is_moe)
        print(f"AdaMoE Transformer initialized:")
        print(f"  {total/1e6:.1f}M total | {active/1e6:.1f}M active per token")
        print(f"  {n_moe} adaptive MoE layers | {len(self.layers)-n_moe} dense layers")
        print(f"  Hyperparams: β={self.hyperparams.beta} γ={self.hyperparams.gamma} "
              f"δ={self.hyperparams.delta}")
        features = []
        if self.hyperparams.use_criticality_bias: features.append("crit_bias")
        if self.hyperparams.use_adaptive_capacity: features.append("adapt_cap")
        if self.hyperparams.use_modified_loss: features.append("mod_loss")
        if self.hyperparams.use_expert_dropout:
            features.append("expert_drop_uniform" if self.hyperparams.uniform_dropout else "expert_drop")
        print(f"  Active features: {', '.join(features) if features else 'NONE (baseline)'}")
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def _apply_scaled_init(self):
        scale = (2 * self.config.num_layers) ** -0.5
        for layer in self.layers:
            torch.nn.init.normal_(
                layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale
            )
            if layer.is_moe:
                for expert in layer.ffn.experts.experts:
                    torch.nn.init.normal_(
                        expert.w_down.weight, mean=0.0, std=0.02 * scale
                    )
            else:
                torch.nn.init.normal_(
                    layer.ffn.w_down.weight, mean=0.0, std=0.02 * scale
                )
    
    def _count_params(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for layer in self.layers:
            if layer.is_moe:
                expert_params = layer.ffn.experts.expert_param_count()
                inactive += expert_params * (self.config.num_experts - self.config.top_k)
        return total, total - inactive
    
    def _sync_criticality_to_routers(self):
        """
        Push latest criticality scores from estimator to each router.
        Called at the start of each forward pass.
        """
        for layer in self.layers:
            if layer.is_moe:
                crit = self.criticality_estimator.get_criticality(layer.layer_idx)
                layer.ffn.router.set_criticality(crit)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass with criticality-aware routing.
        
        Returns everything needed for training + logging + dashboard.
        """
        B, L = input_ids.shape
        
        # Sync criticality scores to routers
        self._sync_criticality_to_routers()
        
        # Token embeddings
        h = self.tok_emb(input_ids)
        
        # Pass through layers
        total_aux_loss = torch.tensor(0.0, device=input_ids.device)
        routing_data = {}
        total_dropped = 0
        
        for layer in self.layers:
            h, moe_out = layer(h, attention_mask)
            
            if moe_out is not None:
                total_aux_loss = total_aux_loss + moe_out.aux_loss
                total_dropped += moe_out.num_dropped
                
                # Get criticality snapshot for this layer
                crit_snap = self.criticality_estimator.get_snapshot(
                    layer.layer_idx
                )
                
                routing_data[layer.layer_idx] = {
                    "expert_load": moe_out.router_output.expert_load,
                    "router_entropy": moe_out.router_output.router_entropy,
                    "aux_loss": moe_out.aux_loss.detach(),
                    "num_dropped": moe_out.num_dropped,
                    "criticality_scores": crit_snap.criticality_scores,
                    "is_super_expert": crit_snap.is_super_expert,
                    "gradient_magnitudes": crit_snap.gradient_magnitudes,
                    "adaptive_capacities": (
                        moe_out.router_output.adaptive_capacities.cpu()
                        if moe_out.router_output.adaptive_capacities is not None
                        else None
                    ),
                    "expert_dropout_mask": (
                        moe_out.router_output.expert_dropout_mask.cpu()
                        if moe_out.router_output.expert_dropout_mask is not None
                        else None
                    ),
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
        
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            result["lm_loss"] = lm_loss
            result["loss"] = lm_loss + total_aux_loss
        
        return result
    
    def update_criticality_with_routing(self, routing_data: dict):
        """
        Update criticality estimates using gradient norms from the backward
        pass and actual routing utilization from the forward pass.

        MUST be called after loss.backward() and before optimizer.step().

        Usage:
            out = model(batch)
            out["loss"].backward()
            model.update_criticality_with_routing(out["routing_data"])
            optimizer.step()
        """
        for layer in self.layers:
            if not layer.is_moe:
                continue
            
            grad_norms = layer.ffn.get_expert_grad_norms()
            
            # Get actual utilization from routing data
            if layer.layer_idx in routing_data:
                utilization = routing_data[layer.layer_idx]["expert_load"]
                if isinstance(utilization, torch.Tensor):
                    utilization = utilization.to(grad_norms.device)
                else:
                    utilization = torch.ones(self.config.num_experts,
                                             device=grad_norms.device) / self.config.num_experts
            else:
                utilization = torch.ones(self.config.num_experts,
                                         device=grad_norms.device) / self.config.num_experts
            
            self.criticality_estimator.update(
                layer_idx=layer.layer_idx,
                expert_grad_norms=grad_norms,
                expert_utilization=utilization,
            )
    
    def get_routing_summary(self, routing_data: dict) -> dict:
        """
        Extended routing summary with criticality data.
        For wandb logging and dashboard.
        """
        summary = {}
        entropies = []
        loads_all = []
        
        for layer_idx, data in routing_data.items():
            prefix = f"routing/layer_{layer_idx}"
            
            # Standard metrics
            for e, load_val in enumerate(data["expert_load"]):
                summary[f"{prefix}/expert_{e}_load"] = load_val.item()
            
            entropy = data["router_entropy"].item()
            summary[f"{prefix}/entropy"] = entropy
            entropies.append(entropy)
            summary[f"{prefix}/aux_loss"] = data["aux_loss"].item()
            summary[f"{prefix}/num_dropped"] = data["num_dropped"]
            
            loads_all.append(data["expert_load"])
            
            if "criticality_scores" in data and data["criticality_scores"] is not None:
                crit = data["criticality_scores"]
                for e in range(len(crit)):
                    summary[f"{prefix}/expert_{e}_criticality"] = crit[e].item()
                
                # Super expert count
                if "is_super_expert" in data and data["is_super_expert"] is not None:
                    n_super = data["is_super_expert"].sum().item()
                    summary[f"{prefix}/num_super_experts"] = n_super
                
                summary[f"{prefix}/criticality_std"] = crit.std().item()
                summary[f"{prefix}/criticality_max"] = crit.max().item()
            
            # Adaptive capacity range
            if "adaptive_capacities" in data and data["adaptive_capacities"] is not None:
                caps = data["adaptive_capacities"]
                summary[f"{prefix}/capacity_min"] = caps.min().item()
                summary[f"{prefix}/capacity_max"] = caps.max().item()
                summary[f"{prefix}/capacity_ratio"] = (
                    caps.max().item() / max(caps.min().item(), 1)
                )
            
            # Expert dropout count
            if "expert_dropout_mask" in data and data["expert_dropout_mask"] is not None:
                n_dropped = (~data["expert_dropout_mask"]).sum().item()
                summary[f"{prefix}/experts_dropped"] = n_dropped
        
        # Aggregates
        if entropies:
            summary["routing/avg_entropy"] = sum(entropies) / len(entropies)
            summary["routing/min_entropy"] = min(entropies)
            all_loads = torch.stack(loads_all)
            summary["routing/load_std"] = all_loads.std().item()
            summary["routing/load_max"] = all_loads.max().item()
            summary["routing/load_min"] = all_loads.min().item()
        
        summary["routing/total_dropped"] = sum(
            d["num_dropped"] for d in routing_data.values()
        )
        
        # Total super experts across all layers
        total_super = sum(
            d.get("is_super_expert", torch.zeros(1)).sum().item()
            for d in routing_data.values()
            if d.get("is_super_expert") is not None
        )
        summary["routing/total_super_experts"] = total_super
        
        return summary
    
    def get_criticality_snapshots(self) -> Dict[int, CriticalitySnapshot]:
        """Get all criticality snapshots (for dashboard)."""
        return self.criticality_estimator.get_all_snapshots()
    
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=0.8, top_k=50):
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
        total, active = self._count_params()
        counts = {"total": total, "total_active": active}
        
        counts["embedding"] = self.tok_emb.weight.numel()
        counts["attention"] = sum(
            sum(p.numel() for _, p in layer.attn.named_parameters())
            for layer in self.layers
        )
        counts["moe_experts"] = sum(
            sum(p.numel() for p in layer.ffn.experts.parameters())
            for layer in self.layers if layer.is_moe
        )
        counts["moe_router"] = sum(
            sum(p.numel() for p in layer.ffn.router.parameters())
            for layer in self.layers if layer.is_moe
        )
        counts["dense_ffn"] = sum(
            sum(p.numel() for p in layer.ffn.parameters())
            for layer in self.layers if not layer.is_moe
        )
        counts["norm"] = self.final_norm.weight.numel() + sum(
            layer.attn_norm.weight.numel() + layer.ffn_norm.weight.numel()
            for layer in self.layers
        )
        
        return counts


# =============================================================================
# Factory function for ablation studies
# =============================================================================

def create_adamoe_model(
    config: Optional[AdaMoEConfig] = None,
    variant: str = "full",
    delta: Optional[float] = None,
) -> AdaMoETransformer:
    """
    Create AdaMoE model with a specific ablation variant.
    
    Variants (matching the ablation table in the project plan):
        "full"          → All features enabled (full AdaMoE)
        "no_bias"       → No criticality bias in routing
        "no_capacity"   → No adaptive capacity allocation
        "no_loss"       → Standard load-balance loss (no criticality weighting)
        "no_dropout"    → No expert dropout regularization
        "crit_only"     → Only criticality estimator, no routing changes
        "baseline"      → All disabled (equivalent to standard MoE)
        "uniform_drop"  → Full, but expert dropout is not criticality-targeted
                          (control: is pruning robustness just dropout?)
    
    delta, if given, overrides the variant's expert dropout strength. Dropout only
    acts in training, so evaluation can rebuild the model without it.
    """
    if config is None:
        config = AdaMoEConfig()
    
    variants = {
        "full": AdaMoEHyperparams(
            use_criticality_bias=True,
            use_adaptive_capacity=True,
            use_modified_loss=True,
            use_expert_dropout=True,
        ),
        "no_bias": AdaMoEHyperparams(
            use_criticality_bias=False,
            use_adaptive_capacity=True,
            use_modified_loss=True,
            use_expert_dropout=True,
        ),
        "no_capacity": AdaMoEHyperparams(
            use_criticality_bias=True,
            use_adaptive_capacity=False,
            use_modified_loss=True,
            use_expert_dropout=True,
        ),
        "no_loss": AdaMoEHyperparams(
            use_criticality_bias=True,
            use_adaptive_capacity=True,
            use_modified_loss=False,
            use_expert_dropout=True,
        ),
        "no_dropout": AdaMoEHyperparams(
            use_criticality_bias=True,
            use_adaptive_capacity=True,
            use_modified_loss=True,
            use_expert_dropout=False,
        ),
        "crit_only": AdaMoEHyperparams(
            use_criticality_bias=False,
            use_adaptive_capacity=False,
            use_modified_loss=False,
            use_expert_dropout=False,
        ),
        "baseline": AdaMoEHyperparams(
            use_criticality_bias=False,
            use_adaptive_capacity=False,
            use_modified_loss=False,
            use_expert_dropout=False,
        ),
        "uniform_drop": AdaMoEHyperparams(
            use_criticality_bias=True,
            use_adaptive_capacity=True,
            use_modified_loss=True,
            use_expert_dropout=True,
            uniform_dropout=True,
        ),
    }
    
    if variant not in variants:
        raise ValueError(f"Unknown variant '{variant}'. Choose from: {list(variants.keys())}")
    if delta is not None:
        variants[variant].delta = delta
    
    return AdaMoETransformer(config, variants[variant])


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  AdaMoE Transformer Sanity Check")
    print("=" * 60)
    
    config = AdaMoEConfig()
    
    # Test full variant
    print("\n  === Full AdaMoE ===")
    model = create_adamoe_model(config, variant="full")
    
    counts = model.count_params()
    print(f"\n  Parameters:")
    for k, v in counts.items():
        print(f"    {k:>20s}: {v/1e6:>8.2f}M")
    
    # Forward pass
    x = torch.randint(0, config.vocab_size, (2, 128))
    out = model(x, labels=x)
    
    print(f"\n  Forward pass:")
    print(f"    LM loss:      {out['lm_loss'].item():.4f}")
    print(f"    Aux loss:     {out['aux_loss'].item():.6f}")
    print(f"    Total loss:   {out['loss'].item():.4f}")
    print(f"    Dropped:      {out['total_dropped']}")
    
    # Backward + criticality update
    out["loss"].backward()
    model.update_criticality_with_routing(out["routing_data"])
    
    # Check criticality was updated
    snap = model.get_criticality_snapshots()
    print(f"\n  Criticality snapshots (after 1 step, still in warmup):")
    for layer_idx, s in list(snap.items())[:2]:
        print(f"    Layer {layer_idx}: scores={s.criticality_scores.tolist()[:4]}...")
    
    # Routing summary
    summary = model.get_routing_summary(out["routing_data"])
    print(f"\n  Routing summary:")
    print(f"    Avg entropy:       {summary.get('routing/avg_entropy', 0):.4f}")
    print(f"    Total super:       {summary.get('routing/total_super_experts', 0)}")
    print(f"    Total dropped:     {summary.get('routing/total_dropped', 0)}")
    
    # Gradient flow
    has_router_grad = any(
        layer.ffn.router.gate.weight.grad is not None
        for layer in model.layers if layer.is_moe
    )
    has_expert_grad = any(
        layer.ffn.experts.experts[0].w_gate.weight.grad is not None
        for layer in model.layers if layer.is_moe
    )
    print(f"\n  Gradient flow:")
    print(f"    Router: {'✅' if has_router_grad else '❌'}")
    print(f"    Experts: {'✅' if has_expert_grad else '❌'}")
    
    # Test ablation variants
    print(f"\n  === Ablation Variants ===")
    for variant in ["full", "no_bias", "no_dropout", "baseline"]:
        m = create_adamoe_model(config, variant=variant)
        o = m(x, labels=x)
        print(f"    {variant:>15s}: loss={o['loss'].item():.4f} aux={o['aux_loss'].item():.5f}")
    
    print(f"\n  ✅ AdaMoE Transformer ready!")
    print("=" * 60)