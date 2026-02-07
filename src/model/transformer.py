"""
AdaMoE: Dense Baseline Transformer
===========================================
A clean, from-scratch transformer with:
  - Rotary Position Embeddings (RoPE)
  - SwiGLU Feed-Forward Networks
  - Pre-LayerNorm (more stable training)
  - bf16 mixed precision ready

Architecture mirrors Llama-style design choices.

Usage:
    from src.model.transformer import AdaMoEConfig, DenseTransformer
    config = AdaMoEConfig()
    model = DenseTransformer(config)
    logits = model(input_ids)  # (batch, seq_len, vocab_size)
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class AdaMoEConfig:
    """
    Sized so each run fits ~3h on one L4 (one 4h Kaggle session, 4 runs in
    parallel): ~26.5M params dense, ~59.5M total / ~31.2M active as MoE.
    The previous 177M-dense defaults were hidden 1024, 12 layers, 16 heads,
    FFN 2816, seq 1024, MoE layers 3-8; checkpoints trained with them need
    those values passed explicitly to load.

    The architecture is designed to be upgraded to MoE by replacing
    `FeedForward` with `MoELayer` in selected transformer blocks.
    """
    # --- Model Architecture ---
    vocab_size: int = 32_000          # Llama tokenizer vocab
    hidden_dim: int = 384             # d_model
    num_layers: int = 8               # transformer blocks
    num_heads: int = 6                # attention heads
    head_dim: int = 64                # hidden_dim // num_heads
    intermediate_dim: int = 1024      # FFN intermediate (~2.67x hidden, Llama-style)
    max_seq_len: int = 512            # context window
    
    # --- Regularization ---
    dropout: float = 0.0              # no dropout (modern practice for LLMs)
    attention_dropout: float = 0.0
    
    # --- Training ---
    norm_eps: float = 1e-5            # RMSNorm epsilon
    rope_theta: float = 10_000.0      # RoPE base frequency
    
    # --- MoE (placeholders) ---
    num_experts: int = 8
    top_k: int = 2
    # Middle half of the stack, same placement rule as the original 12-layer design.
    # 8 experts (not 4) so pruning 0-4 experts/layer gives a usable curve.
    moe_layers: list = field(default_factory=lambda: [2, 3, 4, 5])
    
    def __post_init__(self):
        assert self.hidden_dim % self.num_heads == 0, \
            f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
        self.head_dim = self.hidden_dim // self.num_heads


# =============================================================================
# RMSNorm (used instead of LayerNorm — simpler, works better for LLMs)
# =============================================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).
    Used in Llama, Mistral, etc. No bias, no mean-centering.
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, dim)
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


# =============================================================================
# Rotary Position Embeddings (RoPE)
# =============================================================================

class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings (Su et al., 2021).
    
    Key insight: encode position by *rotating* query/key vectors in 2D subspaces.
    This makes attention scores depend on relative position (q_i · k_j depends on i-j).
    
    Why RoPE over learned positional embeddings:
    - Better length generalization
    - No extra parameters
    - Natural relative position encoding
    """
    def __init__(self, dim: int, max_seq_len: int = 2048, theta: float = 10_000.0):
        super().__init__()
        # Precompute frequency bands: θ_i = theta^(-2i/d) for i = 0, 1, ..., d/2 - 1
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("freqs", freqs, persistent=False)
        
        # Precompute cos/sin for all positions up to max_seq_len
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.freqs.device, dtype=self.freqs.dtype)
        freqs = torch.outer(t, self.freqs)  # (seq_len, dim/2)
        # Create complex rotation factors: e^(i*θ) = cos(θ) + i*sin(θ)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)
    
    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def apply_rotary_emb(
    q: torch.Tensor,      # (batch, num_heads, seq_len, head_dim)
    k: torch.Tensor,      # (batch, num_kv_heads, seq_len, head_dim)
    cos: torch.Tensor,    # (seq_len, head_dim/2)
    sin: torch.Tensor,    # (seq_len, head_dim/2)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to query and key tensors.
    
    For each pair of dimensions (x_2i, x_{2i+1}), we rotate by angle θ_i * position:
        [x_2i, x_{2i+1}] → [x_2i * cos - x_{2i+1} * sin, 
                              x_2i * sin + x_{2i+1} * cos]
    """
    # Split into even/odd pairs
    q_r, q_i = q.float().reshape(*q.shape[:-1], -1, 2).unbind(-1)
    k_r, k_i = k.float().reshape(*k.shape[:-1], -1, 2).unbind(-1)
    
    # Reshape cos/sin for broadcasting: (1, 1, seq_len, head_dim/2)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    # Apply rotation
    q_out_r = q_r * cos - q_i * sin
    q_out_i = q_r * sin + q_i * cos
    k_out_r = k_r * cos - k_i * sin
    k_out_i = k_r * sin + k_i * cos
    
    # Interleave back: (batch, heads, seq_len, head_dim)
    q_out = torch.stack([q_out_r, q_out_i], dim=-1).flatten(-2)
    k_out = torch.stack([k_out_r, k_out_i], dim=-1).flatten(-2)
    
    return q_out.type_as(q), k_out.type_as(k)


# =============================================================================
# Multi-Head Self-Attention
# =============================================================================

class Attention(nn.Module):
    """
    Multi-Head Self-Attention with RoPE and causal masking.
    
    Design notes:
    - No bias in projections (Llama-style, reduces params)
    - Uses PyTorch scaled_dot_product_attention for flash attention support
    - Causal mask is applied via is_causal=True (no explicit mask tensor needed)
    """
    def __init__(self, config: AdaMoEConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.hidden_dim = config.hidden_dim
        
        # Q, K, V projections (no bias)
        self.q_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        
        self.attn_dropout = config.attention_dropout
        
        # RoPE
        self.rotary_emb = RotaryEmbedding(
            dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
    
    def forward(
        self,
        x: torch.Tensor,                         # (batch, seq_len, hidden_dim)
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # Shape: (batch, num_heads, seq_len, head_dim)
        
        # Apply RoPE to Q and K
        cos, sin = self.rotary_emb(L)
        q, k = apply_rotary_emb(q, k, cos, sin)
        
        # Scaled dot-product attention (uses Flash Attention 2 when available)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,  # causal masking for autoregressive LM
        )
        # Shape: (batch, num_heads, seq_len, head_dim)
        
        # Reshape and project output
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.hidden_dim)
        return self.o_proj(attn_out)


# =============================================================================
# SwiGLU Feed-Forward Network
# =============================================================================

class FeedForward(nn.Module):
    """
    SwiGLU FFN (Shazeer, 2020; used in Llama, Mistral, etc.)
    
    SwiGLU(x) = (W_gate(x) * SiLU(W_up(x))) · W_down
    
    Why SwiGLU over standard ReLU/GELU FFN:
    - Consistently better perplexity at same parameter count
    - The gating mechanism helps with gradient flow
    - Industry standard for modern transformers
    
    Note: The intermediate_dim is set to ~2.75x hidden_dim (not 4x) because
    SwiGLU has 3 weight matrices instead of 2, so we reduce width to match params.
    """
    def __init__(self, config: AdaMoEConfig):
        super().__init__()
        self.w_gate = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.w_up   = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.w_down = nn.Linear(config.intermediate_dim, config.hidden_dim, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: down(gate(x) * silu(up(x)))
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# =============================================================================
# Transformer Block (Pre-LayerNorm)
# =============================================================================

class TransformerBlock(nn.Module):
    """
    Single transformer block with Pre-Norm architecture:
        x = x + Attention(Norm(x))
        x = x + FFN(Norm(x))
    
    Pre-Norm (vs Post-Norm):
    - More stable training, especially at scale
    - Doesn't need careful LR warmup
    - Used in GPT-3, Llama, Mistral, etc.
        """
    def __init__(self, config: AdaMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        
        # Attention
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.attn = Attention(config)
        
        # Feed-Forward
        self.ffn_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.ffn = FeedForward(config)
    
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-Norm Attention
        x = x + self.attn(self.attn_norm(x), attention_mask)
        # Pre-Norm FFN
        x = x + self.ffn(self.ffn_norm(x))
        return x


# =============================================================================
# Full Transformer Model
# =============================================================================

class DenseTransformer(nn.Module):
    """
    Complete autoregressive transformer for language modeling.
    
    Architecture:
        Token Embedding → [TransformerBlock × N] → RMSNorm → LM Head
    
    Parameter count at default config:
        Embedding:  32K × 1024          ≈  33M
        Per block:  ~12M × 12 layers    ≈ 144M  (attn: 4M, ffn: 8M)
        Final norm: 1K                  ≈   0M
        LM head:   (tied with embedding)
        ─────────────────────────────────────────
        Total:                          ≈ 177M
    
    We tie embedding weights with the LM head (standard practice).
    """
    def __init__(self, config: AdaMoEConfig):
        super().__init__()
        self.config = config
        
        # Token embeddings (no positional embedding — RoPE handles position)
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        
        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config, layer_idx=i)
            for i in range(config.num_layers)
        ])
        
        # Final normalization
        self.final_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        
        # LM head (tied with token embeddings)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        
        # Initialize weights
        self.apply(self._init_weights)
        # Apply special scaled init to output projections (GPT-2 style)
        self._apply_scaled_init()
        
        # Report parameter count
        n_params = sum(p.numel() for p in self.parameters())
        n_params_no_emb = n_params - self.tok_emb.weight.numel()
        print(f"Model initialized: {n_params/1e6:.1f}M params "
              f"({n_params_no_emb/1e6:.1f}M non-embedding)")
    
    def _init_weights(self, module):
        """
        Initialize weights following GPT-2/Llama conventions:
        - Linear layers: Normal(0, 0.02)
        - Embeddings: Normal(0, 0.02)
        - No bias initialization needed (we don't use bias)
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def _apply_scaled_init(self):
        """
        Scale output projection weights by 1/√(2*num_layers).
        This prevents the residual stream from growing too large at init.
        (Following GPT-2 and Megatron-LM practice)
        """
        scale = (2 * self.config.num_layers) ** -0.5
        for layer in self.layers:
            torch.nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale)
            torch.nn.init.normal_(layer.ffn.w_down.weight, mean=0.0, std=0.02 * scale)
    
    def forward(
        self,
        input_ids: torch.Tensor,                    # (batch, seq_len)
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,       # (batch, seq_len) for LM loss
    ) -> dict:
        """
        Forward pass.
        
        Returns dict with:
            - logits: (batch, seq_len, vocab_size)
            - loss: scalar (if labels provided)
            - hidden_states: final hidden states before LM head
        """
        B, L = input_ids.shape
        
        # Token embeddings
        h = self.tok_emb(input_ids)  # (batch, seq_len, hidden_dim)
        
        # Pass through transformer layers
        for layer in self.layers:
            h = layer(h, attention_mask)
        
        # Final norm + LM head
        h = self.final_norm(h)
        logits = self.lm_head(h)  # (batch, seq_len, vocab_size)
        
        result = {"logits": logits, "hidden_states": h}
        
        # Compute loss if labels provided
        if labels is not None:
            # Shift: predict next token
            # logits[:, :-1] predicts labels[:, 1:]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,  # padding token
            )
            result["loss"] = loss
        
        return result
    
    def count_params(self) -> dict:
        """Detailed parameter count breakdown."""
        counts = {
            "embedding": self.tok_emb.weight.numel(),
            "attention": 0,
            "ffn": 0,
            "norm": 0,
        }
        for layer in self.layers:
            counts["attention"] += sum(
                p.numel() for n, p in layer.attn.named_parameters()
            )
            counts["ffn"] += sum(
                p.numel() for n, p in layer.ffn.named_parameters()
            )
            counts["norm"] += sum(
                p.numel() for n, p in layer.attn_norm.named_parameters()
            ) + sum(
                p.numel() for n, p in layer.ffn_norm.named_parameters()
            )
        counts["final_norm"] = self.final_norm.weight.numel()
        counts["total"] = sum(counts.values())
        return counts
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,    # (1, prompt_len)
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> torch.Tensor:
        """
        Simple autoregressive generation for qualitative testing.
        Not optimized (no KV cache)
        """
        for _ in range(max_new_tokens):
            # Crop to max_seq_len if needed
            idx_cond = input_ids[:, -self.config.max_seq_len:]
            
            # Forward pass
            out = self(idx_cond)
            logits = out["logits"][:, -1, :]  # last position
            
            # Temperature scaling
            logits = logits / temperature
            
            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids


# =============================================================================
# Quick sanity check
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AdaMoE: Dense Transformer Sanity Check")
    print("=" * 60)
    
    config = AdaMoEConfig()
    model = DenseTransformer(config)
    
    # Print param breakdown
    counts = model.count_params()
    print(f"\nParameter breakdown:")
    for k, v in counts.items():
        print(f"  {k:>15s}: {v/1e6:>8.2f}M")
    
    # Test forward pass
    batch_size, seq_len = 2, 128
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    out = model(input_ids, labels=input_ids)
    print(f"\nForward pass:")
    print(f"  Input shape:  {input_ids.shape}")
    print(f"  Logits shape: {out['logits'].shape}")
    print(f"  Loss:         {out['loss'].item():.4f}")
    print(f"  Expected init loss: ~{math.log(config.vocab_size):.4f} "
          f"(ln(vocab_size))")
    
    # Test generation
    prompt = torch.randint(0, config.vocab_size, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20)
    print(f"\nGeneration:")
    print(f"  Prompt length:    {prompt.shape[1]}")
    print(f"  Generated length: {generated.shape[1]}")
    
    print("\n✅ All checks passed! Dense transformer is ready.")
    print("=" * 60)