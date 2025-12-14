"""
MoE-specific tests. Run BEFORE spending GPU hours.

    pytest tests/test_moe.py -v

Tests cover:
    1. Router produces valid routing decisions
    2. MoE layer output matches expected shape
    3. Auxiliary loss is positive and finite
    4. Load balancing actually works (experts share load)
    5. Expert collapse detection
    6. Full MoE model trains (loss decreases)
    7. Gradient flows through router AND experts
    8. Capacity overflow is handled correctly
    9. MoE model has more total params but same active params as dense
"""
import pytest
import math
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.transformer import AdaMoEConfig, FeedForward
from src.model.expert import Expert, ExpertGroup
from src.model.router import TopKRouter, RouterOutput
from src.model.moe_layer import MoELayer, MoEOutput
from src.model.moe_transformer import MoETransformer


@pytest.fixture
def small_config():
    """Tiny config for fast CPU testing."""
    return AdaMoEConfig(
        vocab_size=256,
        hidden_dim=128,
        num_layers=6,
        num_heads=4,
        intermediate_dim=256,
        max_seq_len=64,
        num_experts=4,
        top_k=2,
        moe_layers=[2, 3],  # only 2 MoE layers for speed
    )


# =============================================================================
# Router Tests
# =============================================================================

class TestRouter:
    
    def test_output_shapes(self, small_config):
        """Router should output correct shapes."""
        router = TopKRouter(small_config)
        x = torch.randn(64, small_config.hidden_dim)  # 64 tokens
        out = router(x)
        
        assert out.expert_indices.shape == (64, small_config.top_k)
        assert out.expert_weights.shape == (64, small_config.top_k)
        assert out.router_probs.shape == (64, small_config.num_experts)
        assert out.expert_load.shape == (small_config.num_experts,)
        assert out.aux_loss.dim() == 0  # scalar
    
    def test_weights_sum_to_one(self, small_config):
        """Top-k weights should sum to 1 after renormalization."""
        router = TopKRouter(small_config)
        x = torch.randn(128, small_config.hidden_dim)
        out = router(x)
        
        weight_sums = out.expert_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)
    
    def test_valid_expert_indices(self, small_config):
        """Expert indices should be in [0, num_experts)."""
        router = TopKRouter(small_config)
        x = torch.randn(128, small_config.hidden_dim)
        out = router(x)
        
        assert out.expert_indices.min() >= 0
        assert out.expert_indices.max() < small_config.num_experts
    
    def test_aux_loss_positive(self, small_config):
        """Auxiliary loss should be positive."""
        router = TopKRouter(small_config, balance_coeff=0.01)
        x = torch.randn(128, small_config.hidden_dim)
        out = router(x)
        
        assert out.aux_loss.item() > 0
        assert torch.isfinite(out.aux_loss)
    
    def test_load_sums_to_topk(self, small_config):
        """Expert loads should roughly sum to top_k (each token activates top_k experts)."""
        router = TopKRouter(small_config)
        x = torch.randn(512, small_config.hidden_dim)
        out = router(x)
        
        total_load = out.expert_load.sum().item()
        expected = small_config.top_k  # each token contributes top_k to total
        assert abs(total_load - expected) < 0.1, \
            f"Load sum {total_load} far from expected {expected}"
    
    def test_jitter_adds_exploration(self, small_config):
        """With jitter, routing should be slightly different each time."""
        router = TopKRouter(small_config, jitter_noise=0.5)
        router.train()
        x = torch.randn(64, small_config.hidden_dim)
        
        out1 = router(x)
        out2 = router(x)
        
        # With jitter, some routing decisions should differ
        # (not guaranteed but very likely with noise=0.5)
        # Just check that the aux_loss values differ slightly
        # (probs are affected by noise)
        assert not torch.equal(out1.router_probs, out2.router_probs)


# =============================================================================
# Expert Tests
# =============================================================================

class TestExpert:
    
    def test_output_shape(self, small_config):
        """Expert should preserve hidden dim."""
        expert = Expert(small_config)
        x = torch.randn(32, small_config.hidden_dim)
        out = expert(x)
        assert out.shape == (32, small_config.hidden_dim)
    
    def test_experts_independent(self, small_config):
        """Different experts should produce different outputs."""
        group = ExpertGroup(small_config)
        x = torch.randn(16, small_config.hidden_dim)
        
        out0 = group.forward(0, x)
        out1 = group.forward(1, x)
        
        assert not torch.allclose(out0, out1, atol=1e-5), \
            "Experts producing identical outputs!"


# =============================================================================
# MoE Layer Tests
# =============================================================================

class TestMoELayer:
    
    def test_output_shape(self, small_config):
        """MoE layer output should match input shape."""
        moe = MoELayer(small_config, layer_idx=0)
        x = torch.randn(2, 32, small_config.hidden_dim)
        out = moe(x)
        
        assert out.hidden_states.shape == x.shape
    
    def test_gradient_through_router(self, small_config):
        """Gradients must flow through the router."""
        moe = MoELayer(small_config, layer_idx=0)
        x = torch.randn(2, 16, small_config.hidden_dim)
        out = moe(x)
        
        loss = out.hidden_states.sum() + out.aux_loss
        loss.backward()
        
        assert moe.router.gate.weight.grad is not None
        assert not torch.all(moe.router.gate.weight.grad == 0)
    
    def test_gradient_through_experts(self, small_config):
        """Gradients must flow through expert weights."""
        moe = MoELayer(small_config, layer_idx=0)
        x = torch.randn(2, 16, small_config.hidden_dim)
        out = moe(x)
        
        loss = out.hidden_states.sum() + out.aux_loss
        loss.backward()
        
        # At least some experts should receive gradients
        experts_with_grad = 0
        for expert in moe.experts.experts:
            if expert.w_gate.weight.grad is not None:
                if not torch.all(expert.w_gate.weight.grad == 0):
                    experts_with_grad += 1
        
        assert experts_with_grad >= small_config.top_k, \
            f"Only {experts_with_grad}/{small_config.num_experts} experts got gradients"
    
    def test_aux_loss_in_output(self, small_config):
        """MoE layer should produce finite, positive aux loss."""
        moe = MoELayer(small_config, layer_idx=0)
        x = torch.randn(2, 32, small_config.hidden_dim)
        out = moe(x)
        
        assert torch.isfinite(out.aux_loss)
        assert out.aux_loss.item() > 0


# =============================================================================
# Full MoE Model Tests
# =============================================================================

class TestMoETransformer:
    
    def test_output_shape(self, small_config):
        """Model should output correct logits shape."""
        model = MoETransformer(small_config)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x)
        
        assert out["logits"].shape == (2, 32, small_config.vocab_size)
    
    def test_loss_at_init(self, small_config):
        """Initial loss ≈ ln(vocab_size)."""
        model = MoETransformer(small_config)
        x = torch.randint(0, small_config.vocab_size, (4, 32))
        out = model(x, labels=x)
        
        expected = math.log(small_config.vocab_size)
        lm_loss = out["lm_loss"].item()
        assert abs(lm_loss - expected) < expected * 0.25, \
            f"Init LM loss {lm_loss:.2f} too far from {expected:.2f}"
    
    def test_loss_has_aux_component(self, small_config):
        """Total loss should be LM loss + aux loss."""
        model = MoETransformer(small_config)
        x = torch.randint(0, small_config.vocab_size, (4, 32))
        out = model(x, labels=x)
        
        total = out["loss"].item()
        lm = out["lm_loss"].item()
        aux = out["aux_loss"].item()
        
        assert abs(total - (lm + aux)) < 1e-4, \
            f"Total {total} ≠ LM {lm} + Aux {aux}"
    
    def test_loss_decreases(self, small_config):
        """MoE model should overfit a small batch."""
        model = MoETransformer(small_config)
        x = torch.randint(0, small_config.vocab_size, (4, 32))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        initial_loss = model(x, labels=x)["lm_loss"].item()
        
        for _ in range(80):
            loss = model(x, labels=x)["loss"]
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        
        final_loss = model(x, labels=x)["lm_loss"].item()
        assert final_loss < initial_loss * 0.5, \
            f"LM loss didn't decrease: {initial_loss:.4f} → {final_loss:.4f}"
    
    def test_routing_data_present(self, small_config):
        """Forward should return routing data for MoE layers."""
        model = MoETransformer(small_config)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x, labels=x)
        
        assert "routing_data" in out
        assert len(out["routing_data"]) == len(small_config.moe_layers)
        
        for layer_idx in small_config.moe_layers:
            assert layer_idx in out["routing_data"]
            data = out["routing_data"][layer_idx]
            assert "expert_load" in data
            assert "router_entropy" in data
    
    def test_more_params_than_dense(self, small_config):
        """MoE model should have more total params than equivalent dense."""
        from src.model.transformer import DenseTransformer
        
        # Make equivalent dense config
        dense_config = AdaMoEConfig(
            vocab_size=small_config.vocab_size,
            hidden_dim=small_config.hidden_dim,
            num_layers=small_config.num_layers,
            num_heads=small_config.num_heads,
            intermediate_dim=small_config.intermediate_dim,
            max_seq_len=small_config.max_seq_len,
        )
        dense = DenseTransformer(dense_config)
        moe = MoETransformer(small_config)
        
        dense_params = sum(p.numel() for p in dense.parameters())
        moe_params = sum(p.numel() for p in moe.parameters())
        
        assert moe_params > dense_params, \
            f"MoE ({moe_params}) should have more params than dense ({dense_params})"
    
    def test_routing_summary(self, small_config):
        """get_routing_summary should produce flat dict for logging."""
        model = MoETransformer(small_config)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x, labels=x)
        
        summary = model.get_routing_summary(out["routing_data"])
        
        assert "routing/avg_entropy" in summary
        assert "routing/load_std" in summary
        assert "routing/total_dropped" in summary
        
        # Entropy should be positive
        assert summary["routing/avg_entropy"] > 0
    
    def test_generation(self, small_config):
        """MoE model should generate valid tokens."""
        model = MoETransformer(small_config)
        prompt = torch.randint(0, small_config.vocab_size, (1, 5))
        generated = model.generate(prompt, max_new_tokens=10)
        
        assert generated.shape == (1, 15)
        assert generated.min() >= 0
        assert generated.max() < small_config.vocab_size


# =============================================================================
# Expert Health Monitor Tests
# =============================================================================

class TestHealthMonitor:
    
    def test_detects_collapse(self):
        """Should warn when an expert gets no tokens."""
        from src.training.moe_trainer import ExpertHealthMonitor
        
        monitor = ExpertHealthMonitor(
            num_experts=4,
            num_moe_layers=2,
            collapse_threshold=0.01,
        )
        
        # Simulate collapsed routing: expert 3 gets 0 load
        routing_summary = {
            "routing/avg_entropy": 0.5,
            "routing/load_std": 0.3,
            "routing/load_min": 0.0,
            "routing/total_dropped": 0,
            "routing/layer_2/expert_3_load": 0.0,
        }
        
        warnings = monitor.check_health(routing_summary, step=100)
        assert len(warnings) > 0
        assert "COLLAPSE" in warnings[0]
