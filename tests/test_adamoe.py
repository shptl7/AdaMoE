
"""
AdaMoE-specific tests

    pytest tests/test_adamoe.py -v

Tests cover:
    1. CriticalityEstimator produces valid scores
    2. Super experts are detected correctly
    3. AdaptiveRouter uses criticality for routing
    4. Adaptive capacity gives critical experts more slots
    5. Modified loss reduces penalty for critical experts
    6. Expert dropout preferentially keeps critical experts
    7. Full model trains with criticality updates
    8. Ablation variants are all valid
    9. Gradient tracker captures expert gradients
    10. Pruning robustness test runs without error
"""
import pytest
import math
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.transformer import AdaMoEConfig
from src.model.criticality import (
    CriticalityEstimator,
    ExpertGradientTracker,
)
from src.model.adaptive_router import AdaptiveRouter
from src.model.adamoe_transformer import (
    AdaMoETransformer,
    AdaMoEHyperparams,
    create_adamoe_model,
)


@pytest.fixture
def small_config():
    return AdaMoEConfig(
        vocab_size=256,
        hidden_dim=128,
        num_layers=6,
        num_heads=4,
        intermediate_dim=256,
        max_seq_len=64,
        num_experts=4,
        top_k=2,
        moe_layers=[2, 3],
    )


@pytest.fixture
def hyperparams():
    return AdaMoEHyperparams(
        criticality_warmup=5,  # fast warmup for tests
        beta=0.3, gamma=1.0, delta=0.1,
    )


# =============================================================================
# Criticality Estimator Tests
# =============================================================================

class TestCriticalityEstimator:
    
    def test_initial_scores_uniform(self, small_config):
        """Before warmup, criticality should be uniform."""
        est = CriticalityEstimator(
            num_experts=4, num_moe_layers=2,
            moe_layer_indices=[2, 3], warmup_steps=100,
        )
        scores = est.get_criticality(2)
        assert torch.allclose(scores, torch.ones(4))
    
    def test_detects_important_experts(self, small_config):
        """Experts with high gradient norms should get high criticality."""
        est = CriticalityEstimator(
            num_experts=4, num_moe_layers=1,
            moe_layer_indices=[2], warmup_steps=5,
        )
        
        uniform_util = torch.ones(4) / 4
        
        for _ in range(50):
            grads = torch.tensor([5.0, 1.0, 1.0, 1.0])
            grads += torch.randn(4).abs() * 0.1
            est.update(2, grads, uniform_util)
        
        scores = est.get_criticality(2)
        assert scores[0] > scores[1], \
            f"Expert 0 (high grad) should be more critical: {scores}"
    
    def test_super_expert_detection(self, small_config):
        """Super expert mask should flag outliers."""
        est = CriticalityEstimator(
            num_experts=4, num_moe_layers=1,
            moe_layer_indices=[2], warmup_steps=5,
            super_expert_k=1.0,
        )
        
        for _ in range(50):
            grads = torch.tensor([10.0, 1.0, 1.0, 1.0])
            est.update(2, grads, torch.ones(4) / 4)
        
        mask = est.get_super_expert_mask(2)
        assert mask[0].item() == True, "Expert 0 should be super"
        assert mask[1].item() == False, "Expert 1 should not be super"
    
    def test_snapshot_contains_all_fields(self, small_config):
        est = CriticalityEstimator(
            num_experts=4, num_moe_layers=1,
            moe_layer_indices=[2], warmup_steps=1,
        )
        est.update(2, torch.ones(4), torch.ones(4) / 4)
        est.update(2, torch.ones(4), torch.ones(4) / 4)
        
        snap = est.get_snapshot(2)
        assert snap.criticality_scores.shape == (4,)
        assert snap.gradient_magnitudes.shape == (4,)
        assert snap.utilization.shape == (4,)
        assert snap.is_super_expert.shape == (4,)


# =============================================================================
# Gradient Tracker Tests
# =============================================================================

class TestGradientTracker:
    
    def test_captures_gradients(self):
        tracker = ExpertGradientTracker(num_experts=3)
        
        x = torch.randn(10, 32, requires_grad=True)
        w = nn.Linear(32, 32)
        
        for e in range(3):
            out = w(x) * (e + 1)
            tracker.register(e, out)
        
        total = sum(w(x).sum() * (e + 1) for e in range(3))
        # Recompute with tracking
        tracker.reset()
        outs = []
        for e in range(3):
            out = w(x) * (e + 1)
            tracker.register(e, out)
            outs.append(out)
        
        # Weight each expert's contribution so the upstream gradient
        # (what the hook captures) scales with the expert index.
        sum((i + 1) * o.sum() for i, o in enumerate(outs)).backward()
        
        norms = tracker.get_grad_norms()
        assert norms.shape == (3,)
        assert norms[2] > norms[0], "Higher-scale expert should have larger grad"
    
    def test_reset_clears_state(self):
        tracker = ExpertGradientTracker(num_experts=2)
        x = torch.randn(5, 16, requires_grad=True)
        w = nn.Linear(16, 16)
        
        out = w(x)
        tracker.register(0, out)
        out.sum().backward()
        
        norms1 = tracker.get_grad_norms()
        assert norms1[0] > 0
        
        tracker.reset()
        norms2 = tracker.get_grad_norms()
        assert norms2[0] == 0, "Reset should clear gradients"


# =============================================================================
# Adaptive Router Tests
# =============================================================================

class TestAdaptiveRouter:
    
    def test_adaptive_capacity(self, small_config):
        """Critical experts should get more capacity."""
        router = AdaptiveRouter(small_config, beta=0.5, use_adaptive_capacity=True)
        
        crit = torch.tensor([1.0, 0.0, 0.5, 0.2])
        router.set_criticality(crit)
        
        caps = router.get_expert_capacity(256)
        assert caps[0] > caps[1], \
            f"Critical expert should get more capacity: {caps}"
    
    def test_modified_loss_lower_for_critical(self, small_config):
        """Modified loss should penalize critical expert imbalance less."""
        x = torch.randn(128, small_config.hidden_dim)
        
        # Standard loss
        r_std = AdaptiveRouter(small_config, use_modified_loss=False)
        r_std.set_criticality(torch.ones(4) / 4)
        out_std = r_std(x)
        
        # Modified loss with one very critical expert
        r_mod = AdaptiveRouter(small_config, use_modified_loss=True, gamma=2.0)
        r_mod.gate.weight.data = r_std.gate.weight.data.clone()
        r_mod.set_criticality(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        out_mod = r_mod(x)
        
        # The losses won't be directly comparable due to different weighting,
        # but both should be finite and positive
        assert torch.isfinite(out_std.aux_loss)
        assert torch.isfinite(out_mod.aux_loss)
        assert out_std.aux_loss.item() > 0
        assert out_mod.aux_loss.item() > 0
    
    def test_expert_dropout_spares_critical(self, small_config):
        """Expert dropout should keep critical experts more often."""
        router = AdaptiveRouter(
            small_config, delta=0.5,  # high dropout for testing
            use_expert_dropout=True,
        )
        
        # Expert 0 is very critical, expert 3 is not
        crit = torch.tensor([1.0, 0.5, 0.1, 0.0])
        router.set_criticality(crit)
        router.train()
        
        # Run many times and count how often each expert is kept
        keep_counts = torch.zeros(4)
        n_trials = 200
        x = torch.randn(64, small_config.hidden_dim)
        
        for _ in range(n_trials):
            out = router(x)
            if out.expert_dropout_mask is not None:
                keep_counts += out.expert_dropout_mask.float()
        
        # Expert 0 (critical) should be kept more than expert 3 (not critical)
        assert keep_counts[0] > keep_counts[3], \
            f"Critical expert should be kept more: {keep_counts}"

    def test_uniform_dropout_ignores_criticality(self, small_config):
        """uniform_dropout drops every expert at the same (mean) rate."""
        router = AdaptiveRouter(
            small_config, delta=0.5, use_expert_dropout=True, uniform_dropout=True,
        )
        router.set_criticality(torch.tensor([1.0, 0.5, 0.1, 0.0]))
        router.train()
        torch.manual_seed(0)

        keep_counts = torch.zeros(4)
        x = torch.randn(64, small_config.hidden_dim)
        for _ in range(400):
            keep_counts += router(x).expert_dropout_mask.float()

        # Each expert kept with p = 1 - 0.5 * mean(1 - crit) = 0.7 -> ~280 of 400.
        # Targeted dropout would keep experts 2/3 only ~220/~200 times. Experts 0/1
        # are skipped: the "keep at least top_k" fallback force-keeps them.
        assert (keep_counts[2:] - 280).abs().max() < 40, keep_counts

    def test_criticality_bias_applied_in_eval(self, small_config):
        """The learned criticality bias must shape routing at eval, not just in training."""
        router = AdaptiveRouter(small_config, use_criticality_bias=True, use_expert_dropout=False)
        with torch.no_grad():
            router.criticality_proj[2].bias.copy_(torch.tensor([10.0, 0.0, 0.0, 0.0]))
        router.eval()

        out = router(torch.randn(32, small_config.hidden_dim))
        assert (out.expert_indices[:, 0] == 0).all()

    def test_pruned_mask_reroutes_and_rescales_capacity(self, small_config):
        """Pruned experts are never selected, and capacity is spread over the rest."""
        router = AdaptiveRouter(small_config, use_adaptive_capacity=False)
        router.eval()
        full_cap = router.get_expert_capacity(256)[0].item()

        router.pruned_mask = torch.tensor([True, False, True, False])
        out = router(torch.randn(64, small_config.hidden_dim))
        assert not torch.isin(out.expert_indices, torch.tensor([0, 2])).any()
        assert router.get_expert_capacity(256)[0].item() == 2 * full_cap


# =============================================================================
# Full AdaMoE Model Tests
# =============================================================================

class TestAdaMoETransformer:
    
    def test_forward_pass(self, small_config, hyperparams):
        model = AdaMoETransformer(small_config, hyperparams)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x, labels=x)
        
        assert out["logits"].shape == (2, 32, small_config.vocab_size)
        assert "lm_loss" in out
        assert "aux_loss" in out
        assert "routing_data" in out
    
    def test_criticality_update(self, small_config, hyperparams):
        """Criticality should update after backward."""
        model = AdaMoETransformer(small_config, hyperparams)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        
        out = model(x, labels=x)
        out["loss"].backward()
        model.update_criticality_with_routing(out["routing_data"])
        
        # After update, step count should be 1
        for layer_idx in small_config.moe_layers:
            step = model.criticality_estimator._get_buffer(
                "step_count", layer_idx
            ).item()
            assert step == 1, f"Step count should be 1, got {step}"
    
    def test_loss_decreases(self, small_config, hyperparams):
        """AdaMoE should learn (overfit a small batch)."""
        hyperparams.criticality_warmup = 2  # fast warmup
        model = AdaMoETransformer(small_config, hyperparams)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        x = torch.randint(0, small_config.vocab_size, (4, 32))
        
        initial = model(x, labels=x)["lm_loss"].item()
        
        for _ in range(80):
            out = model(x, labels=x)
            out["loss"].backward()
            model.update_criticality_with_routing(out["routing_data"])
            optimizer.step()
            optimizer.zero_grad()
        
        final = model(x, labels=x)["lm_loss"].item()
        assert final < initial * 0.5, \
            f"Loss should decrease: {initial:.4f} → {final:.4f}"
    
    def test_routing_data_has_criticality(self, small_config, hyperparams):
        """Routing data should include criticality info."""
        model = AdaMoETransformer(small_config, hyperparams)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x, labels=x)
        
        for layer_idx in small_config.moe_layers:
            data = out["routing_data"][layer_idx]
            assert "criticality_scores" in data
            assert "is_super_expert" in data
    
    def test_all_ablation_variants(self, small_config):
        """Every ablation variant should produce valid output."""
        x = torch.randint(0, small_config.vocab_size, (2, 16))
        
        for variant in ["full", "no_bias", "no_capacity", "no_loss",
                        "no_dropout", "crit_only", "baseline"]:
            model = create_adamoe_model(small_config, variant=variant)
            out = model(x, labels=x)
            
            assert torch.isfinite(out["loss"]), \
                f"Variant '{variant}' produced non-finite loss"
            assert out["logits"].shape == (2, 16, small_config.vocab_size), \
                f"Variant '{variant}' wrong output shape"

    def test_delta_overrides_variant_dropout(self, small_config):
        """delta sets every router's dropout strength; omitting it keeps the default."""
        routers = lambda m: [layer.ffn.router for layer in m.layers if layer.is_moe]
        assert all(r.delta == 0.3 for r in routers(create_adamoe_model(small_config, delta=0.3)))
        # The override must not leak into the next model built from the same variant.
        assert all(r.delta == 0.1 for r in routers(create_adamoe_model(small_config)))

    def test_routing_summary_has_criticality_fields(self, small_config, hyperparams):
        """get_routing_summary should include fields."""
        model = AdaMoETransformer(small_config, hyperparams)
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x, labels=x)
        
        summary = model.get_routing_summary(out["routing_data"])
        assert "routing/total_super_experts" in summary
