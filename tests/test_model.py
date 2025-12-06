"""
Quick sanity tests for the dense transformer.
Run these BEFORE you spend GPU hours training.

    pytest tests/test_model.py -v
"""
import pytest
import math
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.transformer import AdaMoEConfig, DenseTransformer


@pytest.fixture
def small_config():
    """Tiny config for fast testing."""
    return AdaMoEConfig(
        vocab_size=256,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        intermediate_dim=256,
        max_seq_len=64,
    )


@pytest.fixture
def model(small_config):
    return DenseTransformer(small_config)


class TestModelArchitecture:
    
    def test_output_shape(self, model, small_config):
        """Logits should be (batch, seq_len, vocab_size)."""
        x = torch.randint(0, small_config.vocab_size, (2, 32))
        out = model(x)
        assert out["logits"].shape == (2, 32, small_config.vocab_size)
    
    def test_loss_at_init(self, model, small_config):
        """Initial loss should be close to ln(vocab_size)."""
        x = torch.randint(0, small_config.vocab_size, (4, 32))
        out = model(x, labels=x)
        expected = math.log(small_config.vocab_size)
        # Allow 20% tolerance
        assert abs(out["loss"].item() - expected) < expected * 0.2, \
            f"Init loss {out['loss'].item():.2f} too far from expected {expected:.2f}"
    
    def test_loss_decreases(self, model, small_config):
        """A few optimizer steps should reduce loss (overfitting a small batch)."""
        x = torch.randint(0, small_config.vocab_size, (4, 32))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        initial_loss = model(x, labels=x)["loss"].item()
        
        for _ in range(50):
            loss = model(x, labels=x)["loss"]
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        
        final_loss = model(x, labels=x)["loss"].item()
        assert final_loss < initial_loss * 0.5, \
            f"Loss didn\'t decrease enough: {initial_loss:.4f} → {final_loss:.4f}"
    
    def test_weight_tying(self, model):
        """Embedding and LM head should share weights."""
        assert model.tok_emb.weight is model.lm_head.weight
    
    def test_causal_masking(self, model, small_config):
        """Changing future tokens shouldn\'t affect past logits."""
        x1 = torch.randint(0, small_config.vocab_size, (1, 32))
        x2 = x1.clone()
        x2[0, 16:] = torch.randint(0, small_config.vocab_size, (16,))
        
        with torch.no_grad():
            logits1 = model(x1)["logits"][0, :16]
            logits2 = model(x2)["logits"][0, :16]
        
        assert torch.allclose(logits1, logits2, atol=1e-5), \
            "Future tokens are leaking into past predictions!"
    
    def test_generation(self, model, small_config):
        """Generation should produce valid token IDs."""
        prompt = torch.randint(0, small_config.vocab_size, (1, 5))
        generated = model.generate(prompt, max_new_tokens=10)
        
        assert generated.shape == (1, 15)  # 5 prompt + 10 new
        assert generated.min() >= 0
        assert generated.max() < small_config.vocab_size
    
    def test_gradient_flow(self, model, small_config):
        """All parameters should receive gradients."""
        x = torch.randint(0, small_config.vocab_size, (2, 16))
        loss = model(x, labels=x)["loss"]
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.all(param.grad == 0), f"Zero gradient for {name}"
    
    def test_param_count(self, small_config):
        """Parameter count should match expectations."""
        model = DenseTransformer(small_config)
        counts = model.count_params()
        assert counts["total"] > 0
        assert counts["attention"] > 0
        assert counts["ffn"] > 0


class TestLRSchedule:
    
    def test_warmup(self):
        """LR should increase linearly during warmup."""
        from src.training.trainer import get_lr
        from configs.train_config import TrainConfig
        
        config = TrainConfig()
        config.optimizer.warmup_steps = 100
        config.optimizer.lr = 3e-4
        config.max_steps = 1000
        
        # At step 0, LR should be ~0
        assert get_lr(0, config) < 1e-6
        
        # At warmup midpoint, LR should be ~half peak
        mid_lr = get_lr(50, config)
        assert abs(mid_lr - 1.5e-4) < 1e-5
        
        # At end of warmup, LR should be peak
        peak_lr = get_lr(100, config)
        assert abs(peak_lr - 3e-4) < 1e-6
    
    def test_cosine_decay(self):
        """LR should decay to min_lr by end of training."""
        from src.training.trainer import get_lr
        from configs.train_config import TrainConfig
        
        config = TrainConfig()
        config.optimizer.warmup_steps = 100
        config.optimizer.lr = 3e-4
        config.optimizer.min_lr = 3e-5
        config.max_steps = 1000
        
        final_lr = get_lr(1000, config)
        assert abs(final_lr - 3e-5) < 1e-6