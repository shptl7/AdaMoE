
"""
Evaluation pipeline tests.

    pytest tests/test_evaluation.py -v
"""
import pytest
import torch
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.transformer import AdaMoEConfig
from src.model.adamoe_transformer import create_adamoe_model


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


class TestExpertAnalysis:
    
    def test_expert_similarity(self, small_config):
        """Expert similarity should produce valid similarity matrix."""
        from src.evaluation.expert_analysis import analyze_expert_similarity
        
        model = create_adamoe_model(small_config, variant="full")
        result = analyze_expert_similarity(model)
        
        for layer_idx in small_config.moe_layers:
            sim = result[layer_idx]["similarity_matrix"]
            n = small_config.num_experts
            assert len(sim) == n
            assert len(sim[0]) == n
            # Diagonal should be ~1.0
            for i in range(n):
                assert abs(sim[i][i] - 1.0) < 0.01
    
    def test_token_routing_map(self, small_config):
        """Token routing map should have correct structure."""
        from src.evaluation.expert_analysis import get_token_routing_map
        
        model = create_adamoe_model(small_config, variant="full")
        model.eval()
        
        # Create a mock tokenizer
        class MockTokenizer:
            def encode(self, text, **kwargs):
                return list(range(min(20, small_config.max_seq_len)))
            def decode(self, ids):
                return f"token_{ids[0]}"
        
        device = torch.device("cpu")
        result = get_token_routing_map(model, MockTokenizer(), "test text", device)
        
        assert "tokens" in result
        assert "layers" in result
        assert len(result["layers"]) == len(small_config.moe_layers)


class TestResultsAggregator:
    
    def test_main_table_with_empty_results(self):
        from src.evaluation.results_aggregator import generate_main_table
        table = generate_main_table({})
        assert "not found" in table or "Model" in table
    
    def test_ablation_table_with_partial_results(self):
        from src.evaluation.results_aggregator import generate_ablation_table
        
        fake_results = {
            "adamoe_full": {
                "val_perplexity": 18.9,
                "prune_degradation_at_2": 18.7,
                "num_super_experts": 5,
            }
        }
        table = generate_ablation_table(fake_results)
        assert "18.9" in table


class TestEvalHarness:
    
    def test_gini_coefficient(self):
        from src.evaluation.eval_harness import _gini_coefficient
        
        # Perfectly uniform → gini ≈ 0
        uniform = torch.ones(8) / 8
        assert abs(_gini_coefficient(uniform).item()) < 0.05
        
        # Perfectly imbalanced → gini close to 1
        imbalanced = torch.zeros(8)
        imbalanced[0] = 1.0
        assert _gini_coefficient(imbalanced).item() > 0.8

    def test_pruning_mask_mode_changes_output_and_restores(self, small_config, tmp_path):
        from contextlib import nullcontext

        import numpy as np

        from configs.train_config import TrainConfig
        from src.evaluation.eval_harness import evaluate_pruning_robustness

        for split in ("train", "val"):
            np.random.default_rng(0).integers(0, 256, 4096, dtype=np.uint16).tofile(
                tmp_path / f"{split}.bin")
        config = TrainConfig(output_dir=str(tmp_path / "ckpt"), log_dir=str(tmp_path / "logs"))
        config.data.dataset_name = str(tmp_path)
        config.data.max_seq_len = 16
        config.data.num_workers = 0
        config.micro_batch_size = 2

        torch.manual_seed(0)
        model = create_adamoe_model(small_config, variant="baseline")
        res = evaluate_pruning_robustness(
            model, config, torch.device("cpu"), nullcontext(),
            max_prune=2, max_batches=2, strategy="least_used", mode="mask",
        )
        assert res["perplexities"][2] != res["perplexities"][0]
        assert all(layer.ffn.router.pruned_mask is None for layer in model.layers if layer.is_moe)