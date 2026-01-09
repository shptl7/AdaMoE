"""
AdaMoE: Expert Analysis
==================================
The analysis that makes your paper INTERESTING.

While perplexity numbers are necessary, the analysis in this file
is what interviewers and reviewers will remember. It answers:

1. What do super experts specialize in?
   → Pass different text categories, see which experts activate
   
2. How does criticality evolve during training?
   → Plot criticality scores over training steps
   
3. Are experts redundant or specialized?
   → Cosine similarity between expert weight matrices
   
4. How do routing patterns differ per token type?
   → Visualize which tokens activate which experts

All functions output data structures ready for the Streamlit dashboard.
"""

import sys
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.transformer import AdaMoEConfig


# =============================================================================
# 1. Expert Specialization Analysis
# =============================================================================

TEXT_CATEGORIES = {
    "code": [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self):",
        "SELECT users.name, orders.total FROM users JOIN orders ON users.id = orders.user_id WHERE orders.total > 100",
    ],
    "math": [
        "The derivative of x^3 + 2x^2 - 5x + 3 is 3x^2 + 4x - 5. Setting this equal to zero gives us",
        "Let f(x) = e^x * sin(x). By the product rule, f'(x) = e^x * sin(x) + e^x * cos(x)",
        "The integral of 1/(1+x^2) from 0 to infinity equals pi/2 by the arctangent formula",
    ],
    "narrative": [
        "The old man sat on the porch watching the sunset paint the sky in shades of amber and rose. He remembered",
        "She opened the letter with trembling hands, knowing that whatever was inside would change everything. The first line read",
        "The forest grew darker as they ventured deeper. Strange sounds echoed through the ancient trees, and",
    ],
    "science": [
        "Mitochondria are the powerhouses of the cell, generating ATP through oxidative phosphorylation in the inner membrane",
        "The Higgs boson was discovered at CERN in 2012, confirming the existence of the Higgs field which gives",
        "CRISPR-Cas9 enables precise genome editing by using a guide RNA to direct the Cas9 nuclease to specific DNA",
    ],
    "conversation": [
        "Hey, how's it going? I was thinking we could grab lunch today if you're free around noon",
        "lol that's hilarious 😂 did you see what happened at the meeting? Sarah's face was priceless when",
        "Thanks for getting back to me! I wanted to follow up on our discussion about the project timeline",
    ],
    "factual": [
        "The capital of France is Paris. It is located along the Seine River and has a population of approximately",
        "World War II ended in 1945 with the surrender of Japan. The war had lasted six years and involved",
        "The periodic table organizes chemical elements by atomic number. Hydrogen, with atomic number 1, is the lightest",
    ],
}


@torch.no_grad()
def analyze_expert_specialization(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    categories: Optional[Dict[str, List[str]]] = None,
) -> dict:
    """
    Analyze what different experts specialize in by routing
    different categories of text and measuring expert activation patterns.
    
    Returns:
        {
            "layer_3": {
                "code": [0.3, 0.1, 0.05, 0.2, ...],    # expert load for code text
                "math": [0.1, 0.3, 0.15, 0.1, ...],     # expert load for math text
                ...
            },
            "specialization_scores": {
                "layer_3": [0.8, 0.6, ...],  # per-expert specialization (entropy-based)
            }
        }
    
    High specialization = expert strongly prefers certain categories.
    Low specialization = expert handles all categories roughly equally.
    """
    if categories is None:
        categories = TEXT_CATEGORIES
    
    model.eval()
    num_experts = model.config.num_experts
    moe_layer_indices = model.config.moe_layers
    
    # Collect routing decisions per category per layer
    # layer → category → (num_experts,) load accumulator
    routing_by_category = {
        layer_idx: {cat: torch.zeros(num_experts) for cat in categories}
        for layer_idx in moe_layer_indices
    }
    category_counts = {cat: 0 for cat in categories}
    
    for category, texts in categories.items():
        for text in texts:
            tokens = tokenizer.encode(text, add_special_tokens=False,
                                       truncation=True, max_length=model.config.max_seq_len)
            if len(tokens) < 5:
                continue
            
            input_ids = torch.tensor([tokens], device=device)
            out = model(input_ids)
            
            if "routing_data" in out:
                for layer_idx, data in out["routing_data"].items():
                    routing_by_category[layer_idx][category] += data["expert_load"].cpu()
            
            category_counts[category] += 1
    
    # Normalize by count
    for layer_idx in moe_layer_indices:
        for cat in categories:
            if category_counts[cat] > 0:
                routing_by_category[layer_idx][cat] /= category_counts[cat]
    
    # Compute specialization scores per expert
    # An expert is specialized if its load distribution across categories
    # has LOW entropy (it strongly prefers certain categories)
    specialization = {}
    for layer_idx in moe_layer_indices:
        expert_specialization = []
        for e in range(num_experts):
            # Get this expert's load across all categories
            loads = torch.tensor([
                routing_by_category[layer_idx][cat][e].item()
                for cat in categories
            ])
            loads = loads / (loads.sum() + 1e-9)
            
            # Entropy: lower = more specialized
            entropy = -(loads * torch.log(loads + 1e-9)).sum().item()
            max_entropy = math.log(len(categories))
            
            # Specialization = 1 - normalized_entropy (higher = more specialized)
            spec = 1.0 - (entropy / max_entropy)
            expert_specialization.append(round(spec, 3))
        
        specialization[layer_idx] = expert_specialization
    
    # Find dominant category per expert
    dominant = {}
    for layer_idx in moe_layer_indices:
        layer_dominant = []
        for e in range(num_experts):
            best_cat = max(categories.keys(),
                          key=lambda c: routing_by_category[layer_idx][c][e].item())
            best_load = routing_by_category[layer_idx][best_cat][e].item()
            layer_dominant.append({"category": best_cat, "load": round(best_load, 3)})
        dominant[layer_idx] = layer_dominant
    
    # Convert to serializable format
    routing_serializable = {}
    for layer_idx in moe_layer_indices:
        routing_serializable[layer_idx] = {
            cat: routing_by_category[layer_idx][cat].tolist()
            for cat in categories
        }
    
    return {
        "routing_by_category": routing_serializable,
        "specialization_scores": specialization,
        "dominant_categories": dominant,
        "categories": list(categories.keys()),
    }


# =============================================================================
# 2. Criticality Dynamics Over Training
# =============================================================================

def analyze_criticality_dynamics(log_dir: str) -> dict:
    """
    Parse criticality logs from training and analyze how
    super experts emerge over time.
    
    Reads: logs/{run_name}/criticality_logs.jsonl
    
    Returns:
        {
            "steps": [100, 200, ...],
            "layer_3": {
                "criticality_over_time": [[0.1, 0.2, ...], ...],  # (steps, experts)
                "super_expert_over_time": [[F, T, ...], ...],
                "emergence_step": {0: 500, 3: 300, ...},  # when each became super
            },
            ...
        }
    """
    log_path = Path(log_dir) / "criticality_logs.jsonl"
    if not log_path.exists():
        print(f"  ⚠️  No criticality logs found at {log_path}")
        return {}
    
    # Parse logs
    entries = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    
    if not entries:
        return {}
    
    steps = [e["step"] for e in entries]
    
    # Organize by layer
    results = {"steps": steps}
    layer_keys = [k for k in entries[0].keys() if k.startswith("layer_")]
    
    for layer_key in layer_keys:
        crit_over_time = []
        super_over_time = []
        
        for entry in entries:
            if layer_key in entry:
                layer_data = entry[layer_key]
                crit_over_time.append(layer_data.get("criticality", []))
                super_over_time.append(layer_data.get("is_super", []))
        
        # Find emergence step for each expert
        emergence = {}
        if super_over_time and super_over_time[0]:
            num_experts = len(super_over_time[0])
            for e in range(num_experts):
                for t_idx, super_mask in enumerate(super_over_time):
                    if e < len(super_mask) and super_mask[e]:
                        emergence[e] = steps[t_idx]
                        break
        
        results[layer_key] = {
            "criticality_over_time": crit_over_time,
            "super_expert_over_time": super_over_time,
            "emergence_step": emergence,
        }
    
    return results


# =============================================================================
# 3. Expert Weight Similarity
# =============================================================================

@torch.no_grad()
def analyze_expert_similarity(model: nn.Module) -> dict:
    """
    Compute pairwise cosine similarity between expert weight matrices.
    
    Hypothesis: Non-critical experts should be MORE similar to each other
    (redundant), while super experts should be LESS similar (specialized).
    
    Returns:
        {
            "layer_3": {
                "similarity_matrix": [[1.0, 0.8, ...], ...],  # (N, N)
                "avg_similarity": 0.75,
                "critical_vs_noncritical": 0.5,  # avg sim between the groups
            },
            ...
        }
    """
    results = {}
    
    for layer in model.layers:
        if not layer.is_moe:
            continue
        
        layer_idx = layer.layer_idx
        experts = layer.ffn.experts.experts
        num_experts = len(experts)
        
        # Flatten each expert's weights into a single vector
        expert_vectors = []
        for expert in experts:
            params = torch.cat([p.data.flatten() for p in expert.parameters()])
            expert_vectors.append(params)
        
        expert_vectors = torch.stack(expert_vectors)  # (num_experts, total_params)
        
        # Normalize for cosine similarity
        norms = expert_vectors.norm(dim=1, keepdim=True)
        normalized = expert_vectors / (norms + 1e-8)
        
        # Pairwise cosine similarity
        sim_matrix = (normalized @ normalized.T).cpu()
        
        # Average similarity (excluding diagonal)
        mask = ~torch.eye(num_experts, dtype=torch.bool)
        avg_sim = sim_matrix[mask].mean().item()
        
        # If we have criticality info, compare critical vs non-critical
        crit_vs_noncrit = None
        if hasattr(model, 'criticality_estimator'):
            crit = model.criticality_estimator.get_criticality(layer_idx)
            is_super = model.criticality_estimator.get_super_expert_mask(layer_idx)
            
            super_idx = is_super.nonzero(as_tuple=True)[0]
            normal_idx = (~is_super).nonzero(as_tuple=True)[0]
            
            if len(super_idx) > 0 and len(normal_idx) > 0:
                # Similarity within super experts
                if len(super_idx) > 1:
                    super_pairs = sim_matrix[super_idx][:, super_idx]
                    super_mask = ~torch.eye(len(super_idx), dtype=torch.bool)
                    super_sim = super_pairs[super_mask].mean().item()
                else:
                    super_sim = 0.0
                
                # Similarity within normal experts
                if len(normal_idx) > 1:
                    normal_pairs = sim_matrix[normal_idx][:, normal_idx]
                    normal_mask = ~torch.eye(len(normal_idx), dtype=torch.bool)
                    normal_sim = normal_pairs[normal_mask].mean().item()
                else:
                    normal_sim = 0.0
                
                # Cross-group similarity
                cross_sim = sim_matrix[super_idx][:, normal_idx].mean().item()
                
                crit_vs_noncrit = {
                    "super_internal_sim": round(super_sim, 4),
                    "normal_internal_sim": round(normal_sim, 4),
                    "cross_group_sim": round(cross_sim, 4),
                }
        
        results[layer_idx] = {
            "similarity_matrix": sim_matrix.tolist(),
            "avg_similarity": round(avg_sim, 4),
            "critical_vs_noncritical": crit_vs_noncrit,
        }
    
    return results


# =============================================================================
# 4. Token-Level Routing Visualization Data
# =============================================================================

@torch.no_grad()
def get_token_routing_map(
    model: nn.Module,
    tokenizer,
    text: str,
    device: torch.device,
) -> dict:
    """
    Get per-token routing decisions for a single text.
    
    This is the data source for the Streamlit interactive routing
    visualization (Page 3 of the dashboard).
    
    Returns:
        {
            "tokens": ["The", " cat", " sat", ...],
            "token_ids": [464, 3797, 3332, ...],
            "layers": {
                3: {
                    "expert_indices": [[2, 5], [0, 3], ...],  # (num_tokens, top_k)
                    "expert_weights": [[0.6, 0.4], ...],
                    "router_probs": [[0.05, 0.1, ...], ...],  # (tokens, experts)
                },
                ...
            }
        }
    """
    model.eval()
    
    token_ids = tokenizer.encode(text, add_special_tokens=False,
                                  truncation=True, max_length=model.config.max_seq_len)
    tokens = [tokenizer.decode([tid]) for tid in token_ids]
    
    input_ids = torch.tensor([token_ids], device=device)
    
    # We need to capture per-token routing decisions.
    # Hook into each MoE layer's router to get full routing info.
    routing_captures = {}
    hooks = []
    
    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            # output is MoEOutput
            if hasattr(output, 'router_output'):
                ro = output.router_output
                routing_captures[layer_idx] = {
                    "expert_indices": ro.expert_indices.cpu(),
                    "expert_weights": ro.expert_weights.cpu(),
                    "router_probs": ro.router_probs.cpu(),
                }
        return hook_fn
    
    for layer in model.layers:
        if layer.is_moe:
            h = layer.ffn.register_forward_hook(make_hook(layer.layer_idx))
            hooks.append(h)
    
    _ = model(input_ids)
    
    # Clean up hooks
    for h in hooks:
        h.remove()
    
    # Format results
    layers_data = {}
    for layer_idx, capture in routing_captures.items():
        layers_data[layer_idx] = {
            "expert_indices": capture["expert_indices"][0].tolist(),  # remove batch dim
            "expert_weights": capture["expert_weights"][0].tolist(),
            "router_probs": capture["router_probs"][0].tolist(),
        }
    
    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "layers": layers_data,
    }


# =============================================================================
# 5. Export All Analysis for Dashboard
# =============================================================================

def export_analysis(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    log_dir: str,
    output_dir: str,
):
    """
    Run all analyses and export to JSON files for the Streamlit dashboard.
    
    Creates:
        output_dir/
            specialization.json
            criticality_dynamics.json
            expert_similarity.json
            sample_routing_maps.json
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Expert specialization
    print("  Analyzing expert specialization...")
    spec = analyze_expert_specialization(model, tokenizer, device)
    with open(output_path / "specialization.json", "w") as f:
        json.dump(spec, f, indent=2)
    
    # 2. Criticality dynamics
    print("  Analyzing criticality dynamics...")
    dynamics = analyze_criticality_dynamics(log_dir)
    with open(output_path / "criticality_dynamics.json", "w") as f:
        json.dump(dynamics, f, indent=2)
    
    # 3. Expert similarity
    print("  Analyzing expert similarity...")
    similarity = analyze_expert_similarity(model)
    with open(output_path / "expert_similarity.json", "w") as f:
        json.dump(similarity, f, indent=2)
    
    # 4. Sample routing maps
    print("  Generating sample routing maps...")
    sample_texts = [
        "The capital of France is Paris, which is known for the Eiffel Tower.",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr",
        "According to Einstein's theory of relativity, E equals mc squared.",
        "Hey! Want to grab coffee later? I heard there's a new place downtown.",
    ]
    
    routing_maps = []
    for text in sample_texts:
        rmap = get_token_routing_map(model, tokenizer, text, device)
        routing_maps.append(rmap)
    
    with open(output_path / "sample_routing_maps.json", "w") as f:
        json.dump(routing_maps, f, indent=2)
    
    print(f"  ✅ Analysis exported to {output_path}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    from transformers import AutoTokenizer
    
    parser = argparse.ArgumentParser(description="AdaMoE Expert Analysis")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--variant", type=str, default="full")
    parser.add_argument("--log_dir", type=str, default="logs/adamoe_full_v1")
    parser.add_argument("--output_dir", type=str, default="analysis_output")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    from src.model.adamoe_transformer import create_adamoe_model
    config = AdaMoEConfig()
    model = create_adamoe_model(config, variant=args.variant)
    
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    
    tokenizer = AutoTokenizer.from_pretrained(
        "EleutherAI/gpt-neox-20b", trust_remote_code=True
    )
    
    export_analysis(model, tokenizer, device, args.log_dir, args.output_dir)
