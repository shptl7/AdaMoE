
#!/usr/bin/env python3
"""
Generate synthetic demo data for the Streamlit dashboard.

This creates realistic-looking routing and criticality logs
so the dashboard can be demonstrated without running training.

Usage:
    python scripts/demo_dashboard.py
    streamlit run dashboard/app.py
"""

import json
import numpy as np
from pathlib import Path


def generate_demo_data():
    np.random.seed(42)
    
    run_name = "adamoe_full_demo"
    log_dir = Path("logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    
    eval_dir = Path("eval_results")
    eval_dir.mkdir(exist_ok=True)
    
    analysis_dir = Path("analysis_output")
    analysis_dir.mkdir(exist_ok=True)
    
    num_experts = 8
    moe_layers = [3, 4, 5, 6, 7, 8]
    total_steps = 5000
    log_interval = 10
    
    print("Generating routing logs...")
    with open(log_dir / "routing_logs.jsonl", "w") as f:
        for step in range(0, total_steps, log_interval):
            entry = {"step": step}
            for layer in moe_layers:
                # Simulate gradually non-uniform load
                base_load = np.ones(num_experts) / num_experts
                # Experts 0, 3 gradually get more traffic
                progress = step / total_steps
                base_load[0] += 0.03 * progress
                base_load[3] += 0.02 * progress
                base_load += np.random.randn(num_experts) * 0.01
                base_load = np.abs(base_load)
                base_load /= base_load.sum()
                
                entropy = 2.0 - 0.3 * progress + np.random.randn() * 0.05
                
                entry[f"layer_{layer}"] = {
                    "loads": base_load.tolist(),
                    "entropy": float(max(entropy, 0.5)),
                    "aux_loss": float(0.01 * (1 - 0.3 * progress)),
                    "dropped": int(np.random.poisson(2)),
                }
            f.write(json.dumps(entry) + "\n")
    
    print("Generating criticality logs...")
    with open(log_dir / "criticality_logs.jsonl", "w") as f:
        for step in range(0, total_steps, log_interval):
            entry = {"step": step}
            progress = step / total_steps
            
            for layer in moe_layers:
                # Experts 0, 3 become super experts
                crit = np.random.rand(num_experts) * 0.3
                if progress > 0.15:
                    crit[0] = 0.7 + 0.2 * progress + np.random.randn() * 0.05
                    crit[3] = 0.6 + 0.15 * progress + np.random.randn() * 0.05
                crit = np.clip(crit, 0, 1)
                
                mean_c = crit.mean()
                std_c = crit.std()
                threshold = mean_c + 1.5 * std_c
                is_super = (crit > threshold).tolist()
                
                entry[f"layer_{layer}"] = {
                    "criticality": crit.tolist(),
                    "is_super": is_super,
                    "grad_norms": (crit * 5 + np.random.rand(num_experts)).tolist(),
                    "capacities": (80 + crit * 40).astype(int).tolist(),
                }
            f.write(json.dumps(entry) + "\n")
    
    print("Generating eval results...")
    for name, ppl, active, total, avg_ds in [
        ("dense_baseline", 21.3, 177, 177, 41.1),
        ("moe_baseline", 19.8, 192, 519, 42.7),
        ("adamoe_full", 18.9, 192, 520, 43.8),
        ("adamoe_baseline", 19.8, 192, 520, 42.5),
        ("adamoe_no_dropout", 19.1, 192, 520, 43.2),
        ("adamoe_no_capacity", 19.3, 192, 520, 43.0),
    ]:
        result = {
            "model_name": name,
            "val_perplexity": ppl,
            "val_loss": np.log(ppl),
            "total_params_m": total,
            "active_params_m": active,
            "downstream_avg": avg_ds,
            "downstream": {
                "hellaswag": avg_ds - 8 + np.random.randn() * 2,
                "arc_easy": avg_ds - 4 + np.random.randn() * 2,
                "arc_challenge": avg_ds - 18 + np.random.randn() * 2,
                "piqa": avg_ds + 22 + np.random.randn() * 2,
                "winogrande": avg_ds + 8 + np.random.randn() * 2,
            },
            "num_super_experts": 8 if "adamoe" in name and "baseline" not in name else 0,
            "prune_perplexities": {
                "0": ppl,
                "1": ppl * (1.05 if "full" in name else 1.12),
                "2": ppl * (1.15 if "full" in name else 1.35),
                "3": ppl * (1.30 if "full" in name else 1.80),
                "4": ppl * (1.55 if "full" in name else 2.50),
            },
            "prune_degradation_at_2": 15 if "full" in name else 35,
        }
        
        with open(eval_dir / f"{name}.json", "w") as f:
            json.dump(result, f, indent=2)
    
    print("Generating analysis data...")
    # Sample routing maps
    sample_maps = []
    for text in ["The quick brown fox", "def sort(arr):", "E = mc^2"]:
        tokens = text.split()
        layers_data = {}
        for layer in moe_layers:
            n = len(tokens)
            indices = np.random.randint(0, num_experts, (n, 2)).tolist()
            weights = np.random.dirichlet([2, 1], n).tolist()
            probs = np.random.dirichlet(np.ones(num_experts), n).tolist()
            layers_data[str(layer)] = {
                "expert_indices": indices,
                "expert_weights": weights,
                "router_probs": probs,
            }
        sample_maps.append({"tokens": tokens, "token_ids": list(range(len(tokens))), "layers": layers_data})
    
    with open(analysis_dir / "sample_routing_maps.json", "w") as f:
        json.dump(sample_maps, f, indent=2)
    
    # Expert similarity
    similarity = {}
    for layer in moe_layers:
        sim = np.eye(num_experts) * 0.3 + 0.7
        sim += np.random.randn(num_experts, num_experts) * 0.05
        np.fill_diagonal(sim, 1.0)
        sim = (sim + sim.T) / 2
        similarity[str(layer)] = {
            "similarity_matrix": sim.tolist(),
            "avg_similarity": float(sim[np.triu_indices(num_experts, k=1)].mean()),
        }
    with open(analysis_dir / "expert_similarity.json", "w") as f:
        json.dump(similarity, f, indent=2)
    
    # Specialization
    categories = ["code", "math", "narrative", "science", "conversation", "factual"]
    spec = {"categories": categories, "routing_by_category": {}, "specialization_scores": {}}
    for layer in moe_layers:
        routing = {}
        for cat in categories:
            loads = np.random.dirichlet(np.ones(num_experts) * 2).tolist()
            routing[cat] = loads
        spec["routing_by_category"][str(layer)] = routing
        spec["specialization_scores"][str(layer)] = np.random.rand(num_experts).tolist()
    with open(analysis_dir / "specialization.json", "w") as f:
        json.dump(spec, f, indent=2)
    
    print(f"\n✅ Demo data generated!")
    print(f"   Logs:     {log_dir}")
    print(f"   Results:  {eval_dir}")
    print(f"   Analysis: {analysis_dir}")
    print(f"\n   Launch dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    generate_demo_data()