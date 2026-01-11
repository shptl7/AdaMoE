"""
AdaMoE: Results Aggregator
=====================================
Takes evaluation results from all model variants and produces:
  1. Main comparison table (Dense vs MoE vs AdaMoE)
  2. Ablation table (all AdaMoE variants)
  3. Pruning robustness curves data
  4. LaTeX-formatted tables for the technical report
  5. JSON export for the Streamlit dashboard

This is the last step before writing the paper.

Usage:
    python -m src.evaluation.results_aggregator \
        --results_dir eval_results/ \
        --output_dir tables/
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


# =============================================================================
# Load Results
# =============================================================================

def load_all_results(results_dir: str) -> Dict[str, dict]:
    """
    Load all eval_results/*.json files.
    
    Expected structure:
        eval_results/
            dense_baseline.json
            moe_baseline.json
            adamoe_full.json
            adamoe_no_bias.json
            adamoe_no_capacity.json
            adamoe_no_loss.json
            adamoe_no_dropout.json
            adamoe_baseline.json
    """
    results = {}
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"  ⚠️  Results dir not found: {results_path}")
        return results
    
    for json_file in sorted(results_path.glob("*.json")):
        with open(json_file) as f:
            data = json.load(f)
        name = json_file.stem
        results[name] = data
        print(f"  Loaded: {name}")
    
    return results


# =============================================================================
# Main Comparison Table
# =============================================================================

def generate_main_table(results: Dict[str, dict]) -> str:
    """
    Generate the main comparison table:
    
    | Model        | Total Params | Active Params | Val PPL | HellaSwag | ARC-E | ARC-C | PIQA | WinoGrande | Avg |
    |--------------|-------------|---------------|---------|-----------|-------|-------|------|------------|-----|
    | Dense        | 177M        | 177M          | 21.3    | 32.1      | 35.2  | 22.1  | 65.1 | 51.2       | 41.1|
    | Standard MoE | 519M        | 192M          | 19.8    | 34.5      | 37.0  | 23.5  | 66.3 | 52.1       | 42.7|
    | AdaMoE       | 520M        | 192M          | 18.9    | 36.2      | 38.1  | 24.8  | 67.0 | 53.0       | 43.8|
    """
    # Define row order
    row_order = [
        ("Dense Baseline", "dense_baseline", "dense"),
        ("Standard MoE", "moe_baseline", "moe"),
        ("AdaMoE (full)", "adamoe_full", "adamoe"),
    ]
    
    tasks = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
    
    # Build table
    header = (
        f"{'Model':<20s} | {'Params':>7s} | {'Active':>7s} | "
        f"{'Val PPL':>7s} | "
        + " | ".join(f"{t[:8]:>8s}" for t in tasks)
        + f" | {'Avg':>5s}"
    )
    
    separator = "-" * len(header)
    
    lines = [separator, header, separator]
    
    for display_name, result_key, model_type in row_order:
        if result_key not in results:
            lines.append(f"  {display_name:<18s} | (not found)")
            continue
        
        r = results[result_key]
        total_p = f"{r.get('total_params_m', 0):.0f}M"
        active_p = f"{r.get('active_params_m', 0):.0f}M"
        ppl = f"{r.get('val_perplexity', 0):.1f}"
        
        downstream = r.get("downstream", {})
        task_scores = []
        for t in tasks:
            score = downstream.get(t, 0)
            task_scores.append(f"{score:>8.1f}")
        
        avg = r.get("downstream_avg", 0)
        
        line = (
            f"  {display_name:<18s} | {total_p:>7s} | {active_p:>7s} | "
            f"{ppl:>7s} | "
            + " | ".join(task_scores)
            + f" | {avg:>5.1f}"
        )
        lines.append(line)
    
    lines.append(separator)
    
    return "\n".join(lines)


# =============================================================================
# Ablation Table
# =============================================================================

def generate_ablation_table(results: Dict[str, dict]) -> str:
    """
    Generate the ablation table:
    
    | Variant       | Crit Bias | Adapt Cap | Mod Loss | Expert Drop | Val PPL | Prune-2 Deg% |
    |---------------|-----------|-----------|----------|-------------|---------|--------------|
    | Baseline      |     ✗     |     ✗     |    ✗     |      ✗      |  19.8   |    45.2%     |
    | + Crit only   |     ✗     |     ✗     |    ✗     |      ✗      |  19.7   |    42.1%     |
    | + No bias     |     ✗     |     ✓     |    ✓     |      ✓      |  19.2   |    28.5%     |
    | + No capacity |     ✓     |     ✗     |    ✓     |      ✓      |  19.3   |    30.1%     |
    | + No dropout  |     ✓     |     ✓     |    ✓     |      ✗      |  19.0   |    25.3%     |
    | Full AdaMoE   |     ✓     |     ✓     |    ✓     |      ✓      |  18.9   |    18.7%     |
    """
    ablation_rows = [
        ("Standard MoE",   "adamoe_baseline",   "✗", "✗", "✗", "✗"),
        ("+ Crit only",    "adamoe_crit_only",  "✗", "✗", "✗", "✗"),
        ("+ No bias",      "adamoe_no_bias",    "✗", "✓", "✓", "✓"),
        ("+ No capacity",  "adamoe_no_capacity","✓", "✗", "✓", "✓"),
        ("+ No loss mod",  "adamoe_no_loss",    "✓", "✓", "✗", "✓"),
        ("+ No dropout",   "adamoe_no_dropout", "✓", "✓", "✓", "✗"),
        ("Full AdaMoE",    "adamoe_full",       "✓", "✓", "✓", "✓"),
    ]
    
    header = (
        f"{'Variant':<18s} | {'Bias':>4s} | {'Cap':>4s} | "
        f"{'Loss':>4s} | {'Drop':>4s} | {'PPL':>7s} | "
        f"{'Prune-2':>7s} | {'ΔSuper':>6s}"
    )
    separator = "-" * len(header)
    
    lines = [separator, header, separator]
    
    for display, key, bias, cap, loss, drop in ablation_rows:
        # Try both naming conventions
        r = results.get(key) or results.get(f"ablation_{key.replace('adamoe_', '')}")
        
        if r is None:
            lines.append(f"  {display:<16s} |  {bias:>3s} |  {cap:>3s} |  {loss:>3s} |  {drop:>3s} | {'N/A':>7s} | {'N/A':>7s} | {'N/A':>6s}")
            continue
        
        ppl = f"{r.get('val_perplexity', 0):.1f}"
        prune_deg = r.get("prune_degradation_at_2", 0)
        prune_str = f"{prune_deg:.1f}%"
        n_super = f"{r.get('num_super_experts', 0)}"
        
        line = (
            f"  {display:<16s} |  {bias:>3s} |  {cap:>3s} |  "
            f"{loss:>3s} |  {drop:>3s} | {ppl:>7s} | "
            f"{prune_str:>7s} | {n_super:>6s}"
        )
        lines.append(line)
    
    lines.append(separator)
    return "\n".join(lines)


# =============================================================================
# Pruning Robustness Comparison
# =============================================================================

def generate_pruning_comparison(results: Dict[str, dict]) -> str:
    """
    Compare pruning robustness across models:
    
    | Experts Pruned | Standard MoE | AdaMoE (full) | AdaMoE (no dropout) |
    |----------------|-------------|---------------|---------------------|
    | 0              | 19.8        | 18.9          | 19.0                |
    | 1              | 22.1        | 19.5          | 20.2                |
    | 2              | 28.7        | 22.4          | 24.1                |
    | 3              | 45.2        | 28.1          | 35.6                |
    | 4              | 89.3        | 38.2          | 52.4                |
    """
    models_to_compare = [
        ("Std MoE", "moe_baseline"),
        ("AdaMoE full", "adamoe_full"),
        ("No dropout", "adamoe_no_dropout"),
        ("No capacity", "adamoe_no_capacity"),
        ("Baseline", "adamoe_baseline"),
    ]
    
    # Find which models have pruning data
    available = []
    for display, key in models_to_compare:
        r = results.get(key, {})
        if r.get("prune_perplexities"):
            available.append((display, key))
    
    if not available:
        return "  No pruning data available."
    
    # Get max prune level
    max_prune = 0
    for _, key in available:
        ppls = results[key].get("prune_perplexities", {})
        if ppls:
            max_prune = max(max_prune, max(int(k) for k in ppls.keys()))
    
    # Build table
    header = f"{'Pruned':>7s} | " + " | ".join(f"{d:>14s}" for d, _ in available)
    separator = "-" * len(header)
    
    lines = [separator, header, separator]
    
    for n in range(max_prune + 1):
        cols = [f"{n:>7d}"]
        for _, key in available:
            ppls = results[key].get("prune_perplexities", {})
            val = ppls.get(str(n), ppls.get(n, None))
            if val is not None:
                cols.append(f"{val:>14.1f}")
            else:
                cols.append(f"{'N/A':>14s}")
        lines.append(" | ".join(cols))
    
    lines.append(separator)
    return "\n".join(lines)


# =============================================================================
# LaTeX Export
# =============================================================================

def generate_latex_main_table(results: Dict[str, dict]) -> str:
    """Generate LaTeX-formatted main comparison table."""
    tasks = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
    
    rows = [
        ("Dense", "dense_baseline"),
        ("Standard MoE", "moe_baseline"),
        ("AdaMoE (Ours)", "adamoe_full"),
    ]
    
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Main results comparing Dense, Standard MoE, and AdaMoE. "
        r"All models trained on 10B tokens from SlimPajama.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{l cc c ccccc c}",
        r"\toprule",
        r"Model & Total & Active & Val & \multicolumn{5}{c}{Downstream Tasks (0-shot \%)} & Avg \\",
        r" & Params & Params & PPL & HS & ARC-E & ARC-C & PIQA & WG & \\",
        r"\midrule",
    ]
    
    for display, key in rows:
        r = results.get(key, {})
        total_p = f"{r.get('total_params_m', 0):.0f}M"
        active_p = f"{r.get('active_params_m', 0):.0f}M"
        ppl = f"{r.get('val_perplexity', 0):.1f}"
        ds = r.get("downstream", {})
        scores = [f"{ds.get(t, 0):.1f}" for t in tasks]
        avg = f"{r.get('downstream_avg', 0):.1f}"
        
        bold = r"\textbf" if "adamoe" in key else ""
        if bold:
            line = (
                f"\\textbf{{{display}}} & {total_p} & {active_p} & "
                f"\\textbf{{{ppl}}} & "
                + " & ".join(f"\\textbf{{{s}}}" for s in scores)
                + f" & \\textbf{{{avg}}} \\\\"
            )
        else:
            line = (
                f"{display} & {total_p} & {active_p} & {ppl} & "
                + " & ".join(scores)
                + f" & {avg} \\\\"
            )
        lines.append(line)
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    return "\n".join(lines)


def generate_latex_ablation_table(results: Dict[str, dict]) -> str:
    """Generate LaTeX-formatted ablation table."""
    rows = [
        ("Standard MoE", "adamoe_baseline", "---"),
        ("+ Criticality Est.", "adamoe_crit_only", "Estimator only"),
        ("+ Adapt. Capacity", "adamoe_no_bias", "$-$ Crit. Bias"),
        ("+ Modified Loss", "adamoe_no_capacity", "$-$ Adapt. Cap."),
        ("+ Expert Dropout", "adamoe_no_dropout", "$-$ Expert Drop."),
        ("Full AdaMoE", "adamoe_full", "All features"),
    ]
    
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study. Each row adds one component. "
        r"Prune-2 shows \% PPL increase when pruning 2 experts per layer.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"Variant & Val PPL & Prune-2 Deg. (\%) & Super Experts \\",
        r"\midrule",
    ]
    
    for display, key, note in rows:
        r = results.get(key) or results.get(f"ablation_{key.replace('adamoe_', '')}", {})
        ppl = f"{r.get('val_perplexity', 0):.1f}"
        prune = f"{r.get('prune_degradation_at_2', 0):.1f}"
        n_super = f"{r.get('num_super_experts', 0)}"
        
        bold = r"\textbf" if key == "adamoe_full" else ""
        if bold:
            line = f"\\textbf{{{display}}} & \\textbf{{{ppl}}} & \\textbf{{{prune}}} & {n_super} \\\\"
        else:
            line = f"{display} & {ppl} & {prune} & {n_super} \\\\"
        lines.append(line)
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    return "\n".join(lines)


# =============================================================================
# Full Report Generator
# =============================================================================

def generate_full_report(results_dir: str, output_dir: str):
    """
    Generate all tables and export for the technical report + dashboard.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = load_all_results(results_dir)
    
    if not results:
        print("  No results found. Run evaluations first.")
        return
    
    print(f"\n  Loaded {len(results)} result files.")
    
    # Text tables
    print("\n" + "=" * 70)
    print("  MAIN COMPARISON TABLE")
    print("=" * 70)
    main_table = generate_main_table(results)
    print(main_table)
    
    print("\n" + "=" * 70)
    print("  ABLATION TABLE")
    print("=" * 70)
    ablation_table = generate_ablation_table(results)
    print(ablation_table)
    
    print("\n" + "=" * 70)
    print("  PRUNING ROBUSTNESS")
    print("=" * 70)
    prune_table = generate_pruning_comparison(results)
    print(prune_table)
    
    # Save text tables
    with open(output_path / "main_table.txt", "w") as f:
        f.write(main_table)
    with open(output_path / "ablation_table.txt", "w") as f:
        f.write(ablation_table)
    with open(output_path / "pruning_table.txt", "w") as f:
        f.write(prune_table)
    
    # LaTeX tables
    with open(output_path / "main_table.tex", "w") as f:
        f.write(generate_latex_main_table(results))
    with open(output_path / "ablation_table.tex", "w") as f:
        f.write(generate_latex_ablation_table(results))
    
    # JSON for dashboard
    with open(output_path / "all_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n  ✅ All tables saved to {output_path}")
    print(f"     - main_table.txt / .tex")
    print(f"     - ablation_table.txt / .tex")
    print(f"     - pruning_table.txt")
    print(f"     - all_results.json (for dashboard)")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="eval_results")
    parser.add_argument("--output_dir", type=str, default="tables")
    args = parser.parse_args()
    
    generate_full_report(args.results_dir, args.output_dir)
